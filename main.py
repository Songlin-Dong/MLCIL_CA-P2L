# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------

import sys
import argparse
import datetime
import random
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import time

from pathlib import Path

from timm.models import create_model
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from torch.optim.lr_scheduler import OneCycleLR

from datasets import build_continual_dataloader
from engine import *
# from engine import *
from models_factory import *
import utils
from misc.asl_losses import AsymmetricLoss
from torch.utils.tensorboard import SummaryWriter
from git import Repo
from utils import print_to_excel
import warnings
import shutil
warnings.filterwarnings('ignore', 'Argument interpolation should be of type InterpolationMode instead of int')
from misc.class_names import coco_classnames, voc_classnames


def main(args):
    # initialization
    utils.init_distributed_mode(args)
    device = torch.device('cuda')

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    # build loader
    log_file = Path(args.output_dir) / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = utils.create_logger(log_file, rank=utils.get_rank())
    logger.info(f'args:{args}')
    if utils.is_main_process():
        # copy yaml to output dir
        shutil.copy(args.options, args.output_dir + '/%s_%s%s' % 
                (Path(args.options).stem, datetime.datetime.now().strftime('%Y%m%d_%H%M%S'), Path(args.options).suffix))

    # build data loaders
    if args.resume:
        incremental_stages = [(low, low + args.task_size) for low in
                                range(args.low_range, args.nb_classes, args.task_size)]
    else:
        incremental_stages = [(0, args.base_classes)] + [
            (low, low + args.task_size) for low in range(args.base_classes, args.nb_classes, args.task_size)]
        # incremental_stages = [(0, 10), (30, 40), (50, 60), (10, 20), (20, 30), (40, 50), (60, 70), (70, 80)]

    data_loader, class_mask, dataset_train = build_continual_dataloader(args, incremental_stages=incremental_stages)

    # create model
    logger.info(f"Creating model: {args.model}")


    if args.model in ['ca_p2l']:
        from models.ca_p2l.ca_p2l import CA_P2L
        if args.dataset == 'coco2014':
            classnames = list(coco_classnames.values())
        elif args.dataset == 'voc2007':
            classnames = list(voc_classnames.values())
        else:
            raise ValueError("not support dataset:{}".format(args.dataset)) 
        model = CA_P2L(args=args, classnames=classnames)
        original_model = None
        model.to(device)

    elif args.model in ['ca_model']:
        from models.ca_model.ca_model import CA_model
        if args.dataset == 'coco2014':
            classnames = list(coco_classnames.values())
        elif args.dataset == 'voc2007':
            classnames = list(voc_classnames.values())
        else:
            raise ValueError("not support dataset:{}".format(args.dataset)) 
        model = CA_model(args=args, classnames=classnames)
        original_model = None
        model.to(device)
    
    else:
        raise NotImplementedError("Doesn't support model of {args.model}")

    
    # model distributed init
    model_without_ddp = model
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module
    
    total_params = sum(p.numel() for p in model.parameters())
    learnable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of all params:{}, requires_grad params:{}'.format(total_params, learnable_params))


    optimizer = create_optimizer(args, model_without_ddp)

    # use oneCycle scheduler for tresnet in train_and_evaluate
    if args.sched == 'onecycle':
        lr_scheduler = None # will be assign in engine.py
    elif args.sched == 'constant':
        lr_scheduler = None
    elif args.sched == 'cosine':
        lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    else:
        lr_scheduler, _ = create_scheduler(args, optimizer)


    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05, disable_torch_grad_focal_loss=True).to(device)

    # tensorboard writer
    log_writer = SummaryWriter(log_dir=args.output_dir)

    # excel result
    mAP_list = np.zeros((args.nb_classes-args.base_classes) // args.task_size + 1)
    metrics = np.zeros(6)

    # start training
    logger.info(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    train_and_evaluate(model, model_without_ddp, original_model,
                    criterion, data_loader, optimizer, lr_scheduler,
                    device, class_mask, args, dataset_train=dataset_train, incremental_stages=incremental_stages,
                    log_writer=log_writer, logger=logger, mAP_list=mAP_list, metrics=metrics)
    
    # print to excel
    if utils.is_main_process():
        git_hash = None
        excel_result = {'excel_path': args.excel_path, 
                        'expe_name': args.output_dir, 
                        'dataset_name': 'COCO' if 'coco' in args.dataset else 'VOC',
                        'base_classes': args.base_classes, 
                        'task_size': args.task_size, 
                        'total_classes': args.nb_classes, 
                        'params': f"LR:{args.lr}, epoch:{args.epochs}, BS:{args.batch_size}, GPU:{utils.get_world_size()}, Anchor:{args.anchors_per_cls}", 
                        'map': mAP_list, 
                        'metrics': metrics, 
                        'git_hash': git_hash}
        print_to_excel(**excel_result)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info(f"Total training time: {total_time_str}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('L2P training and evaluation configs')
    parser.add_argument('--options', help='yaml config file')
    parser.add_argument('--dist_url', default=None)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--local_rank', default=0, type=int, help='local rank for DistributedDataParallel')
    args, unparsed = parser.parse_known_args()
    unparsed = [float(x) if '.' in x and x.split('.')[-1].isdigit() else x for x in unparsed]
    unparsed = [int(x) if isinstance(x, str) and x.isdigit() else x for x in unparsed]
    unparsed = [True if isinstance(x, str) and x == "True" else x for x in unparsed]
    unparsed = [False if isinstance(x, str) and x == "False" else x for x in unparsed]
    unparsed = dict(zip(unparsed[::2], unparsed[1::2]))
    if args.options:
        args = utils.load_options(args, args.options)

    args = vars(args)
    args.update(unparsed)
    args = argparse.Namespace(**(args))

    if args.debug:
        args.epochs = 1
        # args.eval_freq = 1
        # args.print_freq = 20
        args.base_classes = 10
        args.task_size = 2

    num_tasks = (args.nb_classes - args.base_classes) / args.task_size + 1
    args.num_tasks = int(num_tasks)

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.sleep_hour > 0:
        print("Sleeping for {} hours.".format(args.sleep_hour))
        time.sleep(args.sleep_hour*3600)

    main(args)

    sys.exit(0)