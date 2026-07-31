# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for l2p implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
import sys
import argparse
import datetime
import random
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn

from pathlib import Path

from timm.models import create_model
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from torch.optim.lr_scheduler import OneCycleLR

from datasets import build_continual_dataloader
from engine import *
from models_factory import *
import utils
from misc.asl_losses import AsymmetricLoss
from torch.utils.tensorboard import SummaryWriter
from git import Repo

from utils import print_to_excel

import warnings
import shutil
warnings.filterwarnings('ignore', 'Argument interpolation should be of type InterpolationMode instead of int')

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
    logger.info('Git hash:{}'.format(Repo(os.getcwd()).git.rev_parse("HEAD")))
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
    data_loader, class_mask, dataset_train = build_continual_dataloader(args, incremental_stages=incremental_stages)

    # create model
    logger.info(f"Creating model: {args.model}")
    if args.model == 'l2p':
        original_model = vit_base_patch16_224_l2p(
            pretrained=False,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
        )

        model = vit_base_patch16_224_l2p(
            pretrained=False,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
            prompt_length=args.length,
            embedding_key=args.embedding_key,
            prompt_init=args.prompt_key_init,
            prompt_pool=args.prompt_pool,
            prompt_key=args.prompt_key,
            pool_size=args.size,
            top_k=args.top_k,
            batchwise_prompt=args.batchwise_prompt,
            prompt_key_init=args.prompt_key_init,
            head_type=args.head_type,
            use_prompt_mask=args.use_prompt_mask,
        )

        original_model.load_pretrained(checkpoint_path=args.checkpoint_path)
        model.load_pretrained(checkpoint_path=args.checkpoint_path)
        # utils.load_checkpoint_file(original_model, args.checkpoint_path, load_fc=False)
        # utils.load_checkpoint_file(model, args.checkpoint_path, load_fc=False)
        original_model.to(device)
        model.to(device)

        if args.freeze:
            # all parameters are frozen for original vit model
            for p in original_model.parameters():
                p.requires_grad = False
            
            # freeze args.freeze[blocks, patch_embed, cls_token] parameters
            for n, p in model.named_parameters():
                if n.startswith(tuple(args.freeze)):
                    p.requires_grad = False

    elif args.model == 'l2p_mae':
        original_model = vit_base_patch16_224_l2p(
            pretrained=False,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
        )

        model = vit_base_patch16_224_l2p(
            pretrained=False,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
            prompt_length=args.length,
            embedding_key=args.embedding_key,
            prompt_init=args.prompt_key_init,
            prompt_pool=args.prompt_pool,
            prompt_key=args.prompt_key,
            pool_size=args.size,
            top_k=args.top_k,
            batchwise_prompt=args.batchwise_prompt,
            prompt_key_init=args.prompt_key_init,
            head_type=args.head_type,
            use_prompt_mask=args.use_prompt_mask,
        )

        checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
        checkpoint = utils.checkpoint_filter_fn(checkpoint, model)
        msg = model.load_state_dict(checkpoint, strict=False)
        logger.info(f'Load state dict:{msg}')
        # utils.load_checkpoint_file(original_model, args.checkpoint_path, load_fc=False)
        # utils.load_checkpoint_file(model, args.checkpoint_path, load_fc=False)
        original_model.to(device)
        model.to(device)

        if args.freeze:
            # all parameters are frozen for original vit model
            for p in original_model.parameters():
                p.requires_grad = False
            
            # freeze args.freeze[blocks, patch_embed, cls_token] parameters
            for n, p in model.named_parameters():
                if n.startswith(tuple(args.freeze)):
                    p.requires_grad = False

    elif args.model == 'l2p_clip':
        original_model = vit_base_patch16_clip_224(
            pretrained=True,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
        )

        model = vit_base_patch16_clip_224(
            pretrained=True,
            num_classes=args.nb_classes,
            drop_rate=args.drop_rate,
            drop_path_rate=args.drop_path,
            prompt_length=args.length,
            embedding_key=args.embedding_key,
            prompt_init=args.prompt_key_init,
            prompt_pool=args.prompt_pool,
            prompt_key=args.prompt_key,
            pool_size=args.size,
            top_k=args.top_k,
            batchwise_prompt=args.batchwise_prompt,
            prompt_key_init=args.prompt_key_init,
            head_type=args.head_type,
            use_prompt_mask=args.use_prompt_mask,
        )

        # original_model.load_pretrained(checkpoint_path=args.checkpoint_path)
        # model.load_pretrained(checkpoint_path=args.checkpoint_path)
        original_model.to(device)
        model.to(device)
        
        # utils.load_checkpoint_file(original_model, args.checkpoint_path, load_fc=False)
        # utils.load_checkpoint_file(model, args.checkpoint_path, load_fc=False)
        

        if args.freeze:
            # all parameters are frozen for original vit model
            for p in original_model.parameters():
                p.requires_grad = False
            
            # freeze args.freeze[blocks, patch_embed, cls_token] parameters
            for n, p in model.named_parameters():
                if n.startswith(tuple(args.freeze)):
                    p.requires_grad = False
    
    elif args.model == 'vit_ca':
        ca_kwargs = dict(ca_embed_dim=args.ca_embed_dim, ca_depth=args.ca_depth, ca_num_heads=args.ca_num_heads,
                         ca_use_pos_embed=args.ca_use_pos_embed, ca_use_head_div=args.ca_use_head_div,)
        model_kwargs = dict(num_classes=args.base_classes, **ca_kwargs)
        model = vit_base_patch16_224_ca(**model_kwargs)  
        model.load_pretrained(checkpoint_path=args.checkpoint_path)
        model.to(device)
        original_model = None
        class_mask = None

    elif args.model == 'tresnet_m_ca':
        model = tresnet_m_ca(args)
        utils.load_checkpoint_file(model, args.checkpoint_path, load_fc=False)
        model.to(device)
        original_model = None
        class_mask = None

    else:
        raise NotImplementedError("Doesn't support model of {args.model}")

    logger.info(f'args:{args}')

    # model distributed init
    model_without_ddp = model
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module
    
    total_params = sum(p.numel() for p in model.parameters())
    learnable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of all params:{}, requires_grad params:{}'.format(total_params, learnable_params))

    if 'l2p' not in args.model:
        args.lr = args.base_lr

    # todo scaling lr with batch size
    elif 'l2p' in args.model:
        if args.unscale_lr:
            global_batch_size = args.batch_size
        else:
            global_batch_size = args.batch_size * args.world_size

        args.lr = args.lr * global_batch_size / 256.0

    # build optimizer, scheduler, criterion
    if 'l2p' in args.model:
        optimizer = create_optimizer(args, model_without_ddp)
    elif 'ca' in args.model:
        optimizer = create_optimizer(args, model_without_ddp)

    # use oneCycle scheduler for tresnet in train_and_evaluate
    if args.sched != 'constant':
        lr_scheduler, _ = create_scheduler(args, optimizer)
    elif args.sched == 'constant':
        lr_scheduler = None


    # criterion = torch.nn.CrossEntropyLoss().to(device)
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
        try:
            git_hash = Repo(os.getcwd()).git.rev_parse("HEAD")
        except:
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
    args = parser.parse_args()

    if args.options:
        args = utils.load_options(args, args.options)

    if args.debug:
        args.epochs = 1
        # args.eval_freq = 1
        # args.print_freq = 20
        args.base_classes = 5
        args.task_size = 5

    num_tasks = (args.nb_classes - args.base_classes) / args.task_size + 1
    args.num_tasks = int(num_tasks)

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args)
    import timm
    timm.models.vision_transformer

    sys.exit(0)