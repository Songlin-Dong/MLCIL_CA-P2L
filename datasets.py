# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for Simple Continual Learning datasets
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------

import random

import torch
from torch.utils.data.dataset import Subset
from torchvision import datasets, transforms

from timm.data import create_transform


import utils
from randaugment import RandAugment

from misc.coco_loader import COCOLoader
from misc.voc_loader import VOC
import os
import copy

class Lambda(transforms.Lambda):
    def __init__(self, lambd, nb_classes):
        super().__init__(lambd)
        self.nb_classes = nb_classes
    
    def __call__(self, img):
        return self.lambd(img, self.nb_classes)
    
# transforms for COCO dataset
# inference: ASL
def build_transform(is_train, args):
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((args.input_size, args.input_size)),
            utils.CutoutPIL(cutout_factor=0.5),
            RandAugment(),
            transforms.ToTensor(),
            # normalize,
        ])

    else:
        transform = transforms.Compose([
            transforms.Resize((args.input_size, args.input_size)),
            transforms.ToTensor(),
            # normalize, # no need, toTensor does normalization
        ])
    
    return transform


def build_continual_dataloader(args, incremental_stages=[]):
    dataloader = list()
    dataset = list()
    class_mask = list() if args.train_mask else None

    transform_train = build_transform(True, args)
    transform_val = build_transform(False, args)

    data_path_train = os.path.join(args.data_path, f'train2014')
    data_path_val = os.path.join(args.data_path, f'val2014')

    if args.dataset == 'coco2014': 
        instances_path_train = os.path.join(args.data_path, f'annotations/instances_train2014.json')
        instances_path_val = os.path.join(args.data_path, f'annotations/instances_val2014.json')
        dataset_train = COCOLoader(data_path_train, instances_path_train, 
                                    included=[0], transform=transform_train)
        dataset_val = COCOLoader(data_path_val, instances_path_val, 
                                    included=[0], transform=transform_val)
        
    elif args.dataset == 'voc2007': 
        dataset_train = VOC('07', 'edgeboxes', 'trainval', included=[0], root=args.data_path,
                             transform=transform_train)
        dataset_val = VOC('07', 'edgeboxes', 'test', included=[0], root=args.data_path,
                          transform=transform_val)

    else:
        raise ValueError("not support dataset:{}".format(args.dataset)) 
    
    mask = list()
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()
    
    # get incremental stages datasets
    for classes in incremental_stages:
        low_range, high_range = classes
        print('low:{}, high:{}'.format(low_range, high_range))
        dataloader_cur = dict()
        
        # train data loader building
        dataset_train = copy.copy(dataset_train)
        dataset_train.set_included_classes(low_range, high_range)
        sampler_train = torch.utils.data.DistributedSampler(dataset_train, num_replicas=num_tasks, 
                                                            rank=global_rank, shuffle=True)
        data_loader_train = torch.utils.data.DataLoader(
                dataset_train, sampler=sampler_train, batch_size=args.batch_size,
                num_workers=args.num_workers, pin_memory=args.pin_mem,
            )
        dataloader_cur['train'] = data_loader_train

        val_classes = {'base':incremental_stages[0], 'seen':(0, high_range), 'new':(low_range, high_range)}
        for name in ['base', 'seen', 'new']:
            dataset_val = copy.copy(dataset_val)
            dataset_val.set_included_classes(*val_classes[name])
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            data_loader_val = torch.utils.data.DataLoader(
                dataset_val, sampler=sampler_val, batch_size=args.batch_size,
                num_workers=args.num_workers, pin_memory=args.pin_mem,
            )

            dataloader_cur[f'val_{name}'] = data_loader_val

        # get mask for each stage
        if args.learn_new_logits == True:
            mask.append([*range(low_range, args.nb_classes)])
        else:
            mask.append([*range(*classes)])
        dataloader.append(dataloader_cur)
        dataset.append(dataset_train)

        # return dataset_train for sampling original image without transform
    return dataloader, mask, dataset
    
    


