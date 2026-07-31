#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 16:28:55 2019
Modified on 2023.2.16

@author: manoj
@modify: luohaoyu
"""
from PIL import Image
import torch
import os
import numpy as np
from torchvision import transforms

COCO_VOC_CATS = ['airplane', 'bicycle', 'bird', 'boat',
                 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table',
                 'dog', 'horse', 'motorcycle', 'person', 'potted plant',
                 'sheep', 'couch', 'train', 'tv']

COCO_NONVOC_CATS = ['apple', 'backpack', 'banana', 'baseball bat',
                    'baseball glove', 'bear', 'bed', 'bench', 'book', 'bowl',
                    'broccoli', 'cake', 'carrot', 'cell phone', 'clock', 'cup',
                    'donut', 'elephant', 'fire hydrant', 'fork', 'frisbee',
                    'giraffe', 'hair drier', 'handbag', 'hot dog', 'keyboard',
                    'kite', 'knife', 'laptop', 'microwave', 'mouse', 'orange',
                    'oven', 'parking meter', 'pizza', 'refrigerator', 'remote',
                    'sandwich', 'scissors', 'sink', 'skateboard', 'skis',
                    'snowboard', 'spoon', 'sports ball', 'stop sign',
                    'suitcase', 'surfboard', 'teddy bear', 'tennis racket',
                    'tie', 'toaster', 'toilet', 'toothbrush', 'traffic light',
                    'truck', 'umbrella', 'vase', 'wine glass', 'zebra']

COCO_CATS = COCO_VOC_CATS + COCO_NONVOC_CATS

coco_ids = {'airplane': 5, 'apple': 53, 'backpack': 27, 'banana': 52,
            'baseball bat': 39, 'baseball glove': 40, 'bear': 23, 'bed': 65,
            'bench': 15, 'bicycle': 2, 'bird': 16, 'boat': 9, 'book': 84,
            'bottle': 44, 'bowl': 51, 'broccoli': 56, 'bus': 6, 'cake': 61,
            'car': 3, 'carrot': 57, 'cat': 17, 'cell phone': 77, 'chair': 62,
            'clock': 85, 'couch': 63, 'cow': 21, 'cup': 47, 'dining table':
                67, 'dog': 18, 'donut': 60, 'elephant': 22, 'fire hydrant': 11,
            'fork': 48, 'frisbee': 34, 'giraffe': 25, 'hair drier': 89,
            'handbag': 31, 'horse': 19, 'hot dog': 58, 'keyboard': 76, 'kite':
                38, 'knife': 49, 'laptop': 73, 'microwave': 78, 'motorcycle': 4,
            'mouse': 74, 'orange': 55, 'oven': 79, 'parking meter': 14,
            'person': 1, 'pizza': 59, 'potted plant': 64, 'refrigerator': 82,
            'remote': 75, 'sandwich': 54, 'scissors': 87, 'sheep': 20, 'sink':
                81, 'skateboard': 41, 'skis': 35, 'snowboard': 36, 'spoon': 50,
            'sports ball': 37, 'stop sign': 13, 'suitcase': 33, 'surfboard':
                42, 'teddy bear': 88, 'tennis racket': 43, 'tie': 32, 'toaster':
                80, 'toilet': 70, 'toothbrush': 90, 'traffic light': 10, 'train':
                7, 'truck': 8, 'tv': 72, 'umbrella': 28, 'vase': 86, 'wine glass':
                46, 'zebra': 24}

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

defaultTransform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# 从1开始连续编码    
# coco_fake_ids = { coco_ids[k]:i+1 for i,k in enumerate(sorted(coco_ids)) } 

# 从0开始连续编码     
coco_fake_ids = {coco_ids[k]: i for i, k in enumerate(sorted(coco_ids))}

coco_fake2real = {v: k for k, v in coco_fake_ids.items()}

coco_ids_to_cats = dict(map(reversed, list(coco_ids.items())))


def retbox(bbox, format='xyxy'):
    """A utility function to return box coords asvisualizing boxes."""
    if format == 'xyxy':
        xmin, ymin, xmax, ymax = bbox
    elif format == 'xywh':
        xmin, ymin, w, h = bbox
        xmax = xmin + w - 1
        ymax = ymin + h - 1

    box = np.array([[xmin, xmax, xmax, xmin, xmin],
                    [ymin, ymin, ymax, ymax, ymin]])
    return box.T


def pil_loader(path):
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')


class COCOLoader:
    # Sorted by dictionary order
    cats_to_ids = dict(map(reversed, enumerate(COCO_CATS)))
    ids_to_cats = dict(enumerate(COCO_CATS))
    num_classes = len(COCO_CATS)
    categories = COCO_CATS[1:]

    def __init__(self, root, annFile, included=[], transform=defaultTransform):
        from pycocotools.coco import COCO
        self.root = root
        self.coco = COCO(annFile)
        self.included_cats = included
        self.ids_per_cls = self.get_ids()
        self.transform = transform

    def get_ids(self):
        if self.included_cats == []:
            return list(sorted(self.coco.imgs.keys()))
        ids_per_cls = list()
        
        for classes in range(80):
            ids = set()
            actual_cid = coco_fake2real[classes]
            ids = ids.union(self.coco.catToImgs[actual_cid])
            ids_per_cls.append(ids)
        
        return ids_per_cls 

    def set_included_classes(self, low_range, high_range):
        union_ids = set()
        for idx in range(low_range, high_range):
            union_ids = union_ids.union(self.ids_per_cls[idx])
        
        self.included_cats = [*range(low_range, high_range)]
        self.ids = list(sorted(union_ids))
        
    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: Tuple (image, target). target is onehot_gt of classes.
        """
        coco = self.coco
        img_id = self.ids[index]
        ann_ids = coco.getAnnIds(imgIds=img_id, iscrowd=False)
        target = coco.loadAnns(ann_ids)
        path = coco.loadImgs(img_id)[0]['file_name']
        img = pil_loader(os.path.join(self.root, path))

        ann = self.convert(target)
        onehot_gt = torch.zeros(80)

        onehot_gt.scatter_(dim=0, index=ann, src=torch.ones(80))
        return self.transform(img), onehot_gt

    def __len__(self):
        return len(self.ids)

    def convert(self, target):
        classes = set()
        for obj in target:
            cat = obj['category_id']
            # 把COCO的编号映射到按字典序排序的新编号上
            cat = coco_fake_ids[cat]
            difficult = int(obj['iscrowd'])
            if self.included_cats == [] or cat in self.included_cats:
                if not difficult:
                    classes.add(cat)
        classes = torch.as_tensor(list(classes)).long()

        return classes

