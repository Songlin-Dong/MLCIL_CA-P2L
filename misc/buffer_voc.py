import torch
from torch.utils.data import Dataset
import numpy as np
from .coco_loader import COCOLoader, pil_loader,coco_fake_ids
from .voc_loader import VOC
import bisect
import os
from datasets import build_transform
import sys
if sys.version_info[0] == 2:
    import xml.etree.cElementTree as ET
else:
    import xml.etree.ElementTree as ET
from collections import defaultdict

def _forward_features(model, dataloader):
    """
    Calculate features for icarl herding
    """
    features = []
    targets = []
    # forward features using model without ddp, only on 1 gpu
    model.eval()
    for i, (image, target) in enumerate(dataloader):
        image = image.cuda(non_blocking=True)
        with torch.no_grad():
            feature = model(image)['embeddings']
            features.append(feature)
            targets.append(target)
            
    features = torch.cat(features).cpu().numpy()
    targets = torch.cat(targets).cpu().numpy()

    return features, targets


def _icarl_selection(features, nb_examplars):
    features = np.array(features)
    D = features.T
    D = D / (np.linalg.norm(D, axis=0) + 1e-8)
    mu = np.mean(D, axis=1)
    herding_matrix = np.zeros((features.shape[0],))

    w_t = mu
    iter_herding, iter_herding_eff = 0, 0

    while not (
            np.sum(herding_matrix != 0) == min(nb_examplars, features.shape[0])
    ) and iter_herding_eff < 1000:
        tmp_t = np.dot(w_t, D)
        ind_max = np.argmax(tmp_t)
        iter_herding_eff += 1
        if herding_matrix[ind_max] == 0:
            herding_matrix[ind_max] = 1 + iter_herding
            iter_herding += 1

        w_t = w_t + mu - D[:, ind_max]

    herding_matrix[np.where(herding_matrix == 0)[0]] = 10000

    return herding_matrix.argsort()[:nb_examplars]


def icarl_sample(model, dataset, anchors_per_cls, low_range, high_range, args):
    """
    sample protos by icarl herding
    """
    if anchors_per_cls < 0:
        raise ValueError("anchors_per_cls should be positive!! receive anchors_per_cls {}".format(anchors_per_cls))

    print('Save {} protos per class'.format(anchors_per_cls))

    # Create indices matrix
    all_indices = []
    for _ in range(low_range, high_range):
        class_indices = []
        all_indices.append(class_indices)

    sampler = torch.utils.data.SequentialSampler(dataset)
    dataloader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem,
    )

    features, targets = _forward_features(model, dataloader)
    indices = np.arange(len(features))
    
    # Assign features to regarding label
    for i, target in enumerate(targets):
        for label in target.nonzero()[0]:
            all_indices[label-low_range].append(indices[i])

    # Select samples for each classes
    for i, label in enumerate(range(low_range, high_range)):
        class_idx = np.array(all_indices[i]) 

        if i == 0:
            all_herding_index = class_idx[_icarl_selection(features[class_idx], nb_examplars=anchors_per_cls)]
        else:
            cls_herding_index = class_idx[_icarl_selection(features[class_idx], nb_examplars=anchors_per_cls)]
            all_herding_index = np.concatenate((all_herding_index, cls_herding_index))

        
    # Remove duplicated
    # VOC hasn't ids attribute, can not remove duplicate anchors
    # herding_ds = torch.utils.data.Subset(dataset, all_herding_index)
    herding_img_ids = np.array(dataset.images)[all_herding_index].tolist()
    herding_anno_ids = np.array(dataset.annotations)[all_herding_index].tolist()
                
    return herding_img_ids, herding_anno_ids

def random_sample(dataset, anchors_per_cls, num_cls):
    random_idx = np.random.randint(low=0, high=len(dataset), size=(num_cls*anchors_per_cls,))
    
    herding_img_ids = np.array(dataset.ids)[random_idx].tolist()
    
    return herding_img_ids


class VOCBuffer(VOC):
    """refer to torch.utils.data.dataset.ConcatDataset
    maintain 1 COCO object and several [ids, include_cats]
    """
    def __init__(self, args):
        self.buffer = list()
        self.cumulative_sizes = []
        
        year = '07'
        proposals = 'edgeboxes'
        split = 'trainval'
        included=[0]
        root=args.data_path
        transform_train = build_transform(True, args)
        super().__init__(year, proposals, split, num_proposals=2000, included=included \
                         , root= root, transform=transform_train)
        
        
    def add_buffer(self, img_ids, anno_ids, included_cats):
        new_buffer = {'img_ids':img_ids, 'anno_ids':anno_ids, 'included_cats':included_cats}
        self.buffer.append(new_buffer)
        total_length = self.cumulative_sizes[-1] + len(img_ids) if len(self.cumulative_sizes) > 0 else len(img_ids)
        self.cumulative_sizes.append(total_length)

    def sample_dataset(self, model, dataset, anchors_per_cls, low_range, high_range, args, method='random'):
        num_cls = high_range-low_range
        included_cats = [*range(low_range, high_range)]
        if method == 'random':
            sample_img_ids = random_sample(dataset, anchors_per_cls, num_cls)
        elif method == 'icarl':
            sample_img_ids, herding_anno_ids = icarl_sample(model, dataset, anchors_per_cls, low_range, high_range, args)

        print('Sample {} anchors from {}-{} classes. Using {} method.'.format(
            len(sample_img_ids), low_range, high_range, method))
        self.add_buffer(sample_img_ids, herding_anno_ids, included_cats)
        
    
    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0
    
    def __getitem__(self, index):
        # get buffer index and correspond image index  
        if index < 0:
            if -index > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            index = len(self) + index
        dataset_index = bisect.bisect_right(self.cumulative_sizes, index)
        if dataset_index == 0:
            sample_index = index
        else:
            sample_index = index - self.cumulative_sizes[dataset_index - 1]
        img_id = self.buffer[dataset_index]['img_ids'][sample_index]
        anno_id = self.buffer[dataset_index]['anno_ids'][sample_index]
        included_cats = self.buffer[dataset_index]['included_cats']


        img = pil_loader(img_id)
        targets = self.parse_voc_xml(
            ET.parse(anno_id).getroot())
        targets = self.convert(targets, included_cats)
        onehot_gt = torch.zeros(20)
        onehot_gt.scatter_(dim=0, index=targets, src=torch.ones(80))

        return self.transform(img), onehot_gt
    

    def convert(self, target, included_cats):
        anno = target['annotation']
        classes = []
        objects = anno['object']
        if not isinstance(objects, list):
            objects = [objects]
        for obj in objects:
            cat = self.CLASSES.index(obj['name'])
            difficult = int(obj['difficult'])
            if included_cats == [] or cat in included_cats:   
                if not difficult:
                    classes.append(cat)
        classes = torch.as_tensor(classes).long()

        return classes
    
    def class_stats(self):
        ids = defaultdict(set)
        for name in self.get_split_filenames():
            gt_cats = self.read_annotations(name, included_cats=[])
            for cid in gt_cats:
                ids[int(cid)].add(name)
        return ids
    
    def read_annotations(self, name, included_cats):        
        tree = ET.parse('%sAnnotations/%s.xml' % (self.root, name))
        target = self.parse_voc_xml(tree.getroot())
        return self.convert(target, included_cats)
    