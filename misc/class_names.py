from misc.coco_loader import coco_ids_to_cats, coco_fake2real
from misc.voc_loader import VOC_CATS
coco_classnames = {k: coco_ids_to_cats[v] for k, v in coco_fake2real.items()}
voc_classnames = {k: v for k, v in enumerate(VOC_CATS)}
# print(list(coco_classnames.values()))