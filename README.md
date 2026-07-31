# code structure
* main.py 程序入口
* engine.py 训练核心代码
* models/ 模型代码

# pretrained models
* CLIP pretrained ViT-B: ./pretrained_models/ViT-B-16.pt
* ImageNet21k pretrained ViT-B: ./pretrained_models/ViT-B_16.npz

# train command
python -m torch.distributed.launch --nproc_per_node 1 --master_port=20000 main.py \
--options configs/ca.yaml \
nb_classes 80 base_classes 10 task_size 10