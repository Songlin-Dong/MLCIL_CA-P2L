CUDA_VISIBLE_DEVICES=2 python -m torch.distributed.launch --nproc_per_node 1 --master_port=20000 main.py \
--options configs/ca_p2l.yaml \
nb_classes 80 base_classes 40 task_size 10