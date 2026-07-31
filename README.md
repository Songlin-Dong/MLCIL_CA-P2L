# P2L-CA

**P2L-CA: An Effective Parameter Tuning Framework for Rehearsal-Free Multi-Label Class-Incremental Learning**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2601.12714)

Official implementation of P2L-CA, a parameter-efficient and rehearsal-free framework for Multi-Label Class-Incremental Learning (MLCIL). P2L-CA integrates a **Prompt-to-Label (P2L)** module, which uses class-specific prompts to disentangle co-occurring categories, with a **Continuous Adapter (CA)** module that bridges the domain gap between pre-trained models and downstream tasks. The method requires no memory buffer and updates only a small set of trainable parameters.

## Highlights

- **Rehearsal-free**: no exemplar storage, addressing privacy and storage concerns.
- **Parameter-efficient**: frozen backbone with lightweight prompts and adapters.
- **State-of-the-art** on MS-COCO and PASCAL VOC MLCIL benchmarks, with strong generalization to single-label CIL (CIFAR-100).

## Installation

```bash
git clone https://github.com/<user>/P2L-CA.git
cd P2L-CA
pip install -r requirements.txt
```

## Data Preparation

Download MS-COCO, PASCAL VOC, and CIFAR-100, and organize them under `./data`. See `data/README.md` for the expected structure and the incremental splits.

## Training

```bash
python main.py --config configs/coco_b40c10.yaml
```

Replace the config to switch datasets/protocols (e.g. `voc_b10c2.yaml`, `coco_b20c4.yaml`).

##  pretrained models

CLIP pretrained ViT-B: ./pretrained_models/ViT-B-16.pt
ImageNet21k pretrained ViT-B: ./pretrained_models/ViT-B_16.npz

## Status

The paper is currently under review. Code and pretrained checkpoints will be updated upon acceptance. A preprint is available on [arXiv](https://arxiv.org/abs/2601.12714).

## Citation

```bibtex
@article{dong2025p2lca,
  title   = {P2L-CA: An Effective Parameter Tuning Framework for Rehearsal-Free Multi-Label Class-Incremental Learning},
  author  = {Dong, Songlin and others},
  journal = {arXiv preprint arXiv:2601.12714},
  year    = {2025}
}
```
