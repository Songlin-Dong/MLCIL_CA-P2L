# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for l2p implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
# from timm.models.registry import register_model
from timm.models import register_model

from torch import nn

def tresnet_m(args, **kwargs):
    """ tresnet_m with cross attention module
    """
    from models.tresnet import Tresnet_L_CA, Tresnet_M_CA, TResnetM, TResnetL
    tresnet_kwargs = dict(num_classes=args.nb_classes if args.train_mask else args.base_classes)
    model = TResnetM(tresnet_kwargs)
    return model

def tresnet_m_ca(args, **kwargs):
    """ tresnet_m with cross attention module
    """
    from models.tresnet import Tresnet_L_CA, Tresnet_M_CA, TResnetM, TResnetL
    tresnet_kwargs = dict(layers=[3, 4, 11, 3], in_chans=3, num_classes=args.base_classes, 
                          width_factor=1.0, do_bottleneck_head=args.do_bottleneck_head, )

    ca_kwargs = dict(embed_dim=args.ca_embed_dim, depth=args.ca_depth, 
                    num_heads=args.ca_num_heads, use_pos_embed=args.ca_use_pos_embed,
                    mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                    drop_path_rate=0., norm_layer='layer', use_head_div=args.ca_use_head_div,)
    
    model_kwargs = {**tresnet_kwargs, **ca_kwargs, **kwargs}
    model = Tresnet_M_CA(**model_kwargs)
    return model




def tresnet_l_ca(args, **kwargs):
    """ tresnet_m with cross attention module
    """
    from models.tresnet import Tresnet_L_CA, Tresnet_M_CA, TResnetM, TResnetL
    tresnet_kwargs = dict(layers=[4, 5, 18, 3], in_chans=3, num_classes=args.base_classes, 
                          width_factor=1.2, do_bottleneck_head=args.do_bottleneck_head, )

    ca_kwargs = dict(embed_dim=args.ca_embed_dim, depth=args.ca_depth, 
                    num_heads=args.ca_num_heads, use_pos_embed=args.ca_use_pos_embed,
                    mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                    drop_path_rate=0., norm_layer='layer', use_head_div=args.ca_use_head_div,)
    
    model_kwargs = {**tresnet_kwargs, **ca_kwargs, **kwargs}
    model = Tresnet_L_CA(**model_kwargs)
    return model


def vit_base_patch16_224_dual_prompt(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    from models.dual.vision_transformer import _create_vision_transformer as _create_vision_transformer_dual
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer_dual('vit_base_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


def vit_base_patch16_224_l2p(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    from models.l2p.vision_transformer import _create_vision_transformer
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224', pretrained=pretrained, **model_kwargs)
    return model

def vit_base_patch16_clip_224(pretrained=False, **kwargs):
    """ ViT-B/16 CLIP image tower
    """
    from models.l2p_clip.vision_transformer_my import _create_vision_transformer as _create_vision_transformer_clip
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, pre_norm=True, norm_layer=nn.LayerNorm)
    model = _create_vision_transformer_clip(
        'vit_base_patch16_clip_224', pretrained=pretrained, **dict(model_kwargs, **kwargs))
    return model


def vit_base_patch16_224_ca(**kwargs):
    """ ViT-Tiny (Vit-Ti/16)
    """
    from models.vit.vit_ca import VisionTransformer_CA
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = VisionTransformer_CA(**model_kwargs)
    return model