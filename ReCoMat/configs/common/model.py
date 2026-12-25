import torch.nn as nn
from functools import partial

from detectron2.config import LazyCall as L
from modeling import ReCoMat, MattingCriterion, Detail_Capture, ViT, ViT_Teacher

# ReCoMat-S configuration (ViT-S backbone).
embed_dim, num_heads = 384, 6

model = L(ReCoMat)(
    teacher_backbone=L(ViT_Teacher)(
        in_chans=4,
        img_size=512,
        patch_size=16,
        embed_dim=embed_dim,
        depth=12,
        num_heads=num_heads,
        drop_path_rate=0,
        window_size=14,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        window_block_indexes=[],
        residual_block_indexes=[2, 5, 8, 11],
        use_rel_pos=True,
        out_feature="last_feat",
    ),
    backbone=L(ViT)(
        in_chans=4,
        img_size=512,
        patch_size=16,
        embed_dim=embed_dim,
        depth=12,
        num_heads=num_heads,
        drop_path_rate=0,
        window_size=14,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        window_block_indexes=[0, 1, 3, 4, 6, 7, 9, 10],
        residual_block_indexes=[2, 5, 8, 11],
        use_rel_pos=True,
        out_feature="last_feat",
        topk=0.25,
        multi_score=True,
        max_number_token=18500,
        use_relation_compensation=True,
    ),
    criterion=L(MattingCriterion)(
        losses=[
            "unknown_l1_loss",
            "known_l1_loss",
            "loss_pha_laplacian",
            "loss_gradient_penalty",
        ]
    ),
    pixel_mean=[123.675 / 255.0, 116.280 / 255.0, 103.530 / 255.0],
    pixel_std=[58.395 / 255.0, 57.120 / 255.0, 57.375 / 255.0],
    input_format="RGB",
    size_divisibility=32,
    decoder=L(Detail_Capture)(in_chans=embed_dim),
    distill=True,
    distillation_loss_weight=1.0,
    compression_loss_weight=1.0,
    propagation_loss_weight=0.5,
)
