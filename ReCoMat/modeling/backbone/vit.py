import logging
import math
import fvcore.nn.weight_init as weight_init
import torch
import torch.nn as nn
from torch.nn import functional as F
from detectron2.layers import CNNBlockBase, Conv2d, get_norm
from detectron2.modeling.backbone.fpn import _assert_strides_are_log2_contiguous
from fairscale.nn.checkpoint import checkpoint_wrapper
from timm.models.layers import DropPath, Mlp, trunc_normal_
from functools import partial
from .backbone import Backbone
from .utils import (
    PatchEmbed,
    add_decomposed_rel_pos,
    get_abs_pos,
    window_partition,
    window_unpartition,
    Router
)

logger = logging.getLogger(__name__)


__all__ = ["ViT"]

# Variant: MS-CTM with unknown-only token compensation.
# Known-region compensation is removed in both training and inference.
# Global-context propagation loss is applied only to unknown-region 2-tokens.


class Attention(nn.Module):
    """Multi-head Attention block with relative position embeddings."""

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        input_size=None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads.
            qkv_bias (bool:  If True, add a learnable bias to query, key, value.
            rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            # initialize relative positional embeddings
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

            if not rel_pos_zero_init:
                trunc_normal_(self.rel_pos_h, std=0.02)
                trunc_normal_(self.rel_pos_w, std=0.02)

    def softmax_with_policy(self, attn, policy, eps=1e-6):
        B, N, _ = policy.size() # 128, 197, 1
        B, H, N, N = attn.size()
        attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N)
        attn_policy = attn_policy + (1.0 - attn_policy) * eye # 目的是将对角线上的token计算attention
        max_att = torch.max(attn, dim=-1, keepdim=True)[0]
        attn = attn - max_att
        # attn = attn.exp_() * attn_policy
        # return attn / attn.sum(dim=-1, keepdim=True)

        # for stable training
        attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)
        attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)
        return attn.type_as(max_att)


    def forward(self, x, policy, H, W): # total FLOPs: 4 * B * hw * dim * dim +  2 * B * hw * hw * dim
        if x.ndim == 4:
            B, H, W, _ = x.shape
            N = H*W
        else:      
            B, N, _ = x.shape
        
        
        # qkv with shape (3, B, nHead, H * W, C) self.qkv.flops: b * hw * dim * dim * 3
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4) # 6.341787648 reshape和permute没有FLOPs
        # q, k, v with shape (B * nHead, H * W, C)
        q, k, v = qkv.reshape(3, B * self.num_heads, N, -1).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1) # 5.637144576 (B * hw * hw * dim) 14 * 1024*1024*384

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))

        if policy is None:
            attn = attn.softmax(dim=-1)
        else:
            attn = self.softmax_with_policy(attn.reshape(B, self.num_heads, N, N), policy).reshape(B*self.num_heads, N, N)

        #  # 5.637144576 (B * hw * hw * dim)
        if x.ndim == 4:
            x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1) 
        else:
            x = (attn @ v).view(B, self.num_heads, N, -1).permute(0, 2, 1, 3).reshape(B, N, -1)

        x = self.proj(x) # 2.113929216 (B * hw * dim * dim) 14 * 1024 * 384 * 384

        return x

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class ResBottleneckBlock(CNNBlockBase):
    """
    The standard bottleneck residual block without the last activation layer.
    It contains 3 conv layers with kernels 1x1, 3x3, 1x1.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        bottleneck_channels,
        norm="LN",
        act_layer=nn.GELU,
        conv_kernels=3,
        conv_paddings=1,
    ):
        """
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            bottleneck_channels (int): number of output channels for the 3x3
                "bottleneck" conv layers.
            norm (str or callable): normalization for all conv layers.
                See :func:`layers.get_norm` for supported format.
            act_layer (callable): activation for all conv layers.
        """
        super().__init__(in_channels, out_channels, 1)

        self.conv1 = Conv2d(in_channels, bottleneck_channels, 1, bias=False)
        self.norm1 = get_norm(norm, bottleneck_channels)
        self.act1 = act_layer()

        self.conv2 = Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            conv_kernels,
            padding=conv_paddings,
            bias=False,
        )
        self.norm2 = get_norm(norm, bottleneck_channels)
        self.act2 = act_layer()

        self.conv3 = Conv2d(bottleneck_channels, out_channels, 1, bias=False)
        self.norm3 = get_norm(norm, out_channels)

        for layer in [self.conv1, self.conv2, self.conv3]:
            weight_init.c2_msra_fill(layer)
        for layer in [self.norm1, self.norm2]:
            layer.weight.data.fill_(1.0)
            layer.bias.data.zero_()
        # zero init last norm layer.
        self.norm3.weight.data.zero_()
        self.norm3.bias.data.zero_()

    def forward(self, x):
        out = x
        for layer in self.children():
            out = layer(out)

        out = x + out
        return out

class ECA(nn.Module):
    def __init__(self, channels, b=1, gamma=2):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channels = channels
        self.b = b
        self.gamma = gamma
        self.conv = nn.Conv1d(
            1,
            1,
            kernel_size=self.kernel_size(),
            padding=(self.kernel_size() - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def kernel_size(self):
        k = int(abs((math.log2(self.channels) / self.gamma) + self.b / self.gamma))
        out = k if k % 2 else k + 1
        return out

    def forward(self, x):

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)



# class MSCTM(nn.Module):
#     """Efficient Block to replace the Original Transformer Block"""
#     def __init__(self, dim, expand_ratio = 2, kernel_size = 5):
#         super(MSCTM, self).__init__()
#         self.fc1 = nn.Linear(dim, dim*expand_ratio)
#         self.act1 = nn.GELU()
#         self.dwconv = nn.Conv2d(dim*expand_ratio, dim*expand_ratio, kernel_size=(kernel_size, kernel_size), groups=dim*expand_ratio, padding=(kernel_size//2, kernel_size//2))
#         self.act2 = nn.GELU()
#         self.fc2 = nn.Linear(dim*expand_ratio, dim)
#         self.eca = ECA(dim)
    
#     def forward(self, x, prev_msa=None):
#         x = self.act1(self.fc1(x))
#         x = self.act2(self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
#         x =  self.fc2(x)
#         y = x + self.eca(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
#         return y

class MSCTM(nn.Module):
    """
    Multi-Scale Convolutional Token Mixer (MS-CTM).

    Goal:
    - Keep sim(MS-CTM features) in a stable same-branch feature space.
    - Reduce computation compared with original C->2C->C local mixer.
    - Avoid explicit branch scale; use small-init output projection instead.
    - Return token update only. Do not add residual inside.
    """
    def __init__(
        self,
        dim,
        expand_ratio=2,      # kept for compatibility, not used
        kernel_size=5,
        bottleneck_ratio=4,
        out_init_std=1e-3,
    ):
        super(MSCTM, self).__init__()

        hidden_dim = max(dim // bottleneck_ratio, 32)

        self.norm = nn.LayerNorm(dim)

        # Low-rank full-channel mixing: C -> C/r
        self.reduce = nn.Conv2d(
            dim,
            hidden_dim,
            kernel_size=1,
            bias=False,
        )

        # Multi-scale depthwise local mixing in bottleneck space
        self.dwconv3 = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
            bias=False,
        )

        self.dwconv5 = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim,
            bias=False,
        )

        self.act = nn.GELU()

        # Channel recalibration in bottleneck space
        self.eca = ECA(hidden_dim)

        # Low-rank full-channel mixing: C/r -> C
        self.expand = nn.Conv2d(
            hidden_dim,
            dim,
            kernel_size=1,
            bias=False,
        )

        # Manual initialization.
        # ViT._init_weights only reinitializes nn.Linear / nn.LayerNorm,
        # so Conv2d initialization here will be preserved.
        nn.init.kaiming_normal_(self.reduce.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.dwconv3.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.dwconv5.weight, mode="fan_out", nonlinearity="linear")
        nn.init.normal_(self.expand.weight, std=out_init_std)

    def forward(self, x, prev_msa=None):
        # x: [B, H, W, C]

        u = self.norm(x)
        u = u.permute(0, 3, 1, 2)  # [B, C, H, W]

        z = self.reduce(u)         # [B, C/r, H, W]

        local = self.dwconv3(z) + self.dwconv5(z)
        z = z + self.act(local)    # hidden residual, not outer residual

        z = z + self.eca(z)

        y = self.expand(z)         # [B, C, H, W]
        y = y.permute(0, 2, 3, 1)  # [B, H, W, C]

        return y




 
class RelationGuidedContextCompensation(nn.Module):
    """
    Relation-guided contextual compensation for non-global-attention tokens.

    目标版本：
    1) k' = 2k，即 2token = Top(2k) - Top(k)；
    2) 方案2：先补偿输入，再进入 MS-CTM，即 g(x_i + lambda * Delta_i)；
    3) unknown 区域：所有 unknown 2token 与所有 unknown 1token 交互，不再限制局部邻域；
    4) known 区域：训练和推理均不再进行补偿，降低 latency 并避免稳定区域过度扰动；
    5) 补偿权重去掉 router score，只保留 feature similarity 与 normalized spatial distance：
          logit_ji = alpha_feat * cos(x_j, x_i) - alpha_pos * d_norm(j,i)^2
    6) 若某个 2token 没有可用 1token，则 Delta=0，等价于不补偿。
    """
    def __init__(
        self,
        max_unknown_sources=None,
        unknown_threshold=0.25,
        init_alpha_pos=1.0,
        init_alpha_score=1.0,  # 保留接口兼容性；本版本不使用 router score。
        init_alpha_feat=0.1,
        init_unknown_gate=0.5,
        init_known_gate=0.25,  # 保留接口兼容性；本版本统一使用一个 gate。
        unknown_chunk_size=512,
    ):
        super().__init__()
        # 保留这些参数名，避免 config 兼容性问题。
        self.max_unknown_sources = max_unknown_sources
        self.unknown_threshold = unknown_threshold
        self.unknown_chunk_size = int(unknown_chunk_size)

        self.log_alpha_pos = nn.Parameter(torch.log(torch.tensor(float(init_alpha_pos))))
        self.log_alpha_feat = nn.Parameter(torch.log(torch.tensor(float(init_alpha_feat))))
        # 注意：不再定义 log_alpha_score，避免 DDP 出现 unused parameter。
        self.unknown_gate_logit = nn.Parameter(torch.logit(torch.tensor(float(init_unknown_gate))))

        # known 区域 8 邻域：3x3 去掉中心点。
        self.known_neighbor_offsets = [
            (dy, dx)
            for dy in range(-1, 2)
            for dx in range(-1, 2)
            if not (dy == 0 and dx == 0)
        ]

    @staticmethod
    def _shift_2d(x, dy, dx, fill=0.0):
        """将 [B,H,W,C] 或 [B,H,W,1] 张量按空间方向平移，越界处填 fill。"""
        B, H, W, C = x.shape
        pad_top = max(dy, 0)
        pad_bottom = max(-dy, 0)
        pad_left = max(dx, 0)
        pad_right = max(-dx, 0)
        x_cf = x.permute(0, 3, 1, 2)
        x_pad = F.pad(x_cf, (pad_left, pad_right, pad_top, pad_bottom), value=fill)
        y0 = pad_bottom
        x0 = pad_right
        out = x_pad[:, :, y0:y0 + H, x0:x0 + W]
        return out.permute(0, 2, 3, 1)

    @staticmethod
    def _build_unknown_mask(token_trimap, threshold=0.25):
        """
        token_trimap: [B,N] 或 [B,H,W,1]，取值通常接近 0 / 0.5 / 1。
        unknown 判定采用区间方式，避免 patch pooling 后不是严格 0.5。
        """
        if token_trimap is None:
            return None
        if token_trimap.ndim == 2:
            # reshape 在 forward 中完成；这里仅保留接口。
            raise ValueError("token_trimap should be reshaped before _build_unknown_mask")
        tt = token_trimap.float()
        return ((tt > threshold) & (tt < (1.0 - threshold))).to(tt.dtype)

    def _known_8_delta(self, target_feat, source_feat, one_mask, two_mask, known_mask, alpha_pos, alpha_feat):
        """
        known 区域：2token 只从 8 邻域内 known 1token 读取补偿。
        logit = alpha_feat * cos(x_j, x_i) - alpha_pos * d^2。
        8 邻域内 d^2 只为 1 或 2，因此不额外归一化。
        """
        score_dtype = torch.float32
        source_mask = (one_mask * known_mask).float()
        target_mask = (two_mask * known_mask).to(source_feat.dtype)

        target_norm = F.normalize(target_feat.float(), dim=-1, eps=1e-6)
        alpha_pos_f = alpha_pos.float()
        alpha_feat_f = alpha_feat.float()

        logit_shape = source_mask.shape
        max_logit = torch.full_like(source_mask, -1e4, dtype=score_dtype)

        for dy, dx in self.known_neighbor_offsets:
            shifted_mask = self._shift_2d(source_mask, dy, dx, fill=0.0).float()
            shifted_norm = self._shift_2d(target_norm, dy, dx, fill=0.0)
            sim = (target_norm * shifted_norm).sum(dim=-1, keepdim=True)
            dist2 = float(dy * dy + dx * dx)
            logit = alpha_feat_f * sim - alpha_pos_f * dist2
            logit = logit.masked_fill(shifted_mask <= 0.5, -1e4)
            max_logit = torch.maximum(max_logit, logit)

        delta = torch.zeros_like(source_feat)
        denom = torch.zeros_like(source_mask, dtype=score_dtype)
        hit = torch.zeros_like(source_mask, dtype=score_dtype)

        for dy, dx in self.known_neighbor_offsets:
            shifted_feat = self._shift_2d(source_feat, dy, dx, fill=0.0)
            shifted_mask = self._shift_2d(source_mask, dy, dx, fill=0.0).float()
            shifted_norm = self._shift_2d(target_norm, dy, dx, fill=0.0)
            sim = (target_norm * shifted_norm).sum(dim=-1, keepdim=True)
            dist2 = float(dy * dy + dx * dx)
            logit = alpha_feat_f * sim - alpha_pos_f * dist2
            logit = logit.masked_fill(shifted_mask <= 0.5, -1e4)

            weight = torch.exp(logit - max_logit) * shifted_mask
            denom = denom + weight
            hit = hit + shifted_mask
            delta = delta + weight.to(source_feat.dtype) * shifted_feat

        delta = delta / denom.clamp_min(1e-6).to(delta.dtype)
        hit = (hit > 0.5).to(delta.dtype)
        return delta * target_mask * hit

    def _known_8_delta_unfold(self, target_feat, source_feat, one_mask, two_mask, known_mask, alpha_pos, alpha_feat):
        """
        Vectorized known-region 8-neighbor compensation.

        This function is mathematically equivalent to _known_8_delta, but removes
        the two Python loops over 8 neighbor directions by using F.unfold.
        Numerical results can differ only by normal floating-point round-off caused
        by a different reduction order.
        """
        B, H, W, C = source_feat.shape
        N = H * W
        dtype = source_feat.dtype
        device = source_feat.device

        source_mask = (one_mask * known_mask).float()       # [B,H,W,1]
        target_mask = (two_mask * known_mask).to(dtype)     # [B,H,W,1]
        target_norm = F.normalize(target_feat.float(), dim=-1, eps=1e-6)

        source_feat_cf = source_feat.permute(0, 3, 1, 2)    # [B,C,H,W]
        target_norm_cf = target_norm.permute(0, 3, 1, 2)    # [B,C,H,W]
        source_mask_cf = source_mask.permute(0, 3, 1, 2)    # [B,1,H,W]

        neigh_feat = F.unfold(source_feat_cf, kernel_size=3, padding=1)
        neigh_feat = neigh_feat.view(B, C, 9, N).permute(0, 3, 2, 1)  # [B,N,9,C]

        neigh_norm = F.unfold(target_norm_cf, kernel_size=3, padding=1)
        neigh_norm = neigh_norm.view(B, C, 9, N).permute(0, 3, 2, 1)  # [B,N,9,C]

        neigh_mask = F.unfold(source_mask_cf, kernel_size=3, padding=1)
        neigh_mask = neigh_mask.view(B, 1, 9, N).permute(0, 3, 2, 1)  # [B,N,9,1]

        # F.unfold order is:
        # top-left, top, top-right, left, center, right, bottom-left, bottom, bottom-right.
        # The original implementation removes the center token from the 8-neighbor set.
        center = 4
        neigh_mask = neigh_mask.clone()
        neigh_mask[:, :, center:center + 1, :] = 0.0

        target_norm_flat = target_norm.reshape(B, N, C).unsqueeze(2)  # [B,N,1,C]
        sim = (target_norm_flat * neigh_norm).sum(dim=-1, keepdim=True)  # [B,N,9,1]

        dist2 = torch.tensor(
            [2.0, 1.0, 2.0,
             1.0, 0.0, 1.0,
             2.0, 1.0, 2.0],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 9, 1)

        logit = alpha_feat.float() * sim - alpha_pos.float() * dist2
        logit = logit.masked_fill(neigh_mask <= 0.5, -1e4)

        max_logit = logit.max(dim=2, keepdim=True).values
        weight = torch.exp(logit - max_logit) * neigh_mask
        denom = weight.sum(dim=2, keepdim=True).clamp_min(1e-6)

        delta = (weight.to(dtype) * neigh_feat).sum(dim=2) / denom.squeeze(2).to(dtype)  # [B,N,C]
        hit = (neigh_mask.sum(dim=2) > 0.5).to(dtype)  # [B,N,1]
        delta = delta * hit

        return delta.reshape(B, H, W, C) * target_mask

    def _unknown_all_delta_parallel_exact(self, target_feat, source_feat, one_mask, two_mask, unknown_mask, alpha_pos, alpha_feat):
        """
        Parallel exact unknown-region compensation.

        Compared with _unknown_all_delta, this version keeps the same effective
        source/target token sets and the same compensation formula, but pads the
        ragged per-sample token sets to [B, T_max, C] and [B, S_max, C]. The main
        computation is then performed by batched matrix multiplication.

        Therefore, the mathematical result is unchanged. Bitwise equality is not
        guaranteed because top-k/gather changes the reduction order and because
        GPU kernels may accumulate floating-point values in a different order.
        In practice, differences should only be tiny numerical round-off errors.

        Note: this exact parallel version can use more temporary memory than the
        chunked implementation because it materializes [B, T_max, S_max].
        """
        B, H, W, C = source_feat.shape
        N = H * W
        dtype = source_feat.dtype
        device = source_feat.device

        target_norm_all = F.normalize(target_feat.float(), dim=-1, eps=1e-6).reshape(B, N, C)
        source_norm_all = target_norm_all
        source_value_all = source_feat.reshape(B, N, C)

        unknown_flat = unknown_mask.reshape(B, N) > 0.5
        one_flat = one_mask.reshape(B, N) > 0.5
        two_flat = two_mask.reshape(B, N) > 0.5

        source_valid = unknown_flat & one_flat
        target_valid = unknown_flat & two_flat

        # Keep the original diagnostic truncation behavior. The old implementation
        # used src_idx[:max_unknown_sources], i.e. spatial order, not router-score order.
        source_count = source_valid.sum(dim=1)
        if self.max_unknown_sources is not None:
            source_count = source_count.clamp_max(int(self.max_unknown_sources))
        target_count = target_valid.sum(dim=1)

        S_max = int(source_count.max().item()) if source_count.numel() > 0 else 0
        T_max = int(target_count.max().item()) if target_count.numel() > 0 else 0
        if S_max == 0 or T_max == 0:
            return torch.zeros_like(source_feat)

        # Build spatial-order ranks so that selecting top-k with the negative rank
        # preserves the old src_idx[:max_unknown_sources] behavior.
        spatial_order = torch.arange(N, device=device).view(1, N).expand(B, N)
        source_rank_score = (-spatial_order).float().masked_fill(~source_valid, -1e9)
        target_rank_score = (-spatial_order).float().masked_fill(~target_valid, -1e9)

        source_score, source_idx = torch.topk(source_rank_score, k=S_max, dim=1, largest=True, sorted=True)
        target_score, target_idx = torch.topk(target_rank_score, k=T_max, dim=1, largest=True, sorted=True)
        source_has = source_score > -1e8  # [B,S_max]
        target_has = target_score > -1e8  # [B,T_max]

        source_idx_c = source_idx.unsqueeze(-1).expand(-1, -1, C)
        target_idx_c = target_idx.unsqueeze(-1).expand(-1, -1, C)
        src_norm = source_norm_all.gather(1, source_idx_c)       # [B,S,C]
        src_value = source_value_all.gather(1, source_idx_c)     # [B,S,C]
        tgt_norm = target_norm_all.gather(1, target_idx_c)       # [B,T,C]

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )
        coords = torch.stack([
            yy.reshape(-1) / max(float(H - 1), 1.0),
            xx.reshape(-1) / max(float(W - 1), 1.0),
        ], dim=-1)  # [N,2]
        coords_b = coords.unsqueeze(0).expand(B, N, 2)
        src_coord = coords_b.gather(1, source_idx.unsqueeze(-1).expand(-1, -1, 2))  # [B,S,2]
        tgt_coord = coords_b.gather(1, target_idx.unsqueeze(-1).expand(-1, -1, 2))  # [B,T,2]

        sim = torch.bmm(tgt_norm, src_norm.transpose(1, 2))  # [B,T,S]
        dist2 = ((tgt_coord[:, :, None, :] - src_coord[:, None, :, :]) ** 2).sum(dim=-1)
        logit = alpha_feat.float() * sim - alpha_pos.float() * dist2
        logit = logit.masked_fill(~source_has[:, None, :], -1e4)

        # Match the old softmax-over-valid-sources behavior while ensuring padded
        # invalid sources contribute exactly zero.
        max_logit = logit.max(dim=-1, keepdim=True).values
        weight = torch.exp(logit - max_logit) * source_has[:, None, :].to(logit.dtype)
        weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        weight = weight.to(dtype)

        delta_target = torch.bmm(weight, src_value.to(dtype)).to(dtype)  # [B,T,C]
        delta_target = delta_target * target_has.unsqueeze(-1).to(dtype)

        delta_all = torch.zeros(B, N, C, device=device, dtype=dtype)
        delta_all.scatter_(1, target_idx.unsqueeze(-1).expand(-1, -1, C), delta_target)

        return delta_all.reshape(B, H, W, C) * two_mask.to(dtype) * unknown_mask.to(dtype)

    def _unknown_all_delta(self, target_feat, source_feat, one_mask, two_mask, unknown_mask, alpha_pos, alpha_feat):
        """Backward-compatible alias for the exact parallel unknown compensation."""
        return self._unknown_all_delta_parallel_exact(
            target_feat=target_feat,
            source_feat=source_feat,
            one_mask=one_mask,
            two_mask=two_mask,
            unknown_mask=unknown_mask,
            alpha_pos=alpha_pos,
            alpha_feat=alpha_feat,
        )

    def forward(self, x, source_feat, policy, comp_policy, router_score, token_trimap=None):
        """
        返回 fast_input = x + lambda * Delta。
        注意：router_score 保留为接口参数，但本版本不参与补偿权重。
        """
        if policy is None or comp_policy is None or source_feat is None:
            return x

        B, H, W, C = x.shape
        one_mask = policy.reshape(B, H, W, 1).to(x.dtype)
        two_mask = comp_policy.reshape(B, H, W, 1).to(x.dtype)

        alpha_pos = torch.exp(self.log_alpha_pos).to(x.dtype)
        alpha_feat = torch.exp(self.log_alpha_feat).to(x.dtype)
        lambda_c = torch.sigmoid(self.unknown_gate_logit).to(x.dtype)

        if token_trimap is not None:
            token_trimap_map = token_trimap.reshape(B, H, W, 1)
            unknown_mask = self._build_unknown_mask(token_trimap_map, self.unknown_threshold).to(x.dtype)
        else:
                # 没有 trimap 时不做 unknown compensation，避免错误地全图交互。
            unknown_mask = torch.zeros(B, H, W, 1, device=x.device, dtype=x.dtype)

        # Unknown-only compensation version:
        # - training and inference both remove known-region compensation.
        # - only unknown 2-tokens read compensation from unknown 1-tokens.
        # - _unknown_all_delta is an exact parallel implementation based on batched matmul.
        delta_unknown = self._unknown_all_delta(
            target_feat=x,
            source_feat=source_feat,
            one_mask=one_mask,
            two_mask=two_mask,
            unknown_mask=unknown_mask,
            alpha_pos=alpha_pos,
            alpha_feat=alpha_feat,
        )

        return x + lambda_c * delta_unknown


class EfficientBlock_ALR(nn.ModuleList): # from rething attention AAAI
    def __init__(self, model_dimension=128):
        super(EfficientBlock_ALR, self).__init__()
        # self.sentence_length=sentence_length
        self.model_dimension = model_dimension
        self.width = self.model_dimension
        self.layers=list()
        widths=[1,2,1]
        self.depth=len(widths)-1
        self.layers=nn.ModuleList()
        for i in range(self.depth):
            self.layers.extend([nn.LayerNorm(self.width * widths[i]),nn.Linear(self.width * widths[i], self.width * widths[i+1])])
            if(i<self.depth-1):
                # self.layers.append(nn.LeakyReLU()) # 原论文用这个
                self.layers.append(nn.GELU())

    def forward(self,x):
        for layer in self.layers:
            x = layer(x)
        return x

class Block(nn.Module):
    """Transformer blocks with support of window attention and residual propagation blocks"""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        use_cc_attn = False,
        use_residual_block=False,
        use_convnext_block=False,
        input_size=None,
        res_conv_kernel_size=3,
        res_conv_padding=1,
        use_efficient_block = False,
        use_relation_compensation = True,
        max_unknown_sources = None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path (float): Stochastic depth rate.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then not
                use window attention.
            use_residual_block (bool): If True, use a residual block after the MLP block.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)

        self.window_size = window_size
        self.use_efficient_block = use_efficient_block
        if use_efficient_block:
            self.efficient_block = MSCTM(dim = dim)
            # ReCoMat 修改 2：每个带 MS-CTM 的 block 配置一个分层补偿模块。
            self.relation_compensation = RelationGuidedContextCompensation(max_unknown_sources=max_unknown_sources) if use_relation_compensation else None
        else:
            self.relation_compensation = None

        self.use_residual_block = use_residual_block
        if use_residual_block:
            # Use a residual block with bottleneck channel as dim // 2
            self.residual = ResBottleneckBlock(
                in_channels=dim,
                out_channels=dim,
                bottleneck_channels=dim // 2,
                norm="LN",
                act_layer=act_layer,
                conv_kernels=res_conv_kernel_size,
                conv_paddings=res_conv_padding,
            )
        self.use_convnext_block = use_convnext_block
        if use_convnext_block:
            self.convnext = ConvNextBlock(dim = dim)

        if use_cc_attn:
            self.attn = CrissCrossAttention(dim)

    def msa_forward(self, x, policy, H, W):
        # shortcut = x
        x = self.norm1(x) # 0.27525
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

            x = self.attn(x, policy, H = H, W = W)
            
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        else:
            x = self.attn(x, policy, H = H, W = W)


        x =  self.drop_path(x)

        return x

    def mlp_forward(self, x): 
        return self.drop_path(self.mlp(self.norm2(x)))

    @staticmethod
    def _masked_feature_mse(pred, target, mask):
        """Masked MSE over token features. pred/target: [B,N,C], mask: [B,N,1]."""
        mask = mask.to(pred.dtype)
        denom = (mask.sum() * pred.shape[-1]).clamp_min(1.0)
        return (((pred - target.to(pred.dtype)) ** 2) * mask).sum() / denom

    def forward(self, x, policy=None, comp_policy=None, router_score=None, token_trimap=None):
        B, H, W, C = x.shape
        N = H * W
        shortcut = x
        
        if self.use_efficient_block:
            if self.training:
                # 1) 先计算 1token 的 GA 输出，作为补偿源。
                slow_msa = self.msa_forward(x, policy, H, W).reshape(B, N, C)
                slow_full = (slow_msa * policy).reshape(B, H, W, C)

                # 2) 方案2：先进入 MS-CTM，再对 MS-CTM 输出做残差补偿。
                fast_msa = self.efficient_block(x)
                if self.relation_compensation is not None:
                    fast_msa = self.relation_compensation(
                        x=fast_msa,
                        source_feat=slow_full,
                        policy=policy,
                        comp_policy=comp_policy,
                        router_score=router_score,
                        token_trimap=token_trimap,
                    )

                fast_msa_flat = fast_msa.reshape(B, -1, C)

                # 3) 新增补偿监督：让补偿后的 2token MS-CTM 输出逼近
                #    “若 1token+2token 一起进入 GA”得到的 full-token reference feature。
                propagation_loss = None
                if comp_policy is not None and torch.any(comp_policy > 0.5):
                    # Unknown-only reference-feature supervision:
                    # only unknown-region 2-tokens are encouraged to approximate
                    # the reference global-attention feature obtained by sending 1-token + 2-token to GA.
                    reference_policy = torch.clamp(policy.detach() + comp_policy.detach(), 0.0, 1.0)
                    with torch.no_grad():
                        reference_features = self.msa_forward(x.detach(), reference_policy, H, W).reshape(B, N, C)

                    if self.relation_compensation is not None and token_trimap is not None:
                        token_trimap_map = token_trimap.reshape(B, H, W, 1)
                        unknown_mask = self.relation_compensation._build_unknown_mask(
                            token_trimap_map,
                            self.relation_compensation.unknown_threshold,
                        ).reshape(B, N, 1).to(comp_policy.dtype)
                    else:
                        unknown_mask = torch.zeros_like(comp_policy)

                    propagation_loss_mask = comp_policy.detach() * unknown_mask.detach()
                    propagation_loss = self._masked_feature_mse(fast_msa_flat, reference_features, propagation_loss_mask)

                msa = (slow_msa * policy + fast_msa_flat * (1. - policy)).reshape(B, H, W, C)
            else:
                selected_indices = policy.squeeze(-1).bool()
                slow_full = torch.zeros_like(x)
                slow_msa = None

                if torch.any(selected_indices == 1):
                    selected_x = x.reshape(B, -1, C)[selected_indices].unsqueeze(0)
                    slow_msa = self.msa_forward(selected_x, policy=None, H=H, W=W)
                    slow_full_flat = slow_full.reshape(B, -1, C)
                    slow_full_flat[selected_indices] = slow_msa.reshape(-1, C).to(slow_full_flat.dtype)
                    slow_full = slow_full_flat.reshape(B, H, W, C)

                msa = self.efficient_block(x)
                if self.relation_compensation is not None:
                    msa = self.relation_compensation(
                        x=msa,
                        source_feat=slow_full,
                        policy=policy,
                        comp_policy=comp_policy,
                        router_score=router_score,
                        token_trimap=token_trimap,
                    )

                if torch.any(selected_indices == 1):
                    msa_flat = msa.reshape(B, -1, C)
                    msa_flat[selected_indices] = slow_msa.reshape(-1, C).to(msa_flat.dtype)
                    msa = msa_flat.reshape(B, H, W, C)
        else:
            msa = self.msa_forward(x, policy, H, W).reshape(B, H, W, C)

        x = shortcut + msa
        x = x + self.mlp_forward(x)

        if self.use_residual_block:
            x = self.residual(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if self.use_convnext_block:
            x = self.convnext(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        if self.training and self.use_efficient_block and 'propagation_loss' in locals() and propagation_loss is not None:
            return x, propagation_loss
        return x


class ViT(Backbone):
    """
    This module implements Vision Transformer (ViT) backbone in :paper:`vitdet`.
    "Exploring Plain Vision Transformer Backbones for Object Detection",
    https://arxiv.org/abs/2203.16527
    """

    def __init__(
        self,
        img_size=1024,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_abs_pos=True,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        window_block_indexes=(),
        residual_block_indexes=(),
        use_act_checkpoint=False,
        pretrain_img_size=224,
        pretrain_use_cls_token=True,
        out_feature="last_feat",
        res_conv_kernel_size=3, 
        res_conv_padding=1,
        topk = 1.,
        multi_score = False,
        router_module = "Ours",
        skip_all_block = False,
        max_number_token = 18500,
        use_relation_compensation = True,
        compensation_multiplier = 7,
        compensation_k = None,
        max_unknown_sources = None,
    ):
        """
        Args:
            img_size (int): Input image size.
            patch_size (int): Patch size.
            in_chans (int): Number of input image channels.
            embed_dim (int): Patch embedding dimension.
            depth (int): Depth of ViT.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path_rate (float): Stochastic depth rate.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_abs_pos (bool): If True, use absolute positional embeddings.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks.
            window_block_indexes (list): Indexes for blocks using window attention.
            residual_block_indexes (list): Indexes for blocks using conv propagation.
            use_act_checkpoint (bool): If True, use activation checkpointing.
            pretrain_img_size (int): input image size for pretraining models.
            pretrain_use_cls_token (bool): If True, pretrainig models use class token.
            out_feature (str): name of the feature from the last block.
        """
        super().__init__()

        self.pretrain_use_cls_token = pretrain_use_cls_token
        self.topk = topk
        self.multi_score = multi_score
        self.skip_all_block = skip_all_block
        self.window_block_indexes = window_block_indexes
        self.max_number_token = max_number_token
        self.router_module = router_module
        self.embed_dim = embed_dim
        # ReCoMat 修改 4：补偿策略参数。
        self.use_relation_compensation = use_relation_compensation
        self.compensation_multiplier = compensation_multiplier
        self.compensation_k = compensation_k
        self.max_unknown_sources = max_unknown_sources
        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        if use_abs_pos:
            # Initialize absolute positional embedding with pretrain image size.
            num_patches = (pretrain_img_size // patch_size) * (pretrain_img_size // patch_size)
            num_positions = (num_patches + 1) if pretrain_use_cls_token else num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, num_positions, embed_dim))
        else:
            self.pos_embed = None

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=True if (i in window_block_indexes and use_rel_pos == True) else False,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i in window_block_indexes else 0,
                use_residual_block=i in residual_block_indexes,
                input_size=(img_size // patch_size, img_size // patch_size),
                res_conv_kernel_size=res_conv_kernel_size,
                res_conv_padding=res_conv_padding,
                use_efficient_block=False if (i == 0 or i in window_block_indexes)  else True,
                use_relation_compensation=use_relation_compensation,
                max_unknown_sources=max_unknown_sources,
            )
            if use_act_checkpoint:
                block = checkpoint_wrapper(block)
            self.blocks.append(block)
        
        self.routers = nn.ModuleList()
        for i in range(depth - len(window_block_indexes)):
            router = Router(embed_dim = embed_dim)
            self.routers.append(router)


        self._out_feature_channels = {out_feature: embed_dim}
        self._out_feature_strides = {out_feature: patch_size}
        self._out_features = [out_feature]

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _get_compensation_k(self, N):
        """
        ReCoMat 修改 5：确定当前 Router 阶段的 k。
        训练阶段默认 k = int(N * topk)；推理高分辨率阶段默认 k = max_number_token。
        """
        if self.compensation_k is not None:
            k = int(self.compensation_k)
        else:
            if self.training:
                k = int(N * float(self.topk))
            else:
                k = int(self.max_number_token) if N > self.max_number_token else int(N * float(self.topk))
        return max(1, min(k, N))

    def _build_compensation_policy(self, pred_score, hard_keep_decision):
        """
        ReCoMat 修改 6：构造 2token mask。
        1token = 实际进入 GA 的 token；2token = Top-(m*k) 中未进入 GA 的 token。
        """
        if not self.use_relation_compensation:
            return None, None

        B, N, _ = pred_score.shape
        k = self._get_compensation_k(N)
        k_ref = min(int(k * self.compensation_multiplier), N)
        router_score = pred_score[..., 0] - pred_score[..., 1]
        if k_ref <= k:
            return torch.zeros_like(hard_keep_decision), router_score

        _, top_ref_idx = torch.topk(router_score, k=k_ref, dim=1, largest=True, sorted=False)
        top_ref_mask = torch.zeros_like(hard_keep_decision)
        top_ref_mask.scatter_(1, top_ref_idx.unsqueeze(-1), 1.0)
        comp_policy = top_ref_mask * (1.0 - hard_keep_decision)
        return comp_policy.detach(), router_score

    def _make_token_trimap(self, x, H_token, W_token):
        """ReCoMat 修改 7：从 4 通道输入中的 trimap 生成 patch/token 级区域标记。"""
        if x.shape[1] < 4:
            return None
        patch_h = x.shape[-2] // H_token
        patch_w = x.shape[-1] // W_token
        trimap = x[:, 3:4]
        token_trimap = F.avg_pool2d(trimap, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
        return token_trimap.flatten(2).transpose(1, 2).squeeze(-1)

    def forward(self, x):
        # ReCoMat 修改 8：保留输入 trimap，用于补偿模块区分 unknown/known token。
        input_for_trimap = x
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos(
                self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2])
            )

        B, H, W, C = x.shape
        N = H * W
        token_trimap = self._make_token_trimap(input_for_trimap, H, W)
        prev_decision = torch.ones(B, N, 1, dtype = x.dtype, device = x.device)
        out_pred_prob = []
        out_hard_keep_decision = []
        count = 0
        propagation_losses = []
        
        for i, blk in enumerate(self.blocks): # x.shape = torch.Size([16, 32, 32, 384])
            if i in self.window_block_indexes or i == 0:
                x = blk(x, policy = None)
                continue
            pred_score = self.routers[count](x.reshape(B, -1, C), prev_decision).reshape(B, -1, 2) # B, N, 2
            count = count + 1
            if self.training:
                hard_keep_decision = F.gumbel_softmax(pred_score, hard = True)[:, :, 0:1]
                out_pred_prob.append(hard_keep_decision.reshape(B, H*W))
                comp_policy, router_score_for_comp = self._build_compensation_policy(pred_score, hard_keep_decision)
                blk_out = blk(x, policy=hard_keep_decision, comp_policy=comp_policy, router_score=router_score_for_comp, token_trimap=token_trimap)
                if isinstance(blk_out, tuple):
                    x, propagation_loss = blk_out
                    propagation_losses.append(propagation_loss)
                else:
                    x = blk_out
            else:
                """gumbel_softmax"""
                # hard_keep_decision = F.gumbel_softmax(pred_score, hard = True)[:, :, 0:1] # torch.Size([1, N, 1])
                
                """argmax"""
                hard_keep_decision = torch.zeros_like(pred_score[..., :1])
                hard_keep_decision[pred_score[..., 0] > pred_score[..., 1]] = 1.

                if hard_keep_decision.sum().item() > self.max_number_token:
                    print("=================================================================")
                    print(f"Decrease the number of tokens in Global attention: {self.max_number_token}")
                    print("=================================================================")
                    _, sort_index = torch.sort((pred_score[..., 0] - pred_score[..., 1]), descending=True)
                    sort_index = sort_index[:, :self.max_number_token]
                    hard_keep_decision = torch.zeros_like(pred_score[..., :1])
                    hard_keep_decision[:, sort_index.squeeze(0), :] = 1.

                # threshold = torch.quantile(pred_score[..., :1], 0.85)
                # hard_keep_decision = (pred_score[..., :1] >= threshold).float()
                
                # out_pred_prob.append(pred_score[..., 0].reshape(B, x.shape[1], x.shape[2]))

                out_pred_prob.append(pred_score.reshape(B, x.shape[1], x.shape[2], 2))
                out_hard_keep_decision.append(hard_keep_decision.reshape(B, x.shape[1], x.shape[2], 1))
                comp_policy, router_score_for_comp = self._build_compensation_policy(pred_score, hard_keep_decision)
                x = blk(x, policy=hard_keep_decision, comp_policy=comp_policy, router_score=router_score_for_comp, token_trimap=token_trimap)

        outputs = {self._out_features[0]: x.permute(0, 3, 1, 2)}

        if self.training:
            if len(propagation_losses) > 0:
                propagation_loss = torch.stack(propagation_losses).mean()
            else:
                propagation_loss = outputs['last_feat'].sum() * 0.0
            return outputs['last_feat'], out_pred_prob, propagation_loss
        else:
            return outputs['last_feat'], out_pred_prob, out_hard_keep_decision


if __name__ == '__main__':
    model = ViT(
        in_chans=4,
        img_size=512,
        patch_size=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        drop_path_rate=0,
        window_size=0,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer = partial(nn.LayerNorm, eps=1e-6),
        window_block_indexes=[
            # 2, 5, 8 11 for global attention
            # 0,
            # 1,
            # 3,
            # 4,
            # 6,
            # 7,
            # 9,
            # 10,
        ],
        residual_block_indexes=[2, 5, 8, 11],
        use_rel_pos=True,
        out_feature="last_feat"
    )
    print(model)

    out, prob = model(torch.ones(2, 4, 512, 512)) # sum([p.sum() / p.numel() for p in prob]) / len(prob)
    print(out.shape)