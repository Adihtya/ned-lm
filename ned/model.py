"""Causal multi-head self-attention for the NED decoder (page 9).

Causal self-attention lets every token look at itself and every earlier token
in the sequence, but never at a future token. A triangular causal mask blocks
future positions before the softmax, so information only flows backward in
time. That is what makes a decoder-only language model predict the next token
from the past alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ned.config import NEDConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (future-blind) mask.

    Shapes for the full model (batch 2, context 256, width 320, 5 heads,
    head dimension 64):

        input        : (B, T, 320)   = (2, 256, 320)
        QKV projection: (B, T, 960)  = (2, 256, 3 * 320)
        q, k, v      : (B, T, 320)   each, then (B, 5, 256, 64) per head
        scores       : (B, 5, 256, 256) conceptually, causal mask applied
        merged       : (B, T, 320)   = (2, 256, 320)
        output       : (B, T, 320)   = (2, 256, 320)
    """

    def __init__(self, config: NEDConfig) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.width = config.width

        # One biased linear layer produces Q, K and V together: width -> 3 * width.
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=True)
        # Biased output projection back to the model width.
        self.c_proj = nn.Linear(config.width, config.width, bias=True)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, width = x.shape

        # (B, T, 3*width) -> three (B, T, width) tensors for Q, K and V.
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # (B, T, width) -> (B, T, num_heads, head_dim) -> (B, num_heads, T, head_dim).
        # contiguous() guarantees a stable memory layout after the transpose.
        q = (
            q.view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            k.view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            v.view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        # Causal scaled dot-product attention: each position attends only to
        # itself and earlier positions. Dropout is zero during evaluation.
        attn_dropout = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=attn_dropout
        )

        # Merge heads back: (B, num_heads, T, head_dim) -> (B, T, width).
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, width)
        return self.c_proj(y)
