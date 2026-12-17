"""Causal multi-head self-attention and the full NED decoder (pages 9-10).

Causal self-attention lets every token look at itself and every earlier token
in the sequence, but never at a future token. A triangular causal mask blocks
future positions before the softmax, so information only flows backward in
time. That is what makes a decoder-only language model predict the next token
from the past alone.

The full decoder stacks independent Transformer blocks around learned token
and position embeddings, ending in a LayerNorm and an independent output
projection to vocabulary logits.
"""

import math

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


class Block(nn.Module):
    """One pre-LayerNorm Transformer decoder block.

    Pre-LayerNorm means the normalization is applied *before* the attention
    and feed-forward sub-layers, and each sub-layer's result is added back to
    the input through a residual connection:

        x = x + Dropout(Attention(LayerNorm(x)))
        x = x + Dropout(FeedForward(LayerNorm(x)))

    This stabilizes training in deep decoders because the residual stream
    carries gradients directly to earlier layers.
    """

    def __init__(self, config: NEDConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.width)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.width)
        self.ffn = nn.Sequential(
            nn.Linear(config.width, config.ffn_width, bias=True),
            nn.GELU(),
            nn.Linear(config.ffn_width, config.width, bias=True),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual branch 1: causal self-attention.
        x = x + self.dropout(self.attn(self.ln1(x)))
        # Residual branch 2: position-wise feed-forward network.
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class NED(nn.Module):
    """The complete NED decoder-only language model.

    Data flow for an input of token IDs with shape (B, T):

        1. Token embedding lookup      -> (B, T, width)
        2. Learned absolute position   -> (B, T, width)
        3. Add + dropout               -> (B, T, width)
        4. Six independent Block's     -> (B, T, width)
        5. Final LayerNorm             -> (B, T, width)
        6. Output projection (no bias) -> (B, T, vocab_size) logits

    When ``targets`` are provided, an optional cross-entropy loss over the
    next-token targets is also returned.
    """

    def __init__(self, config: NEDConfig) -> None:
        super().__init__()
        self.config = config
        # Independent input and output embedding weights (tie_embeddings = False).
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        # Learned absolute position embeddings, one per context position.
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.dropout = nn.Dropout(config.dropout)
        # Six independent decoder blocks (ModuleList registers each one's parameters).
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.num_blocks)])
        self.ln_f = nn.LayerNorm(config.width)
        # Independent output projection without bias.
        self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Shrink residual-branch output projections so each block starts near the
        # identity, which stabilizes training of the stacked residual stream.
        self._scale_residuals()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def _scale_residuals(self) -> None:
        scale = 0.02 / math.sqrt(2 * self.config.num_blocks)
        for block in self.blocks:
            # Attention output projection and the FFN's second linear are the
            # residual-branch outputs; scale them down.
            torch.nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=scale)
            torch.nn.init.normal_(block.ffn[2].weight, mean=0.0, std=scale)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = idx.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Context length {seq_len} exceeds maximum {self.config.context_length}"
            )

        # Token embeddings: (B, T, width).
        tok_emb = self.token_embedding(idx)
        # Position embeddings: (1, T, width), broadcast over the batch.
        positions = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)
        x = self.dropout(tok_emb + pos_emb)

        # Six independent decoder blocks.
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        # Independent output projection to vocabulary logits: (B, T, vocab_size).
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss
