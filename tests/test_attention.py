"""Independent reference checks for CausalSelfAttention (page 9).

The reference calculation uses an explicit triangular causal mask and plain
softmax, so it does not rely on torch.nn.functional.scaled_dot_product_attention.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from ned.config import NEDConfig, TINY_CONFIG
from ned.model import CausalSelfAttention


# Tiny standalone configuration used by most attention tests.
SMALL_CONFIG = NEDConfig(
    vocab_size=64,
    context_length=16,
    width=32,
    num_heads=4,
    ffn_width=128,
    num_blocks=2,
    dropout=0.1,
)


def split_heads(tensor: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """(B, T, width) -> (B, num_heads, T, head_dim)."""
    batch_size, seq_len, _ = tensor.shape
    return (
        tensor.view(batch_size, seq_len, num_heads, head_dim)
        .transpose(1, 2)
        .contiguous()
    )


def merge_heads(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """(B, num_heads, T, head_dim) -> (B, T, width)."""
    batch_size, _, seq_len, _ = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, width)


def reference_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Independent reference: explicit triangular causal mask, no SDPA.

    Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(head_dim) + mask) @ V
    where the mask keeps only positions j <= i (causal).
    """
    batch_size, heads, seq_len, head_dim = q.shape
    scale = math.sqrt(head_dim)
    scores = q @ k.transpose(-2, -1) / scale
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~causal, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


def test_input_output_shapes_full_model():
    """Full model: (2, 256, 320) in, (2, 256, 320) out."""
    config = NEDConfig()  # width 320, 5 heads, head_dim 64
    model = CausalSelfAttention(config).eval()
    x = torch.randn(2, 256, config.width)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 256, config.width)
    assert out.dtype == torch.float32


def test_optimized_agrees_with_independent_reference():
    """SDPA output matches the explicit triangular-mask reference within float32 tolerance."""
    model = CausalSelfAttention(SMALL_CONFIG).eval()
    torch.manual_seed(0)
    x = torch.randn(2, 10, SMALL_CONFIG.width)
    with torch.no_grad():
        actual = model(x)
    # Reproduce the same computation using the independent reference instead of SDPA.
    with torch.no_grad():
        qkv = model.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = split_heads(q, SMALL_CONFIG.num_heads, SMALL_CONFIG.head_dim)
        k = split_heads(k, SMALL_CONFIG.num_heads, SMALL_CONFIG.head_dim)
        v = split_heads(v, SMALL_CONFIG.num_heads, SMALL_CONFIG.head_dim)
        merged = reference_causal_attention(q, k, v)
        merged = merge_heads(merged, SMALL_CONFIG.width)
        expected = model.c_proj(merged)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_no_future_token_leakage():
    """Changing future token representations cannot change earlier outputs."""
    model = CausalSelfAttention(SMALL_CONFIG).eval()
    torch.manual_seed(1)
    x = torch.randn(2, 12, SMALL_CONFIG.width)
    cut = 5
    with torch.no_grad():
        out_original = model(x)
    x_future_changed = x.clone()
    x_future_changed[:, cut:, :] = torch.randn_like(x_future_changed[:, cut:, :])
    with torch.no_grad():
        out_changed = model(x_future_changed)
    torch.testing.assert_close(out_original[:, :cut], out_changed[:, :cut])


def test_dropout_disabled_during_evaluation():
    """Evaluation is deterministic: attention dropout is zero in eval mode."""
    config = NEDConfig(
        vocab_size=64,
        context_length=16,
        width=32,
        num_heads=4,
        ffn_width=128,
        num_blocks=2,
        dropout=0.5,
    )
    model = CausalSelfAttention(config)
    torch.manual_seed(2)
    x = torch.randn(2, 8, config.width)
    model.eval()
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    torch.testing.assert_close(out1, out2)


def test_gradients_are_finite_during_backward():
    """All parameters receive finite gradients after a backward pass."""
    model = CausalSelfAttention(SMALL_CONFIG).train()
    x = torch.randn(2, 8, SMALL_CONFIG.width)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has non-finite gradients"


def test_single_token_input_works():
    """A context length of 1 runs without error and keeps the shape."""
    model = CausalSelfAttention(SMALL_CONFIG).eval()
    x = torch.randn(2, 1, SMALL_CONFIG.width)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, SMALL_CONFIG.width)


def test_tiny_configuration_works():
    """TINY_CONFIG (width 32, 4 heads, head_dim 8) runs correctly."""
    model = CausalSelfAttention(TINY_CONFIG).eval()
    assert TINY_CONFIG.head_dim == 8
    x = torch.randn(2, 16, TINY_CONFIG.width)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 16, TINY_CONFIG.width)


def test_runs_on_cpu_and_mps_when_available():
    """CPU is always verified; MPS is checked when available on this Mac."""
    model = CausalSelfAttention(SMALL_CONFIG).eval()
    x = torch.randn(2, 8, SMALL_CONFIG.width)
    with torch.no_grad():
        out_cpu = model(x)
    assert out_cpu.shape == (2, 8, SMALL_CONFIG.width)
    assert out_cpu.device.type == "cpu"

    if torch.backends.mps.is_available():
        mps_model = CausalSelfAttention(SMALL_CONFIG).to("mps").eval()
        with torch.no_grad():
            out_mps = mps_model(x.to("mps"))
        assert out_mps.shape == (2, 8, SMALL_CONFIG.width)
        assert out_mps.device.type == "mps"
