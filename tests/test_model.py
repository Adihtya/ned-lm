"""Comprehensive checks for the complete NED decoder (page 10).

Acceptance criteria verified here:

- Exactly 10,101,760 trainable parameters.
- Input shape (1, 256), output logits shape (1, 256, 4096).
- Independent weights for all six blocks.
- Independent input and output embedding weights.
- Correct whole-model causal behavior (no future-token leakage).
- Finite gradients during backward propagation.
- Single-token inference.
- Rejection of invalid context lengths.
- CPU and MPS compatibility.
"""

import math

import pytest
import torch

from ned.config import NEDConfig, TINY_CONFIG
from ned.model import Block, NED


EXPECTED_PARAMETERS = 10_101_760


def count_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_exact_parameter_count():
    """The full model must have exactly 10,101,760 trainable parameters."""
    model = NED(NEDConfig())
    assert count_trainable(model) == EXPECTED_PARAMETERS


def test_parameter_breakdown():
    """Show and verify the parameter breakdown by component matches the guide."""
    model = NED(NEDConfig())
    config = NEDConfig()
    width = config.width
    vocab = config.vocab_size
    ctx = config.context_length

    token_emb = count_trainable(model.token_embedding)
    pos_emb = count_trainable(model.position_embedding)
    blocks = sum(count_trainable(b) for b in model.blocks)
    final_ln = count_trainable(model.ln_f)
    output = count_trainable(model.lm_head)

    # Component-level checks against the guide's expected breakdown.
    assert token_emb == vocab * width == 1_310_720
    assert pos_emb == ctx * width == 81_920
    assert blocks == 7_397_760
    assert final_ln == 2 * width == 640
    assert output == width * vocab == 1_310_720
    assert token_emb + pos_emb + blocks + final_ln + output == EXPECTED_PARAMETERS


def test_output_shape_full_context():
    """Input (1, 256) -> logits (1, 256, 4096)."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(0)
    idx = torch.randint(0, NEDConfig().vocab_size, (1, 256))
    with torch.no_grad():
        logits, loss = model(idx)
    assert logits.shape == (1, 256, NEDConfig().vocab_size)
    assert loss is None


def test_output_shape_batch_two():
    """Input (2, 256) -> logits (2, 256, 4096)."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(1)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 256))
    with torch.no_grad():
        logits, _ = model(idx)
    assert logits.shape == (2, 256, NEDConfig().vocab_size)


def test_six_independent_blocks():
    """Each block has its own parameter tensors; no two blocks share weights."""
    model = NED(NEDConfig())
    assert len(model.blocks) == NEDConfig().num_blocks == 6
    block_params = [dict(b.named_parameters()) for b in model.blocks]
    for i in range(len(block_params)):
        for j in range(i + 1, len(block_params)):
            for name_i, p_i in block_params[i].items():
                p_j = block_params[j][name_i]
                # Independent weights means distinct parameter tensors (no sharing
                # between blocks). LayerNorm weights initialize to all ones, so
                # equal values are expected; what matters is they are separate objects.
                assert p_i is not p_j, f"blocks {i} and {j} share {name_i}"


def test_independent_input_and_output_embeddings():
    """Token embedding and output projection are independent weight tensors."""
    model = NED(NEDConfig())
    assert model.token_embedding.weight is not model.lm_head.weight
    assert not torch.equal(model.token_embedding.weight, model.lm_head.weight)


def test_optional_cross_entropy_loss():
    """Loss is None without targets and a scalar tensor with targets."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(2)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    targets = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    with torch.no_grad():
        _, loss_none = model(idx)
        logits, loss = model(idx, targets=targets)
    assert loss_none is None
    assert loss is not None
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    # Cross-entropy over a 4096-way softmax should be finite and positive.
    assert loss.item() > 0


def test_whole_model_no_future_token_leakage():
    """Changing future token IDs cannot change earlier-position logits."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(3)
    idx = torch.randint(0, NEDConfig().vocab_size, (1, 12))
    cut = 5
    with torch.no_grad():
        logits_orig, _ = model(idx)
    idx_future = idx.clone()
    idx_future[:, cut:] = torch.randint(
        0, NEDConfig().vocab_size, (1, 12 - cut)
    )
    with torch.no_grad():
        logits_new, _ = model(idx_future)
    torch.testing.assert_close(logits_orig[:, :cut], logits_new[:, :cut])


def test_finite_gradients_during_backward():
    """All parameters receive finite gradients after a backward pass."""
    model = NED(NEDConfig()).train()
    torch.manual_seed(4)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    targets = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    logits, loss = model(idx, targets=targets)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has non-finite gradients"


def test_single_token_inference():
    """A context length of 1 runs and keeps the logits shape."""
    model = NED(NEDConfig()).eval()
    idx = torch.randint(0, NEDConfig().vocab_size, (1, 1))
    with torch.no_grad():
        logits, _ = model(idx)
    assert logits.shape == (1, 1, NEDConfig().vocab_size)


def test_rejects_invalid_context_length():
    """Sequences longer than context_length are rejected."""
    config = NEDConfig()  # context_length = 256
    model = NED(config).eval()
    idx = torch.randint(0, config.vocab_size, (1, config.context_length + 1))
    with pytest.raises(ValueError, match="exceeds maximum"):
        model(idx)


def test_tiny_configuration_works():
    """TINY_CONFIG builds and runs with its own dimensions."""
    model = NED(TINY_CONFIG).eval()
    assert count_trainable(model) == TINY_CONFIG.parameter_count() == 30_080
    idx = torch.randint(0, TINY_CONFIG.vocab_size, (2, TINY_CONFIG.context_length))
    with torch.no_grad():
        logits, _ = model(idx)
    assert logits.shape == (2, TINY_CONFIG.context_length, TINY_CONFIG.vocab_size)


def test_runs_on_cpu_and_mps_when_available():
    """CPU always works; MPS is checked when available on this Mac."""
    model = NED(NEDConfig()).eval()
    idx = torch.randint(0, NEDConfig().vocab_size, (1, 8))
    with torch.no_grad():
        logits_cpu, _ = model(idx)
    assert logits_cpu.shape == (1, 8, NEDConfig().vocab_size)
    assert logits_cpu.device.type == "cpu"

    if torch.backends.mps.is_available():
        mps_model = NED(NEDConfig()).to("mps").eval()
        with torch.no_grad():
            logits_mps, _ = mps_model(idx.to("mps"))
        assert logits_mps.shape == (1, 8, NEDConfig().vocab_size)
        assert logits_mps.device.type == "mps"


def test_block_forward_shapes():
    """A standalone Block preserves (B, T, width)."""
    block = Block(NEDConfig()).eval()
    x = torch.randn(2, 10, NEDConfig().width)
    with torch.no_grad():
        out = block(x)
    assert out.shape == (2, 10, NEDConfig().width)


def test_logits_are_finite():
    """Logits contain no NaN or Inf in evaluation mode."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(5)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 32))
    with torch.no_grad():
        logits, _ = model(idx)
    assert torch.isfinite(logits).all()


def test_eval_is_deterministic():
    """Repeated forward passes in eval mode give identical logits."""
    model = NED(NEDConfig()).eval()
    torch.manual_seed(6)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    with torch.no_grad():
        logits1, _ = model(idx)
        logits2, _ = model(idx)
    torch.testing.assert_close(logits1, logits2)


def test_training_mode_runs_dropout():
    """Training mode runs without error and produces finite outputs."""
    model = NED(NEDConfig()).train()
    torch.manual_seed(7)
    idx = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    targets = torch.randint(0, NEDConfig().vocab_size, (2, 16))
    logits, loss = model(idx, targets=targets)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
