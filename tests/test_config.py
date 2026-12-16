from dataclasses import FrozenInstanceError, replace

import pytest

from ned.config import NEDConfig, TINY_CONFIG


def test_full_parameter_count():
    config = NEDConfig()
    assert config.head_dim == 64
    assert config.parameter_count() == 10_101_760


def test_architecture_is_fixed():
    config = NEDConfig()
    assert config.positions == "learned_absolute"
    assert config.activation == "gelu"
    assert config.pre_norm
    assert not config.tie_embeddings
    assert not config.output_bias
    assert config.dropout == 0.1
    with pytest.raises(FrozenInstanceError):
        config.width = 640


def test_tiny_parameter_count():
    assert TINY_CONFIG.head_dim == 8
    assert TINY_CONFIG.parameter_count() == 30_080
    # Each additional FFN neuron adds 32 incoming weights, one bias and
    # 32 outgoing weights in each of the two blocks.
    wider = replace(TINY_CONFIG, ffn_width=129)
    assert wider.parameter_count() == 30_080 + 2 * 65


def test_uneven_heads():
    with pytest.raises(ValueError, match="width .* must be divisible by num_heads"):
        NEDConfig(width=321)


@pytest.mark.parametrize(
    "name", ["vocab_size", "context_length", "width", "num_heads", "ffn_width", "num_blocks"]
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_size(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
        NEDConfig(**{name: value})


@pytest.mark.parametrize("dropout", [-0.1, 1.0])
def test_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        NEDConfig(dropout=dropout)
