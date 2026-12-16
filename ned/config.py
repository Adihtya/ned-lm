"""Architecture and parameter budget for the NED decoder."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NEDConfig:
    vocab_size: int = 4096
    context_length: int = 256
    width: int = 320
    num_heads: int = 5
    ffn_width: int = 1280
    num_blocks: int = 6
    dropout: float = 0.1

    # These architectural choices are fixed for both the full and tiny decoder.
    positions: str = field(default="learned_absolute", init=False)
    activation: str = field(default="gelu", init=False)
    pre_norm: bool = field(default=True, init=False)
    tie_embeddings: bool = field(default=False, init=False)
    output_bias: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "width", "num_heads",
                     "ffn_width", "num_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.width % self.num_heads:
            raise ValueError(
                f"width ({self.width}) must be divisible by num_heads ({self.num_heads})"
            )
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.width // self.num_heads

    def parameter_count(self) -> int:
        """Count trainable scalars without constructing any PyTorch tensors."""
        width, inner = self.width, self.ffn_width
        # Q, K, V and output projections each have a matrix and a bias.
        attention = 4 * (width * width + width)
        feed_forward = (width * inner + inner) + (inner * width + width)
        layer_norm = 2 * width  # scale and bias
        block = attention + feed_forward + 2 * layer_norm
        embeddings = (self.vocab_size + self.context_length) * width
        output = width * self.vocab_size
        return embeddings + self.num_blocks * block + layer_norm + output


TINY_CONFIG = NEDConfig(
    vocab_size=64, context_length=16, width=32, num_heads=4, ffn_width=128, num_blocks=2
)
