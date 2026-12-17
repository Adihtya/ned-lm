"""Sample next-token batches from the memory-mapped streams written by ned.tokenize."""

import json
from pathlib import Path

import numpy as np
import torch

from ned.config import NEDConfig
from ned.prepare import SPLITS, file_hash
from ned.tokenize import load_tokenizer


Batch = tuple[torch.Tensor, torch.Tensor]
TOKEN_DTYPE = np.dtype("<u2")


class BatchSampler:
    """Open each split on first use. Only random training advances the generator."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        context_length: int = NEDConfig().context_length,
        seed: int = 42,
    ):
        if type(context_length) is not int or context_length < 1:
            raise ValueError("context_length must be a positive integer")
        self.context_length = context_length
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.directory = Path(data_dir) / "encoded"
        self._streams: dict[str, np.memmap] = {}

        _, tokenizer = load_tokenizer(Path(data_dir))
        manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["tokenizer_sha256"] != tokenizer["sha256"]:
            raise ValueError("Encoded tokenizer hash mismatch. Run ned.tokenize encode again.")
        if manifest["vocab_size"] != tokenizer["vocab_size"]:
            raise ValueError("Encoded vocabulary size mismatch")
        if manifest["dtype"] != TOKEN_DTYPE.str:
            raise ValueError("Expected little-endian uint16 token files")
        self.vocab_size = manifest["vocab_size"]
        self.splits = manifest["splits"]

    def _stream(self, split: str) -> np.memmap:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if split in self._streams:
            return self._streams[split]

        path = self.directory / f"{split}.bin"
        info = self.splits[split]
        count = info["token_count"]
        if path.stat().st_size != count * TOKEN_DTYPE.itemsize:
            raise ValueError(f"{split} file length does not match its token count")
        if count <= self.context_length:
            raise ValueError(f"{split} needs at least {self.context_length + 1} tokens, got {count}")
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"{split} file hash mismatch")
        tokens = np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
        if int(tokens.max()) >= self.vocab_size:
            raise ValueError(f"{split} contains a token ID outside the vocabulary")
        self._streams[split] = tokens
        return tokens

    def batch_at(self, split: str, starts: list[int] | np.ndarray) -> Batch:
        """Read one window per start, measured in tokens within the given split."""
        tokens = self._stream(split)
        starts = np.asarray(starts)
        if starts.ndim != 1 or not starts.size or starts.dtype.kind not in "iu":
            raise ValueError("starts must be a nonempty sequence of integers")
        length = self.context_length
        if starts.min() < 0 or starts.max() >= len(tokens) - length:
            raise ValueError(f"Start outside 0..{len(tokens) - length - 1} for {split}")

        # This view shares the file's storage. Indexing copies only the selected rows.
        windows = np.lib.stride_tricks.sliding_window_view(tokens, length + 1)[starts]
        x = torch.from_numpy(windows[:, :-1].astype(np.int64))
        y = torch.from_numpy(windows[:, 1:].astype(np.int64))
        return x, y

    def _sample(self, split: str, batch_size: int, rng: np.random.Generator) -> Batch:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        # integers excludes its upper bound, so the final legal start is N - T - 1.
        stop = len(self._stream(split)) - self.context_length
        return self.batch_at(split, rng.integers(stop, size=batch_size))

    def train_batch(self, batch_size: int, *, fixed: bool = False) -> Batch:
        """Use fixed=True to replay the first seeded batch without advancing training."""
        rng = np.random.default_rng(self.seed) if fixed else self.rng
        return self._sample("train", batch_size, rng)

    def validation_batch(self, batch_size: int, *, index: int = 0) -> Batch:
        """Each index selects a repeatable validation batch independent of training."""
        if type(index) is not int or index < 0:
            raise ValueError("index must be a nonnegative integer")
        rng = np.random.default_rng([self.seed, 1, index])
        return self._sample("valid", batch_size, rng)


def main() -> None:
    """Run the page 8 checks on the local encoded training and validation files."""
    sampler = BatchSampler()
    before = sampler.validation_batch(2)
    fixed = sampler.train_batch(2, fixed=True)
    x, y = sampler.train_batch(2)
    for tensor in (x, y):
        if tensor.shape != (2, 256) or tensor.dtype != torch.long or not tensor.is_contiguous():
            raise ValueError("Expected contiguous (2, 256) torch.long tensors")
    torch.testing.assert_close(x[:, 1:], y[:, :-1])
    torch.testing.assert_close(sampler.validation_batch(2), before)
    torch.testing.assert_close(sampler.train_batch(2, fixed=True), fixed)
    print("Input", tuple(x.shape), x.dtype, x[0, :5].tolist())
    print("Target", tuple(y.shape), y.dtype, y[0, :5].tolist())
    print("Shift, validation and fixed batch checks passed")


if __name__ == "__main__":
    main()
