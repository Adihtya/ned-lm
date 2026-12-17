"""Tests for explicit dataset selection (--data-dir) in training."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from ned.config import NEDConfig
from ned.data import BatchSampler
from ned.train import TrainConfig, Trainer
from ned.tokenize import train_tokenizer, SPECIAL, file_hash
from ned.prepare import SPLITS


# Fixtures for tiny config and custom train config
@pytest.fixture
def tiny_config_260():
    """Custom NEDConfig matching the test fixture tokenizer (vocab=260)."""
    from ned.config import NEDConfig
    return NEDConfig(
        vocab_size=260,
        context_length=16,
        width=32,
        num_heads=4,
        ffn_width=128,
        num_blocks=2,
        dropout=0.1,
    )


@pytest.fixture
def CustomTrainConfig(tiny_config_260):
    """TrainConfig subclass that uses the custom tiny config with vocab=260."""
    class _CustomTrainConfig(TrainConfig):
        @property
        def model_config(self):
            return tiny_config_260
    return _CustomTrainConfig


# Import tmp_data_dir from test_train
from tests.test_train import tmp_data_dir


def make_expanded_data_dir(tmpdir, vocab_size=260, seed=999):
    """Create an expanded data directory with different data."""
    expanded_dir = Path(tmpdir) / "expanded100k"
    expanded_dir.mkdir()
    encoded = expanded_dir / "encoded"
    encoded.mkdir()

    from ned.tokenize import train_tokenizer
    tokenizer = train_tokenizer(["Completely different dataset for testing."], vocab_size=vocab_size)
    tokenizer.save(str(expanded_dir / "tokenizer.json"))
    meta = {
        "sha256": file_hash(expanded_dir / "tokenizer.json"),
        "vocab_size": vocab_size,
        "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
        "splits_dir": "encoded",
        "train_sha256": "",
    }
    (expanded_dir / "tokenizer.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    rng = np.random.default_rng(seed)
    splits = {}
    for name in ("train", "valid", "test"):
        tokens = rng.integers(4, vocab_size, size=500).astype("<u2")
        path = encoded / f"{name}.bin"
        tokens.tofile(path)
        splits[name] = {
            "token_count": int(len(tokens)),
            "sha256": file_hash(path),
        }

    manifest = {
        "tokenizer_sha256": meta["sha256"],
        "vocab_size": vocab_size,
        "dtype": "<u2",
        "splits": splits,
    }
    (encoded / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return expanded_dir, meta, splits


def test_train_explicit_datadir(tmp_data_dir, CustomTrainConfig):
    """Training with --data-dir uses selected dataset."""
    with tempfile.TemporaryDirectory() as tmpdir:
        expanded_dir, meta, splits = make_expanded_data_dir(tmpdir)

        # Train with --data-dir expanded100k
        config = CustomTrainConfig(
            model_variant="tiny",
            data_dir=str(expanded_dir),
            max_updates=1,
            seed=42,
            device="cpu",
            val_every=1000,
        )
        run_dir = Path(tempfile.mkdtemp())
        trainer = Trainer(config, run_dir)
        trainer.train()

        # Verify the checkpoint has expanded data hashes
        checkpoint = torch.load(trainer.last_path, map_location="cpu", weights_only=False)
        dataset_hashes = checkpoint.get("dataset_split_hashes")
        assert dataset_hashes is not None
        # Should match the expanded data, not the original tmp_data_dir
        assert dataset_hashes["train"] == splits["train"]["sha256"]
        assert dataset_hashes["valid"] == splits["valid"]["sha256"]
        assert dataset_hashes["test"] == splits["test"]["sha256"]


def test_resume_wrong_datadir_rejected(tmp_data_dir, CustomTrainConfig):
    """Resume with different data_dir rejected."""
    import json

    config = CustomTrainConfig(
        model_variant="tiny",
        data_dir=str(tmp_data_dir),
        max_updates=2,
        seed=42,
        device="cpu",
        val_every=1000,
    )
    run_dir = Path(tempfile.mkdtemp())
    trainer = Trainer(config, run_dir)
    trainer.train()
    trainer.save_last()

    # Create a different data directory
    with tempfile.TemporaryDirectory() as tmpdir:
        expanded_dir, meta, splits = make_expanded_data_dir(tmpdir, seed=777)

        # Resume with --data-dir expanded100k should fail
        config2 = CustomTrainConfig(
            model_variant="tiny",
            data_dir=str(expanded_dir),
            max_updates=4,
            seed=42,
            device="cpu",
            val_every=1000,
            resume=True,
        )
        with pytest.raises(ValueError, match="Dataset split hash mismatch|checkpoint.*mismatch"):
            Trainer(config2, run_dir, resume=True)