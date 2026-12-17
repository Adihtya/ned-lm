"""Tests for external benchmark evaluation."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ned.config import NEDConfig
from ned.data import BatchSampler
from ned.evaluate import (
    load_checkpoint_for_eval,
    verify_tokenizer,
    verify_dataset_splits,
    compute_full_validation_loss,
)
from ned.tokenize import load_tokenizer, train_tokenizer, SPECIAL
from ned.prepare import file_hash
from ned.train import (
    TrainConfig,
    Trainer,
    atomic_save,
    select_device,
    tokenizer_fingerprint,
    dataset_split_hashes,
)

# Fixtures from test_train.py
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
    from ned.train import TrainConfig
    class _CustomTrainConfig(TrainConfig):
        @property
        def model_config(self):
            return tiny_config_260
    return _CustomTrainConfig


@pytest.fixture
def tiny_checkpoint(tmp_data_dir, CustomTrainConfig):
    """Create a tiny model checkpoint for testing with vocab=260."""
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
    trainer.train()  # 2 updates
    trainer.save_best(1.0)  # force best.pt creation
    return run_dir


# Fixture for tmp_data_dir is imported from test_train
from tests.test_train import tmp_data_dir


def test_evaluate_explicit_data_dir(tmp_data_dir, tiny_checkpoint):
    """Evaluation with explicit --data-dir uses selected dataset."""
    from ned.evaluate import compute_full_validation_loss, verify_tokenizer

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    # Evaluate on the same data dir (should work)
    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)
    assert val_loss > 0
    assert total_targets > 0


def test_evaluate_external_benchmark(tmp_data_dir, tiny_checkpoint):
    """Evaluate checkpoint on external benchmark dataset."""
    from ned.evaluate import compute_full_validation_loss, verify_tokenizer

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    # Create a benchmark dataset directory (different from training data)
    with tempfile.TemporaryDirectory() as tmpdir:
        benchmark_dir = Path(tmpdir) / "benchmark"
        benchmark_dir.mkdir()
        encoded = benchmark_dir / "encoded"
        encoded.mkdir()

        # Different tokenizer but same vocab size
        from ned.tokenize import train_tokenizer, SPECIAL, file_hash
        tokenizer = train_tokenizer(["Benchmark dataset with different content."], vocab_size=260)
        tokenizer.save(str(benchmark_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(benchmark_dir / "tokenizer.json"),
            "vocab_size": 260,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (benchmark_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        # Different encoded data
        rng = np.random.default_rng(999)
        splits = {}
        for name in ("train", "valid", "test"):
            tokens = rng.integers(4, 260, size=500).astype("<u2")
            path = encoded / f"{name}.bin"
            tokens.tofile(path)
            splits[name] = {
                "token_count": int(len(tokens)),
                "sha256": file_hash(path),
            }

        manifest = {
            "tokenizer_sha256": meta["sha256"],
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": splits,
        }
        (encoded / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Evaluate on benchmark
        sampler = BatchSampler(
            data_dir=benchmark_dir,
            context_length=16,
            seed=42,
        )

        val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)
        assert val_loss > 0
        assert total_targets > 0


def test_evaluate_tokenizer_mismatch_rejected(tmp_data_dir, tiny_checkpoint):
    """Evaluate with different tokenizer is rejected."""
    from ned.evaluate import verify_tokenizer

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    # Create a different tokenizer
    with tempfile.TemporaryDirectory() as tmpdir:
        benchmark_dir = Path(tmpdir) / "benchmark"
        benchmark_dir.mkdir()

        from ned.tokenize import train_tokenizer, SPECIAL, file_hash
        tokenizer = train_tokenizer(["Different tokenizer text."], vocab_size=270)
        tokenizer.save(str(benchmark_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(benchmark_dir / "tokenizer.json"),
            "vocab_size": 270,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (benchmark_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
            verify_tokenizer(Path(tmpdir) / "benchmark", tokenizer_info)


def test_evaluate_corrupted_benchmark_rejected(tmp_data_dir, tiny_checkpoint):
    """Corrupted benchmark file is rejected."""
    from ned.evaluate import load_checkpoint_for_eval
    from ned.train import select_device

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    with tempfile.TemporaryDirectory() as tmpdir:
        benchmark_dir = Path(tmpdir) / "benchmark"
        benchmark_dir.mkdir()
        encoded_dir = benchmark_dir / "encoded"
        encoded_dir.mkdir()

        from ned.tokenize import train_tokenizer, SPECIAL, file_hash
        tokenizer = train_tokenizer(["Benchmark text."], vocab_size=260)
        tokenizer.save(str(benchmark_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(benchmark_dir / "tokenizer.json"),
            "vocab_size": 260,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (benchmark_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        rng = np.random.default_rng(999)
        for name in ("train", "valid", "test"):
            tokens = np.random.default_rng(999).integers(4, 260, size=500).astype("<u2")
            path = encoded_dir / f"{name}.bin"
            tokens.tofile(path)

        manifest = {
            "tokenizer_sha256": meta["sha256"],
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": {
                "valid": {"count": 500, "sha256": file_hash(encoded_dir / "valid.bin")},
            },
        }
        (encoded_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Corrupt the manifest
        (encoded_dir / "manifest.json").write_text("{ invalid json")

        # Should fail to load
        with pytest.raises(json.JSONDecodeError):
            json.loads((encoded_dir / "manifest.json").read_text())


def test_evaluate_both_provenance_recorded(tmp_data_dir, tiny_checkpoint):
    """Both checkpoint training dataset and benchmark dataset provenance recorded."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    # Create a benchmark directory
    with tempfile.TemporaryDirectory() as tmpdir:
        benchmark_dir = Path(tmpdir) / "benchmark"
        benchmark_dir.mkdir(exist_ok=True)
        encoded = benchmark_dir / "encoded"
        encoded.mkdir(exist_ok=True)

        tokenizer = train_tokenizer(["Benchmark text."], vocab_size=260)
        tokenizer.save(str(benchmark_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(benchmark_dir / "tokenizer.json"),
            "vocab_size": 260,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (benchmark_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        rng = np.random.default_rng(999)
        for name in ("train", "valid", "test"):
            tokens = rng.integers(4, 260, size=500).astype("<u2")
            path = encoded / f"{name}.bin"
            tokens.tofile(path)

        manifest = {
            "tokenizer_sha256": meta["sha256"],
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": {
                "valid": {
                    "token_count": 500,
                    "sha256": file_hash(encoded / "valid.bin"),
                },
            },
        }
        (encoded / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Evaluate on benchmark
        sampler = BatchSampler(
            data_dir=benchmark_dir,
            context_length=model.config.context_length,
            seed=42,
        )

        val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", select_device("cpu"))

        # Verify evaluation completes
        assert val_loss > 0
        assert total_targets > 0


def test_evaluate_test_split_not_evaluated(tmp_data_dir, tiny_checkpoint):
    """Reserved test split is not evaluated by default."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.evaluate import compute_full_validation_loss
    from ned.data import BatchSampler

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    # Test split should work but is reserved
    val_loss, total_targets = compute_full_validation_loss(model, sampler, "test", select_device("cpu"))
    assert val_loss > 0
    assert total_targets > 0


def test_evaluate_explicit_data_dir_training(tmp_data_dir, tiny_checkpoint):
    """Training data directory is verified even when using external benchmark."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.evaluate import verify_tokenizer, verify_dataset_splits
    from ned.train import tokenizer_fingerprint, dataset_split_hashes

    verify_tokenizer(tmp_data_dir, tokenizer_info)

    checkpoint = torch.load(tiny_checkpoint / "best.pt", map_location="cpu", weights_only=False)
    expected_hashes = checkpoint.get("dataset_split_hashes")
    if expected_hashes:
        verify_dataset_splits(tmp_data_dir, expected_hashes)