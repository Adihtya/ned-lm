"""Tests for NED evaluation (page 15)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ned.config import NEDConfig
from ned.data import BatchSampler
from ned.model import NED
from ned.tokenize import SPECIAL, file_hash, train_tokenizer
from ned.train import TrainConfig, Trainer, atomic_save, select_device


# ---------------------------------------------------------------------------
# Synthetic data fixtures (reused from test_train.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_data_dir(tmp_path):
    """Create a minimal synthetic data directory for testing."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    encoded = data_dir / "encoded"
    encoded.mkdir()

    # ---- Tokenizer ----
    # Use vocab_size=260 (minimum for byte-level BPE + 4 special tokens)
    tokenizer = train_tokenizer(["Tiny story for testing."], vocab_size=260)
    tokenizer.save(str(data_dir / "tokenizer.json"))
    meta = {
        "sha256": file_hash(data_dir / "tokenizer.json"),
        "vocab_size": 260,
        "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
        "splits_dir": "encoded",
        "train_sha256": "",
    }
    (data_dir / "tokenizer.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    # ---- Encoded streams (vocab 260, enough tokens for context_length=16) ----
    rng = np.random.default_rng(7)
    splits = {}
    for name in ("train", "valid", "test"):
        # Token IDs must be in range [4, 259] to avoid special IDs 0-3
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

    return data_dir


@pytest.fixture
def tiny_checkpoint(tmp_data_dir):
    """Create a tiny model checkpoint for testing with vocab=260."""
    # Create a custom config matching the fixture's tokenizer (vocab=260)
    from ned.config import NEDConfig
    tiny_config_260 = NEDConfig(
        vocab_size=260,
        context_length=16,
        width=32,
        num_heads=4,
        ffn_width=128,
        num_blocks=2,
        dropout=0.1,
    )

    class CustomTrainConfig(TrainConfig):
        @property
        def model_config(self):
            return tiny_config_260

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


# ---------------------------------------------------------------------------
# Tests for evaluate.py
# ---------------------------------------------------------------------------


def test_token_weighted_loss(tmp_data_dir, tiny_checkpoint):
    """Validation loss equals token-weighted average across windows."""
    from ned.evaluate import (
        load_checkpoint_for_eval,
        verify_tokenizer,
        compute_full_validation_loss,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)

    # Manually compute expected token-weighted loss
    expected_loss = 0.0
    expected_targets = 0
    tokens = sampler._stream("valid")
    context_length = sampler.context_length
    total_tokens = len(tokens)

    start = 0
    while start + 1 < total_tokens:
        end = min(start + context_length, total_tokens - 1)
        window_len = end - start
        if window_len < 1:
            break

        input_ids = tokens[start:end]
        target_ids = tokens[start + 1:end + 1]

        x = torch.from_numpy(input_ids.astype("int64")).unsqueeze(0).to(device)
        y = torch.from_numpy(target_ids.astype("int64")).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(x, targets=y)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        window_targets = y.numel()
        expected_loss += loss.item() * window_targets
        expected_targets += window_targets
        start += window_len

    expected_mean = expected_loss / expected_targets

    assert val_loss == pytest.approx(expected_mean, rel=1e-6)
    assert total_targets == expected_targets
    assert total_targets > 0


def test_complete_validation_target_coverage(tmp_data_dir, tiny_checkpoint):
    """Every eligible next-token target is counted exactly once."""
    from ned.evaluate import (
        load_checkpoint_for_eval,
        verify_tokenizer,
        compute_full_validation_loss,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)

    # For a split with 500 tokens and context_length=16:
    # Non-overlapping windows: 500 // 16 = 31 full windows, plus a tail
    # Each window of length L has L targets (input has L tokens, target has L tokens)
    # Total targets should equal total_tokens - 1 (every position except the first)
    tokens = sampler._stream("valid")
    total_tokens = len(tokens)

    # Every token position from 1 to total_tokens-1 is a target exactly once
    expected_targets = total_tokens - 1
    assert total_targets == expected_targets, f"Expected {expected_targets} targets, got {total_targets}"


def test_final_short_evaluation_window(tmp_data_dir, tiny_checkpoint):
    """Final short tail (less than context_length) is included."""
    from ned.evaluate import (
        load_checkpoint_for_eval,
        verify_tokenizer,
        compute_full_validation_loss,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    # With 500 tokens and context 16: 500 % 16 = 4 tokens in final window
    # The loop should process this final short window
    val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)

    # Verify the loss is finite and reasonable
    assert val_loss > 0
    assert torch.isfinite(torch.tensor(val_loss))
    assert total_targets == 499  # 500 - 1


def test_checkpoint_compatibility_mismatch(tmp_data_dir):
    """Loading a checkpoint with different model config should fail."""
    from ned.evaluate import load_checkpoint_for_eval
    from ned.train import atomic_save
    from ned.train import Trainer, TrainConfig
    from ned.config import NEDConfig

    device = select_device("cpu")

    # Create a custom config matching the fixture's tokenizer (vocab=260)
    tiny_config_260 = NEDConfig(
        vocab_size=260,
        context_length=16,
        width=32,
        num_heads=4,
        ffn_width=128,
        num_blocks=2,
        dropout=0.1,
    )

    class CustomTrainConfig(TrainConfig):
        @property
        def model_config(self):
            return tiny_config_260

    config = CustomTrainConfig(
        model_variant="tiny",
        data_dir=str(tmp_data_dir),
        max_updates=1,
        seed=42,
        device="cpu",
        val_every=1000,
    )
    run_dir = Path(tempfile.mkdtemp())
    trainer = Trainer(config, run_dir)
    trainer.train()
    trainer.save_best(1.0)

    # Corrupt the checkpoint's model_config
    checkpoint_path = run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    checkpoint["model_config"]["num_blocks"] = 999

    # Overwrite best.pt with corrupted version
    atomic_save(checkpoint, checkpoint_path)

    # load_checkpoint_for_eval should fail when building model from corrupted config
    with pytest.raises((RuntimeError, ValueError, IndexError), match="mismatch|size|shape|out of range|Missing key"):
        load_checkpoint_for_eval(run_dir, device)


def test_tokenizer_fingerprint_mismatch(tmp_data_dir, tiny_checkpoint):
    """Loading with a different tokenizer should fail."""
    from ned.evaluate import verify_tokenizer

    # Create a different tokenizer
    from ned.tokenize import train_tokenizer, SPECIAL, file_hash
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir)
        encoded = data_dir / "encoded"
        encoded.mkdir()

        tokenizer = train_tokenizer(["Completely different text for tokenizer with more diversity and words to reach vocab size."], vocab_size=270)
        tokenizer.save(str(data_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(data_dir / "tokenizer.json"),
            "vocab_size": 270,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (data_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        # Try to verify against the checkpoint's fingerprint
        from ned.train import tokenizer_fingerprint
        checkpoint_fingerprint = tokenizer_fingerprint(tmp_data_dir)

        with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
            verify_tokenizer(data_dir, checkpoint_fingerprint)


def test_dataset_split_hash_mismatch(tmp_data_dir, tiny_checkpoint):
    """Loading with different dataset splits should fail."""
    from ned.evaluate import load_checkpoint_for_eval, verify_tokenizer, verify_dataset_splits
    from ned.train import tokenizer_fingerprint

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    # Create a different data directory with different splits
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir)
        encoded = data_dir / "encoded"
        encoded.mkdir()

        # Different tokenizer but same vocab size
        from ned.tokenize import train_tokenizer, SPECIAL, file_hash
        tokenizer = train_tokenizer(["Different text for different tokenizer."], vocab_size=260)
        tokenizer.save(str(data_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(data_dir / "tokenizer.json"),
            "vocab_size": 260,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (data_dir / "tokenizer.meta.json").write_text(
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

        # Try to verify dataset splits - should fail
        checkpoint = torch.load(tiny_checkpoint / "best.pt", map_location=device, weights_only=False)
        expected_split_hashes = checkpoint.get("dataset_split_hashes")

        with pytest.raises(ValueError, match="Dataset split hash mismatch"):
            verify_dataset_splits(data_dir, expected_split_hashes)


def test_evaluate_cli_help():
    """CLI help works."""
    import subprocess
    result = subprocess.run(
        ["python", "-m", "ned.evaluate", "--help"],
        capture_output=True,
        text=True,
        cwd="/Users/adityachaudhari/ned-lm"
    )
    assert result.returncode == 0
    assert "evaluation" in result.stdout.lower()


@pytest.mark.skipif(
    not Path("/Users/adityachaudhari/ned-lm/runs/pilot02/best.pt").exists(),
    reason="pilot02 checkpoint not available"
)
def test_evaluation_with_pilot02():
    """Smoke test evaluation with the real pilot02 checkpoint."""
    from ned.evaluate import (
        load_checkpoint_for_eval,
        verify_tokenizer,
        compute_full_validation_loss,
    )

    device = select_device("mps" if torch.backends.mps.is_available() else "cpu")
    run_dir = Path("/Users/adityachaudhari/ned-lm/runs/pilot02")
    data_dir = Path("/Users/adityachaudhari/ned-lm/data")

    model, model_config, tokenizer_info = load_checkpoint_for_eval(run_dir, device)
    verify_tokenizer(data_dir, tokenizer_info)

    sampler = BatchSampler(
        data_dir=data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    val_loss, total_targets = compute_full_validation_loss(model, sampler, "valid", device)
    perplexity = torch.exp(torch.tensor(val_loss)).item()

    assert val_loss > 0
    assert torch.isfinite(torch.tensor(val_loss))
    assert total_targets > 0
    assert perplexity > 1
    assert total_targets <= 106069  # validation split has ~106k tokens


def test_cpu_and_mps_support(tmp_data_dir, tiny_checkpoint):
    """Evaluation works on CPU and MPS (if available)."""
    from ned.evaluate import (
        load_checkpoint_for_eval,
        verify_tokenizer,
        compute_full_validation_loss,
    )

    # CPU
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    val_loss_cpu, total_targets_cpu = compute_full_validation_loss(model, sampler, "valid", device)
    assert torch.isfinite(torch.tensor(val_loss_cpu))
    assert total_targets_cpu > 0

    # MPS if available
    if torch.backends.mps.is_available():
        device = select_device("mps")
        model_mps, _, _ = load_checkpoint_for_eval(tiny_checkpoint, device)

        val_loss_mps, total_targets_mps = compute_full_validation_loss(model_mps, sampler, "valid", device)
        assert torch.isfinite(torch.tensor(val_loss_mps))
        assert total_targets_mps == total_targets_cpu
        # Loss should be very close (allowing for small numerical differences)
        assert val_loss_cpu == pytest.approx(val_loss_mps, rel=1e-4)