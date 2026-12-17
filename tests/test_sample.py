"""Tests for NED text generation (page 15)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ned.config import NEDConfig, TINY_CONFIG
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
# Tests for sample.py
# ---------------------------------------------------------------------------


def test_greedy_reproducibility(tiny_checkpoint, tmp_data_dir):
    """Same seed produces identical greedy output."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_greedy,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    # We need to load the tokenizer to encode
    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    # Encode prompt
    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Generate twice with same seed (greedy doesn't use seed, but should be identical)
    out1 = generate_greedy(model, input_ids.clone(), 20, eos_id, pad_id, bos_id)
    out2 = generate_greedy(model, input_ids.clone(), 20, eos_id, pad_id, bos_id)

    assert out1 == out2, "Greedy decoding not reproducible"


def test_temperature_sampling_changes_with_seed(tiny_checkpoint, tmp_data_dir):
    """Different seeds produce different temperature samples."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_temperature,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Generate with different seeds
    out1 = generate_temperature(model, input_ids.clone(), 20, 0.8, 40, eos_id, pad_id, bos_id, seed=42)
    out2 = generate_temperature(model, input_ids.clone(), 20, 0.8, 40, eos_id, pad_id, bos_id, seed=123)

    # With different seeds, outputs should differ (very high probability)
    # Note: they could theoretically be the same, but extremely unlikely
    assert out1 != out2 or len(out1) == 0, "Different seeds should produce different samples"


def test_temperature_zero_is_greedy(tiny_checkpoint, tmp_data_dir):
    """Temperature 0.0 should behave like greedy decoding."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_temperature,
        generate_greedy,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    greedy_out = generate_greedy(model, input_ids.clone(), 20, eos_id, pad_id, bos_id)
    temp_zero_out = generate_temperature(model, input_ids.clone(), 20, 0.0, 40, eos_id, pad_id, bos_id, seed=42)

    assert temp_zero_out == greedy_out, "Temperature 0.0 should match greedy"


def test_top_k_one_is_greedy(tiny_checkpoint, tmp_data_dir):
    """Top-k=1 should behave like greedy decoding."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_temperature,
        generate_greedy,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    greedy_out = generate_greedy(model, input_ids.clone(), 20, eos_id, pad_id, bos_id)
    top1_out = generate_temperature(model, input_ids.clone(), 20, 0.8, 1, eos_id, pad_id, bos_id, seed=42)

    assert top1_out == greedy_out, "Top-k=1 should match greedy"


def test_eos_stops_generation(tiny_checkpoint, tmp_data_dir):
    """Generation stops when EOS token is produced."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_greedy,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Generate with large max_new_tokens, should stop at EOS
    generated = generate_greedy(model, input_ids.clone(), 1000, eos_id, pad_id, bos_id)

    # Should not contain EOS in generated tokens (EOS stops before being added)
    assert eos_id not in generated, "EOS should not appear in generated tokens"
    assert len(generated) <= 1000, "Should not exceed max_new_tokens"


def test_pad_never_generated(tiny_checkpoint, tmp_data_dir):
    """PAD token (0) should never be generated."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_greedy,
        generate_temperature,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Test greedy
    greedy_out = generate_greedy(model, input_ids.clone(), 50, eos_id, pad_id, bos_id)
    assert pad_id not in greedy_out, "PAD should not be generated (greedy)"

    # Test temperature
    temp_out = generate_temperature(model, input_ids.clone(), 50, 0.8, 40, eos_id, pad_id, bos_id, seed=42)
    assert pad_id not in temp_out, "PAD should not be generated (temperature)"


def test_bos_not_repeated(tiny_checkpoint, tmp_data_dir):
    """BOS token should not be generated after the initial one."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_greedy,
        generate_temperature,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Verify input has exactly one BOS at position 0
    assert input_ids[0, 0].item() == bos_id
    assert (input_ids[0, 1:] == bos_id).sum().item() == 0

    # Generate
    greedy_out = generate_greedy(model, input_ids.clone(), 50, eos_id, pad_id, bos_id)
    assert bos_id not in greedy_out, "BOS should not be generated after initial"

    temp_out = generate_temperature(model, input_ids.clone(), 50, 0.8, 40, eos_id, pad_id, bos_id, seed=42)
    assert bos_id not in temp_out, "BOS should not be generated after initial (temperature)"


def test_context_cropping(tiny_checkpoint, tmp_data_dir):
    """Prompt longer than context length is cropped from the left."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]

    # Create a prompt that will encode to more than context_length tokens
    long_prompt = "word " * 100  # Should exceed tiny context of 16
    input_ids = encode_prompt(
        tokenizer, long_prompt, model_config["context_length"], bos_id, eos_id
    ).to(device)

    assert input_ids.size(1) <= model_config["context_length"], "Prompt should be cropped"
    assert input_ids[0, 0].item() == bos_id, "First token should still be BOS"


def test_special_token_strings_handled(tiny_checkpoint, tmp_data_dir):
    """Literal special token strings in prompt are encoded correctly."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
    )

    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint(tiny_checkpoint, device)
    verify_tokenizer(tmp_data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]

    # Prompt containing literal "<bos>" and "<eos>" strings
    prompt = "Hello <bos> world <eos> test"
    input_ids = encode_prompt(
        tokenizer, prompt, model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Should not crash, and should encode the literal strings
    assert input_ids.size(1) > 0


def test_checkpoint_compatibility_mismatch(tmp_data_dir):
    """Loading a checkpoint with different model config should fail."""
    from ned.sample import load_checkpoint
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

    # load_checkpoint should fail when building model from corrupted config
    with pytest.raises((RuntimeError, ValueError, IndexError), match="mismatch|size|shape|out of range|Missing key"):
        load_checkpoint(run_dir, device)


def test_tokenizer_fingerprint_mismatch(tmp_data_dir, tiny_checkpoint):
    """Loading with a different tokenizer should fail."""
    from ned.sample import verify_tokenizer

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


def test_generate_cli_help():
    """CLI help works."""
    import subprocess
    result = subprocess.run(
        ["python", "-m", "ned.sample", "--help"],
        capture_output=True,
        text=True,
        cwd="/Users/adityachaudhari/ned-lm"
    )
    assert result.returncode == 0
    assert "generation" in result.stdout.lower()


# ---------------------------------------------------------------------------
# Integration test with actual pilot02 checkpoint (if available)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("/Users/adityachaudhari/ned-lm/runs/pilot02/best.pt").exists(),
    reason="pilot02 checkpoint not available"
)
def test_generation_with_pilot02():
    """Smoke test generation with the real pilot02 checkpoint."""
    from ned.sample import (
        load_checkpoint,
        verify_tokenizer,
        encode_prompt,
        generate_greedy,
        generate_temperature,
    )

    device = select_device("mps" if torch.backends.mps.is_available() else "cpu")
    run_dir = Path("/Users/adityachaudhari/ned-lm/runs/pilot02")
    data_dir = Path("/Users/adityachaudhari/ned-lm/data")

    model, model_config, tokenizer_info = load_checkpoint(run_dir, device)
    verify_tokenizer(data_dir, tokenizer_info)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    input_ids = encode_prompt(
        tokenizer, "Once upon a time", model_config["context_length"], bos_id, eos_id
    ).to(device)

    # Greedy
    greedy_out = generate_greedy(model, input_ids.clone(), 20, eos_id, pad_id, bos_id)
    assert isinstance(greedy_out, list)
    assert all(isinstance(t, int) for t in greedy_out)
    assert all(0 <= t < model_config["vocab_size"] for t in greedy_out)

    # Temperature
    temp_out = generate_temperature(model, input_ids.clone(), 20, 0.8, 40, eos_id, pad_id, bos_id, seed=42)
    assert isinstance(temp_out, list)
    assert all(isinstance(t, int) for t in temp_out)
    assert all(0 <= t < model_config["vocab_size"] for t in temp_out)

    # Decode should work
    from ned.sample import decode_tokens
    greedy_text = decode_tokens(tokenizer, greedy_out)
    temp_text = decode_tokens(tokenizer, temp_out)
    assert isinstance(greedy_text, str)
    assert isinstance(temp_text, str)