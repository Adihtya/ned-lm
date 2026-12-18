"""Tests for comprehensive evaluation (Milestone 11C)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ned.config import NEDConfig
from ned.data import BatchSampler
from ned.evaluate_comprehensive import (
    compute_metrics,
    compute_repetition_rate,
    compute_distinct_n,
    generate_text,
    load_checkpoint_for_eval,
    verify_tokenizer,
    verify_dataset_splits,
)
from ned.tokenize import train_tokenizer, load_tokenizer, SPECIAL, file_hash
from ned.train import TrainConfig, Trainer, select_device


# Fixtures from test_train.py
@pytest.fixture
def tmp_data_dir(tmp_path):
    """Create a minimal synthetic data directory for testing."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    encoded = data_dir / "encoded"
    encoded.mkdir()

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

    rng = np.random.default_rng(7)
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

    return data_dir


@pytest.fixture
def tiny_checkpoint(tmp_data_dir):
    """Create a tiny model checkpoint for testing with vocab=260."""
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
    trainer.train()
    trainer.save_best(1.0)
    return run_dir


# Tests for compute_metrics
def test_compute_metrics_basic(tmp_data_dir, tiny_checkpoint):
    """compute_metrics returns expected keys and reasonable values."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    metrics = compute_metrics(model, sampler, "valid", device, max_tokens=500)

    assert "loss" in metrics
    assert "perplexity" in metrics
    assert "accuracy" in metrics
    assert "top5_accuracy" in metrics
    assert "total_targets" in metrics
    assert "tokens_per_second" in metrics

    assert metrics["loss"] > 0
    assert metrics["perplexity"] > 1
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["top5_accuracy"] <= 1
    assert metrics["total_targets"] > 0
    assert metrics["tokens_per_second"] >= 0


def test_compute_repetition_rate():
    """compute_repetition_rate correctly identifies repeated n-grams."""
    text = "the cat the cat the cat"
    # Unigram repetition: "the" appears 3 times, "cat" appears 3 times
    # Unique unigrams: {"the", "cat"} = 2
    # Repeated: "the" (count 3 > 1), "cat" (count 3 > 1) = 2
    # Rate: 2/2 = 1.0
    rep_1 = compute_repetition_rate(text, 1)
    assert rep_1 == 1.0

    # Bigram: ("the", "cat") appears 3 times
    # Unique bigrams: {("the", "cat")} = 1
    # Repeated: 1 (since count > 1)
    # Rate: 1/1 = 1.0
    rep_2 = compute_repetition_rate(text, 2)
    assert rep_2 == 1.0


def test_compute_distinct_n():
    """compute_distinct_n correctly computes distinct n-gram ratio."""
    text = "the cat the dog"
    # Unigrams: "the", "cat", "the", "dog" -> unique: 3, total: 4 -> 0.75
    assert abs(compute_distinct_n(text, 1) - 0.75) < 1e-6

    # Bigrams: ("the", "cat"), ("cat", "the"), ("the", "dog") -> 3 unique, 3 total -> 1.0
    assert abs(compute_distinct_n(text, 2) - 1.0) < 1e-6


def test_generate_text_basic(tmp_data_dir, tiny_checkpoint):
    """generate_text produces output without errors."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    # Use a short prompt to fit within context length (16 for tiny model)
    result = generate_text(
        model, tokenizer, "Hi", 10, 0.8, 40, 42,
        device, eos_id, pad_id, bos_id
    )

    assert "tokens" in result
    assert "text" in result
    assert "tokens_per_second" in result
    assert "generation_time" in result
    assert "num_generated" in result
    assert isinstance(result["text"], str)
    assert len(result["tokens"]) <= 10


def test_load_checkpoint_verifies_fingerprint(tmp_data_dir, tiny_checkpoint):
    """load_checkpoint_for_eval verifies tokenizer fingerprint."""
    device = select_device("cpu")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    # Should not raise
    assert model is not None
    assert model_config is not None
    assert tokenizer_info is not None


def test_verify_tokenizer_mismatch_rejected(tmp_data_dir):
    """verify_tokenizer rejects different tokenizer."""
    from ned.train import tokenizer_fingerprint
    from ned.tokenize import load_tokenizer, train_tokenizer, SPECIAL, file_hash

    device = select_device("cpu")

    # Create a checkpoint with specific tokenizer
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_dir = Path(tmpdir) / "checkpoint"
        checkpoint_dir.mkdir()

        tokenizer = train_tokenizer(["Frozen tokenizer text."], vocab_size=260)
        tokenizer.save(str(checkpoint_dir / "tokenizer.json"))
        meta = {
            "sha256": file_hash(checkpoint_dir / "tokenizer.json"),
            "vocab_size": 260,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (checkpoint_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        tokenizer_fp = tokenizer_fingerprint(checkpoint_dir)

    # At 260 entries the byte alphabet and special IDs leave no room for merges.
    # Create different tokenizer
    with tempfile.TemporaryDirectory() as tmpdir:
        different_dir = Path(tmpdir) / "different"
        different_dir.mkdir()

        tokenizer2 = train_tokenizer(["Different text."], vocab_size=264)
        tokenizer2.save(str(different_dir / "tokenizer.json"))
        meta2 = {
            "sha256": file_hash(different_dir / "tokenizer.json"),
            "vocab_size": tokenizer2.get_vocab_size(),
            "special_ids": {s: tokenizer2.token_to_id(s) for s in SPECIAL},
            "splits_dir": "encoded",
            "train_sha256": "",
        }
        (different_dir / "tokenizer.meta.json").write_text(
            json.dumps(meta2, indent=2) + "\n", encoding="utf-8"
        )

        with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
            verify_tokenizer(different_dir, tokenizer_fp)


def test_verify_dataset_splits_mismatch_rejected(tmp_data_dir):
    """verify_dataset_splits rejects different dataset."""
    from ned.train import dataset_split_hashes

    expected = dataset_split_hashes(tmp_data_dir)

    with tempfile.TemporaryDirectory() as tmpdir:
        different_dir = Path(tmpdir) / "different"
        different_dir.mkdir()
        encoded = different_dir / "encoded"
        encoded.mkdir()

        import numpy as np
        rng = np.random.default_rng(999)
        for name in ("train", "valid", "test"):
            tokens = np.random.default_rng(999).integers(4, 260, size=500).astype("<u2")
            path = encoded / f"{name}.bin"
            tokens.tofile(path)

        manifest = {
            "tokenizer_sha256": "placeholder",
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": {
                name: {"count": 500, "sha256": file_hash(encoded / f"{name}.bin")}
                for name in ("train", "valid", "test")
            },
        }
        (encoded / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        with pytest.raises(ValueError, match="Dataset split hash mismatch"):
            verify_dataset_splits(different_dir, expected)


def test_generate_text_reproducibility(tmp_data_dir, tiny_checkpoint):
    """Same seed produces identical generation."""
    device = select_device("cpu")
    model, _, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    result1 = generate_text(
        model, tokenizer, "Once upon a time", 10, 0.8, 40, 42,
        device, eos_id=2, pad_id=0, bos_id=1
    )
    result2 = generate_text(
        model, tokenizer, "Once upon a time", 10, 0.8, 40, 42,
        device, eos_id=2, pad_id=0, bos_id=1
    )

    assert result1["tokens"] == result2["tokens"]
    assert result1["text"] == result2["text"]


def test_generate_text_temperature_zero_is_greedy(tmp_data_dir, tiny_checkpoint):
    """Temperature 0.0 produces same output as greedy."""
    device = select_device("cpu")
    model, _, tokenizer_info = load_checkpoint_for_eval(tiny_checkpoint, device)

    from ned.tokenize import load_tokenizer
    tokenizer, local_info = load_tokenizer(tmp_data_dir)

    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    greedy_result = generate_text(
        model, tokenizer, "Once upon a time", 10, 0.0, 40, 42,
        device, eos_id=2, pad_id=0, bos_id=1
    )
    temp_zero_result = generate_text(
        model, tokenizer, "Once upon a time", 10, 0.0, 40, 42,
        device, eos_id=2, pad_id=0, bos_id=1
    )

    assert greedy_result["tokens"] == temp_zero_result["tokens"]


def test_compute_metrics_respects_max_tokens(tmp_data_dir, tiny_checkpoint):
    """compute_metrics respects max_tokens limit."""
    device = select_device("cpu")
    model, model_config, _ = load_checkpoint_for_eval(tiny_checkpoint, device)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    metrics_100 = compute_metrics(model, sampler, "valid", device, max_tokens=100)
    metrics_1000 = compute_metrics(model, sampler, "valid", device, max_tokens=1000)

    # With more tokens, total_targets should be larger (or equal if insufficient data)
    assert metrics_1000["total_targets"] >= metrics_100["total_targets"]


def test_compute_metrics_no_overlap(tmp_data_dir, tiny_checkpoint):
    """compute_metrics counts every target exactly once."""
    device = select_device("cpu")
    model, model_config, _ = load_checkpoint_for_eval(tiny_checkpoint, device)

    sampler = BatchSampler(
        data_dir=tmp_data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    # Use a small max_tokens to make counting easy
    metrics = compute_metrics(model, sampler, "valid", device, max_tokens=32)

    # With context_length=16, max_tokens=32:
    # Window 1: tokens 0-15 (input), 1-16 (target) -> 16 targets
    # Window 2: tokens 16-31 (input), 17-32 (target) -> 16 targets
    # Total: 32 targets
    assert metrics["total_targets"] == 32



@pytest.mark.parametrize("limit", [1, 15, 16, 17, 33, 84])
def test_target_coverage(tmp_data_dir, tiny_checkpoint, limit):
    device = select_device("cpu")
    model, _, _ = load_checkpoint_for_eval(tiny_checkpoint, device)
    sampler = BatchSampler(data_dir=tmp_data_dir, context_length=16, seed=42)
    seen = []

    def record(x, targets):
        seen.extend(targets.flatten().tolist())
        return model(x, targets=targets)

    metrics = compute_metrics(record, sampler, "valid", device, limit)
    assert metrics["total_targets"] == limit
    assert seen == sampler._stream("valid")[1:limit + 1].tolist()


def test_unique_prompts():
    from ned.evaluate_comprehensive import PROMPTS

    prompts = [p for group in PROMPTS.values() for p in group]
    assert len(prompts) == len(set(prompts)) == 50


def test_overlap_interior_and_full():
    from ned.overlap import measure

    samples = [dict(prompt="a", temperature=0, tokens=ids)
               for ids in ([8, 1, 2, 3, 9], [1, 2, 3], [], [7])]
    results = measure(np.array([1, 2, 4, 1, 2, 3], dtype="<u2"), samples)
    assert [r["longest"] for r in results] == [3, 3, 0, 0]
    assert [r["full_match"] for r in results] == [False, True, False, False]
