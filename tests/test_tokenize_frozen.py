"""Tests for frozen-tokenizer encoding mode."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ned.tokenize import (
    train_tokenizer, encode_frozen, load_tokenizer, SPECIAL, file_hash, texts_from
)
from ned.prepare import SPLITS


def make_prepared_splits(tmp_path, name="splits", vocab_size=260, seed=777, tokenizer_sha256="placeholder"):
    """Create a prepared splits directory with JSONL files and manifest."""
    splits_dir = tmp_path / name
    splits_dir.mkdir()

    rng = np.random.default_rng(seed)
    splits = {}
    for split_name in ("train", "valid", "test"):
        path = splits_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i in range(500):
                text = f"Story {i} for {split_name} with some text to encode."
                record = {"id": f"{split_name}-{i:06d}", "text": text}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        splits[split_name] = {
            "count": 500,
            "sha256": file_hash(path),
        }

    manifest = {
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
        "dtype": "<u2",
        "splits": splits,
    }
    (splits_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return splits_dir, splits


def test_frozen_tokenizer_encoding(tmp_path):
    """Encode splits with frozen tokenizer from separate directory."""
    from ned.tokenize import train_tokenizer, SPECIAL, file_hash

    # Create frozen tokenizer dir
    tokenizer_dir = tmp_path / "frozen_tokenizer"
    tokenizer_dir.mkdir()

    tokenizer = train_tokenizer(["Frozen tokenizer training text with enough diversity."], vocab_size=260)
    tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
    meta = {
        "sha256": file_hash(tokenizer_dir / "tokenizer.json"),
        "vocab_size": 260,
        "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
        "splits_dir": "encoded",
        "train_sha256": "",
    }
    (tokenizer_dir / "tokenizer.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    frozen_sha256 = meta["sha256"]

    # Create splits dir with different data (JSONL files ready for encoding)
    splits_dir, splits = make_prepared_splits(tmp_path, name="splits", vocab_size=260, seed=777, tokenizer_sha256=frozen_sha256)

    # Create output dir
    output_dir = tmp_path / "encoded_output"
    output_dir.mkdir()

    # Run frozen encode
    manifest = encode_frozen(
        data=tmp_path,
        tokenizer_dir=tokenizer_dir,
        splits_dir=splits_dir,
        output_dir=output_dir,
    )

    # Verify manifest
    assert manifest["tokenizer_sha256"] == frozen_sha256
    assert manifest["vocab_size"] == 260
    assert "train" in manifest["splits"]
    assert "valid" in manifest["splits"]
    assert "test" in manifest["splits"]

    # Verify output files exist
    assert (output_dir / "train.bin").exists()
    assert (output_dir / "valid.bin").exists()
    assert (output_dir / "test.bin").exists()
    assert (output_dir / "manifest.json").exists()

    # Verify manifest content
    out_manifest = json.loads((output_dir / "manifest.json").read_text())
    assert out_manifest["tokenizer_sha256"] == frozen_sha256
    assert out_manifest["vocab_size"] == 260


def test_frozen_tokenizer_mismatch_rejection(tmp_path):
    """Reject encoding if tokenizer SHA-256 differs from frozen tokenizer."""
    from ned.tokenize import train_tokenizer, SPECIAL, file_hash

    # Create frozen tokenizer dir with standard vocab
    tokenizer_dir = tmp_path / "frozen_tokenizer"
    tokenizer_dir.mkdir()

    frozen_text = "Frozen tokenizer with unique text that creates distinct vocabulary. " * 500
    tokenizer = train_tokenizer([frozen_text], vocab_size=260)
    tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
    meta = {
        "sha256": file_hash(tokenizer_dir / "tokenizer.json"),
        "vocab_size": 260,
        "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
        "splits_dir": "encoded",
        "train_sha256": "",
    }
    (tokenizer_dir / "tokenizer.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    frozen_sha256 = meta["sha256"]

    # Create corrupted tokenizer with DIFFERENT vocab size (forces different SHA)
    corrupt_dir = tmp_path / "corrupt_tokenizer"
    corrupt_dir.mkdir()
    corrupt_text = "Completely different vocabulary words: xyzzy plugh foobar baz quux. Different training text entirely." * 500
    corrupt_tokenizer = train_tokenizer([corrupt_text], vocab_size=270)
    corrupt_tokenizer.save(str(corrupt_dir / "tokenizer.json"))
    corrupt_meta = {
        "sha256": file_hash(corrupt_dir / "tokenizer.json"),
        "vocab_size": 270,
        "special_ids": {s: corrupt_tokenizer.token_to_id(s) for s in SPECIAL},
        "splits_dir": "encoded",
        "train_sha256": "",
    }
    (corrupt_dir / "tokenizer.meta.json").write_text(
        json.dumps(corrupt_meta, indent=2) + "\n", encoding="utf-8"
    )

    # Verify they have different SHAs
    assert corrupt_meta["sha256"] != frozen_sha256, "SHAs should be different"

    # Create splits dir with proper JSONL files
    def make_prepared_splits(tmp_path, name="splits", vocab_size=260, seed=777):
        splits_dir = tmp_path / name
        splits_dir.mkdir()

        rng = np.random.default_rng(seed)
        splits = {}
        for split_name in ("train", "valid", "test"):
            path = splits_dir / f"{split_name}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for i in range(500):
                    text = f"Story {i} for {split_name} with some text to encode."
                    record = {"id": f"{split_name}-{i:06d}", "text": text}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            splits[split_name] = {
                "count": 500,
                "sha256": file_hash(path),
            }

        manifest = {
            "tokenizer_sha256": "placeholder",
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": splits,
        }
        (splits_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        return splits_dir, splits

    splits_dir, splits = make_prepared_splits(tmp_path, name="splits", vocab_size=260, seed=777)

    # Update manifest with correct tokenizer hash (from frozen tokenizer)
    manifest = {
        "tokenizer_sha256": frozen_sha256,  # The expected frozen tokenizer SHA
        "vocab_size": 260,
        "dtype": "<u2",
        "splits": splits,
    }
    (splits_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    output_dir = tmp_path / "encoded_output"
    output_dir.mkdir()

    # Run frozen encode with corrupted tokenizer - should fail
    with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
        encode_frozen(
            data=tmp_path,
            tokenizer_dir=corrupt_dir,  # Wrong tokenizer
            splits_dir=splits_dir,
            output_dir=tmp_path / "encoded_output",
        )