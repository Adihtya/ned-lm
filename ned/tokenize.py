"""Fit a byte-level BPE tokenizer, encode prepared splits, or inspect one story."""

import argparse
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from ned.config import NEDConfig
from ned.prepare import SPLITS, file_hash


VOCAB_SIZE = NEDConfig().vocab_size
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
MIN_VOCAB = 256 + len(SPECIAL)


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    if not MIN_VOCAB <= vocab_size <= VOCAB_SIZE:
        raise ValueError(f"Vocabulary must be between {MIN_VOCAB} and {VOCAB_SIZE}")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL,
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    actual = tokenizer.get_vocab_size()
    if actual != vocab_size:
        raise ValueError(
            f"Learned {actual} of {vocab_size} entries. Add more diverse training text."
        )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[(s, tokenizer.token_to_id(s)) for s in ("<bos>", "<eos>")],
    )
    # Literal strings like "<eos>" in a story must stay ordinary text.
    tokenizer.encode_special_tokens = True
    return tokenizer


def texts_from(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            yield json.loads(line)["text"]


def checked_split(directory: Path, name: str, info: dict) -> Path:
    path = directory / f"{name}.jsonl"
    if file_hash(path) != info["sha256"]:
        raise ValueError(f"{name} split hash mismatch. Check the preparation manifest.")
    return path


def fit(data: Path, splits: Path, vocab_size: int = VOCAB_SIZE) -> dict:
    manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    train = manifest["splits"]["train"]
    path = checked_split(splits, "train", train)
    tokenizer = train_tokenizer(texts_from(path), vocab_size)
    data.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data) as temp:
        model = Path(temp) / "tokenizer.json"
        tokenizer.save(str(model))
        info = {
            "sha256": file_hash(model),
            "vocab_size": vocab_size,
            "special_ids": {s: tokenizer.token_to_id(s) for s in SPECIAL},
            "splits_dir": os.path.relpath(splits, data),
            "train_sha256": train["sha256"],
        }
        metadata = Path(temp) / "tokenizer.meta.json"
        metadata.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        model.replace(data / model.name)
        metadata.replace(data / metadata.name)
    return info


def load_tokenizer(data: Path) -> tuple[Tokenizer, dict]:
    info = json.loads((data / "tokenizer.meta.json").read_text(encoding="utf-8"))
    path = data / "tokenizer.json"
    if file_hash(path) != info["sha256"]:
        raise ValueError("Tokenizer hash mismatch")
    tokenizer = Tokenizer.from_file(str(path))
    # This runtime option is not serialized in tokenizer.json.
    tokenizer.encode_special_tokens = True
    if tokenizer.get_vocab_size() != info["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size mismatch")
    return tokenizer, info


def encode_split(tokenizer: Tokenizer, source: Path, output: Path) -> dict:
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    vocab_size = tokenizer.get_vocab_size()
    offsets = [0]
    with output.open("wb") as stream:
        for text in texts_from(source):
            ids = tokenizer.encode(text).ids
            if ids[0] != bos or ids[-1] != eos or ids.count(bos) != 1 or ids.count(eos) != 1:
                raise ValueError(f"Invalid story boundaries in {source.name} row {len(offsets)}")
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f"Out-of-range token in {source.name} row {len(offsets)}")
            if tokenizer.decode(ids) != text:
                raise ValueError(f"Round trip failed for {source.name} row {len(offsets)}")
            stream.write(np.asarray(ids, dtype="<u2").tobytes())
            offsets.append(offsets[-1] + len(ids))
    return {
        "token_count": offsets[-1],
        "document_count": len(offsets) - 1,
        "offsets": offsets,
        "sha256": file_hash(output),
    }


def encode(data: Path) -> dict:
    tokenizer, info = load_tokenizer(data)
    directory = data / info["splits_dir"]
    prepared = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = prepared["splits"]
    if splits["train"]["sha256"] != info["train_sha256"]:
        raise ValueError("Training split changed. Fit the tokenizer again.")
    manifest = {
        "tokenizer_sha256": info["sha256"],
        "vocab_size": info["vocab_size"],
        "dtype": "<u2",
        "splits": {},
    }
    output = data / "encoded"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for name in SPLITS:
            source = checked_split(directory, name, splits[name])
            result = encode_split(tokenizer, source, staging / f"{name}.bin")
            if result["document_count"] != splits[name]["count"]:
                raise ValueError(f"{name} document count mismatch")
            result["source_sha256"] = splits[name]["sha256"]
            manifest["splits"][name] = result
        metadata = staging / "manifest.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in SPLITS:
            (staging / f"{name}.bin").replace(output / f"{name}.bin")
        metadata.replace(output / metadata.name)
    return manifest


def encode_frozen(data: Path, tokenizer_dir: Path, splits_dir: Path, output_dir: Path) -> dict:
    """Encode splits with a frozen tokenizer from a separate directory.

    This mode bypasses the training split hash check while preserving all
    other integrity checks (token range, BOS/EOS, round-trip).

    Args:
        data: Base data directory (unused, kept for interface compatibility)
        tokenizer_dir: Directory containing frozen tokenizer.json and tokenizer.meta.json
        splits_dir: Directory containing prepared splits (train/valid/test.jsonl + manifest.json)
        output_dir: Directory for encoded output

    Returns:
        Encoding manifest with independent corpus hashes
    """
    # Load frozen tokenizer
    tokenizer, info = load_tokenizer(tokenizer_dir)
    tokenizer_sha256 = info["sha256"]
    vocab_size = info["vocab_size"]

    # Load splits from separate directory
    prepared = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
    splits = prepared["splits"]
    manifest_tokenizer_sha256 = prepared.get("tokenizer_sha256")

    # Verify tokenizer SHA-256 matches the frozen tokenizer in the manifest
    if manifest_tokenizer_sha256 is not None and info["sha256"] != manifest_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch: tokenizer={info['sha256'][:16]}... "
            f"vs manifest frozen={manifest_tokenizer_sha256[:16]}..."
        )

    manifest = {
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
        "dtype": "<u2",
        "splits": {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp)
        for name in SPLITS:
            # Verify split file exists and matches manifest
            source = checked_split(splits_dir, name, splits[name])
            result = encode_split(tokenizer, source, staging / f"{name}.bin")
            if result["document_count"] != splits[name]["count"]:
                raise ValueError(f"{name} document count mismatch")
            result["source_sha256"] = splits[name]["sha256"]
            manifest["splits"][name] = result
        metadata = staging / "manifest.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in SPLITS:
            (staging / f"{name}.bin").replace(output_dir / f"{name}.bin")
        metadata.replace(output_dir / metadata.name)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit", help="Learn merges from train.jsonl only")
    fitting.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    fitting.add_argument("--splits", type=Path, help="Prepared directory (default DATA_DIR/splits)")
    commands.add_parser("encode", help="Write one token stream per prepared split")
    frozen_encode = commands.add_parser("frozen-encode", help="Encode splits with frozen tokenizer from separate directory")
    frozen_encode.add_argument("--tokenizer-dir", type=Path, required=True, help="Directory containing frozen tokenizer.json and tokenizer.meta.json")
    frozen_encode.add_argument("--splits-dir", type=Path, required=True, help="Directory containing prepared splits (train/valid/test.jsonl + manifest.json)")
    frozen_encode.add_argument("--output-dir", type=Path, required=True, help="Directory for encoded output")
    commands.add_parser("inspect", help="Show one round trip").add_argument("text")
    args = parser.parse_args()
    data = args.data_dir
    try:
        if args.command == "fit":
            info = fit(data, args.splits or data / "splits", args.vocab_size)
            print(json.dumps(info, indent=2))
        elif args.command == "encode":
            manifest = encode(data)
            for name, split in manifest["splits"].items():
                print(name, split["document_count"], "documents,", split["token_count"], "tokens")
        elif args.command == "frozen-encode":
            manifest = encode_frozen(
                data=args.data_dir,
                tokenizer_dir=args.tokenizer_dir,
                splits_dir=args.splits_dir,
                output_dir=args.output_dir,
            )
            for name, split in manifest["splits"].items():
                print(name, split["document_count"], "documents,", split["token_count"], "tokens")
        else:
            tokenizer, _ = load_tokenizer(data)
            result = tokenizer.encode(args.text)
            decoded = tokenizer.decode(result.ids)
            print("Tokens", result.tokens)
            print("IDs", result.ids)
            print("Decoded", repr(decoded))
            if decoded != args.text:
                raise ValueError("Decoded text differs from input")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
