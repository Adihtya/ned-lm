"""Explicitly stream a limited sample from a pinned TinyStories revision."""

import argparse
import json
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ned.prepare import file_hash


DATASET = "roneneldan/TinyStories"


def import_stories(output: Path, revision: str, limit: int) -> dict:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be a full 40-character commit hash")
    metadata = output.with_suffix(".source.json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Choose a new output path to preserve the existing sample")

    from datasets import load_dataset

    stories = load_dataset(DATASET, split="train", revision=revision, streaming=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        raw = Path(temp) / output.name
        count = 0
        with raw.open("w", encoding="utf-8") as stream:
            for count, row in enumerate(islice(stories, limit), start=1):
                record = {"id": f"tinystories-{count:08d}", "text": row["text"]}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if not count:
            raise ValueError("No stories received")
        info = {
            "dataset": DATASET,
            "split": "train",
            "revision": revision,
            "limit": limit,
            "count": count,
            "sha256": file_hash(raw),
        }
        sidecar = Path(temp) / metadata.name
        sidecar.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        raw.replace(output)
        sidecar.replace(metadata)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/tinystories.jsonl"))
    parser.add_argument("--revision", required=True, help="Full dataset commit hash")
    parser.add_argument("--limit", type=int, required=True, help="Maximum stories to fetch")
    args = parser.parse_args()
    try:
        info = import_stories(args.output, args.revision, args.limit)
    except ImportError as error:
        parser.error(f"{error}. Install the optional dependency with python -m pip install datasets")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
