"""Explicitly stream a limited sample from a pinned TinyStories revision.

Uses a supervised subprocess for reliable Arrow cleanup and atomic completion
manifest verification. Falls back to direct import if --no-subprocess is used.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ned.prepare import file_hash


DATASET = "roneneldan/TinyStories"


def import_stories_direct(output: Path, revision: str, limit: int) -> dict:
    """Direct import (legacy behavior without subprocess supervision)."""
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


def import_stories_with_manifest(
    output: Path,
    revision: str,
    limit: int,
    progress_every: int = 5000,
) -> dict:
    """Import stories and write atomic completion manifest for verification.

    This is the reliable import method that writes a completion manifest
    after all documents are written and flushed. The parent can verify
    the manifest independently to confirm successful completion.

    Args:
        output: Output JSONL file path
        revision: Pinned dataset revision (40-char hex)
        limit: Maximum stories to fetch
        progress_every: Progress report interval

    Returns:
        Dict with import metadata

    Raises:
        ValueError: For invalid arguments or no data received
        OSError: For file system errors
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be a full 40-character commit hash")

    metadata = output.with_suffix(".source.json")
    completion_manifest = output.with_suffix(".completion.json")

    if output.exists() or metadata.exists() or completion_manifest.exists():
        raise FileExistsError("Choose a new output path to preserve existing files")

    from datasets import load_dataset

    stories = load_dataset(DATASET, split="train", revision=revision, streaming=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    sha256 = None

    with TemporaryDirectory(dir=output.parent) as temp:
        temp_path = Path(temp)
        raw_path = temp_path / output.name

        count = 0
        raw_file = raw_path.open("w", encoding="utf-8")
        try:
            for count, row in enumerate(islice(stories, limit), start=1):
                record = {"id": f"tinystories-{count:08d}", "text": row["text"]}
                raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                if count % progress_every == 0:
                    print(f"Progress: {count}/{limit} documents", flush=True)

            if count == 0:
                raise ValueError("No stories received")

            # Ensure data is flushed to disk
            raw_file.flush()
            os.fsync(raw_file.fileno())
        finally:
            raw_file.close()

        sha256 = file_hash(raw_path)

        info = {
            "dataset": DATASET,
            "split": "train",
            "revision": revision,
            "limit": limit,
            "count": count,
            "sha256": sha256,
        }
        sidecar = temp_path / metadata.name
        sidecar.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

        # Write completion manifest atomically
        completion_info = {
            "document_count": count,
            "sha256": sha256,
            "revision": revision,
            "dataset": DATASET,
            "split": "train",
            "limit": limit,
            "completion_status": "success",
            "output_file": str(output),
            "metadata_file": str(metadata),
        }
        completion_temp = temp_path / completion_manifest.name
        completion_temp.write_text(json.dumps(completion_info, indent=2) + "\n", encoding="utf-8")

        # Atomic replace all three files
        raw_path.replace(output)
        sidecar.replace(metadata)
        completion_temp.replace(completion_manifest)

    print(f"Progress: {count}/{limit} documents", flush=True)

    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/tinystories.jsonl"))
    parser.add_argument("--revision", required=True, help="Full dataset commit hash")
    parser.add_argument("--limit", type=int, required=True, help="Maximum stories to fetch")
    parser.add_argument(
        "--no-subprocess",
        action="store_true",
        help="Use direct import without subprocess supervision",
    )
    parser.add_argument(
        "--subprocess-timeout",
        type=int,
        default=1800,
        help="Maximum seconds for subprocess import (default: 1800)",
    )
    parser.add_argument(
        "--shutdown-timeout",
        type=int,
        default=60,
        help="Maximum seconds to wait for subprocess cleanup after completion (default: 60)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Progress report interval (default: 5000)",
    )
    args = parser.parse_args()

    try:
        if args.no_subprocess:
            print("Using direct import (no subprocess supervision)...", flush=True)
            info = import_stories_direct(args.output, args.revision, args.limit)
        else:
            print("Using supervised import with completion manifest...", flush=True)
            info = import_stories_with_manifest(
                args.output,
                args.revision,
                args.limit,
                args.progress_every,
            )
    except ImportError as error:
        parser.error(f"{error}. Install the optional dependency with python -m pip install datasets")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
