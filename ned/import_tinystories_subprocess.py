"""Standalone subprocess script for importing TinyStories with reliable completion signal.

This script runs in a separate process to avoid Arrow shutdown stalls in the parent.
It writes an atomic completion manifest after all documents are successfully written
and flushed to disk, allowing the parent process to independently verify completion.
"""

import argparse
import json
import os
import sys
import re
import hashlib
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


def file_hash(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


DATASET = "roneneldan/TinyStories"


def import_stories_subprocess(
    output: Path,
    revision: str,
    limit: int,
    progress_every: int = 5000,
    completion_manifest: Path | None = None,
) -> dict:
    """Import stories with atomic completion manifest.

    Args:
        output: Path to output JSONL file
        revision: Pinned dataset revision (40-char hex)
        limit: Maximum stories to fetch
        progress_every: Report progress every N documents
        completion_manifest: Path to write completion manifest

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

    # Determine completion manifest path
    if completion_manifest is None:
        completion_manifest = output.with_suffix(".completion.json")

    metadata = output.with_suffix(".source.json")

    # Check for existing files
    if output.exists() or metadata.exists() or completion_manifest.exists():
        raise FileExistsError("Choose a new output path to preserve existing files")

    from datasets import load_dataset

    # Load dataset with streaming to avoid downloading entire dataset
    stories = load_dataset(DATASET, split="train", revision=revision, streaming=True)

    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    sha256 = None

    with TemporaryDirectory(dir=output.parent) as temp:
        temp_path = Path(temp)
        raw_path = temp_path / output.name

        # Write stories to temp file
        raw_file = raw_path.open("w", encoding="utf-8")
        try:
            for count, row in enumerate(islice(stories, limit), start=1):
                record = {"id": f"tinystories-{count:08d}", "text": row["text"]}
                raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                # Progress report to stderr (not captured by parent stdout)
                if count % progress_every == 0:
                    print(f"Progress: {count}/{limit} documents", file=sys.stderr, flush=True)

            if count == 0:
                raise ValueError("No stories received")

            # Ensure all data is flushed to disk
            raw_file.flush()
            os.fsync(raw_file.fileno())
        finally:
            raw_file.close()

        # Compute hash after flush
        sha256 = file_hash(raw_path)

        # Write source metadata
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

    # Final progress report
    print(f"Progress: {count}/{limit} documents", file=sys.stderr, flush=True)

    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file path")
    parser.add_argument("--revision", required=True, help="Full 40-character dataset commit hash")
    parser.add_argument("--limit", type=int, required=True, help="Maximum stories to fetch")
    parser.add_argument("--progress-every", type=int, default=5000, help="Progress report interval")
    parser.add_argument("--completion-manifest", type=Path, help="Completion manifest path (default: output.completion.json)")
    args = parser.parse_args()

    try:
        import_stories_subprocess(
            args.output,
            args.revision,
            args.limit,
            args.progress_every,
            args.completion_manifest,
        )
    except ImportError as error:
        print(f"Error: {error}. Install with: python -m pip install datasets", file=sys.stderr)
        sys.exit(1)
    except (OSError, ValueError, FileExistsError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    # Success - exit code 0
    sys.exit(0)


if __name__ == "__main__":
    main()