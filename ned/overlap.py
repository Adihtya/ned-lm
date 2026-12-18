"""Measure exact continuation overlap with the corresponding local training stream."""

import argparse
import json
from pathlib import Path

import numpy as np

from ned.prepare import file_hash


def longest_match(tokens, positions, sample):
    """Extend matching starts until no training position matches the next ID."""
    best = 0
    for i, token in enumerate(sample):
        if len(sample) - i <= best:
            break
        starts = positions(token)
        for j, target in enumerate(sample[i:]):
            if j:
                starts = starts[starts + j < len(tokens)]
                starts = starts[tokens[starts + j] == target]
            if not len(starts):
                break
            best = max(best, j + 1)
    return best


def measure(tokens, samples):
    order = np.argsort(tokens, kind="stable")
    boundaries = np.cumsum(np.bincount(tokens, minlength=65536))

    def positions(token):
        return order[boundaries[token - 1] if token else 0:boundaries[token]]

    results = []
    for row in samples:
        ids = row["tokens"]
        length = longest_match(tokens, positions, ids)
        results.append(dict(prompt=row["prompt"], temperature=row["temperature"],
                            length=len(ids), longest=length,
                            full_match=bool(ids) and length == len(ids)))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    data = json.loads(args.samples.read_text())
    path = Path(data["training_dir"]) / "encoded" / "train.bin"
    if file_hash(path) != data["training_hash"]:
        raise ValueError("Training stream hash mismatch")
    tokens = np.memmap(path, dtype="<u2", mode="r")
    results = measure(tokens, data["samples"])
    with args.samples.with_suffix(".overlap.json").open("x") as out:
        json.dump(results, out, indent=2)


if __name__ == "__main__":
    main()
