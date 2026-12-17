"""Clean a local UTF-8 story corpus and split whole documents reproducibly."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


SPLITS = ("train", "valid", "test")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_record(line: bytes) -> dict[str, str]:
    try:
        row = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("invalid_json_or_utf8") from None
    if not isinstance(row, dict):
        raise ValueError("invalid_record")
    for key in ("id", "group_id"):
        if key == "group_id" and key not in row:
            continue
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"invalid_{key}")
    if not isinstance(row.get("text"), str):
        raise ValueError("invalid_text")
    text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ValueError("empty_text")

    record = {"id": row["id"], "text": text, "sha256": text_hash(text)}
    if "group_id" in row:
        record["group_id"] = row["group_id"]
    return record


def split_for(record: dict[str, str]) -> str:
    # Related versions share a bucket even when their wording differs.
    digest = record["sha256"]
    if "group_id" in record:
        digest = text_hash("group:" + record["group_id"])
    bucket = int(digest, 16) % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "valid"
    return "test"


def read_source(source: Path, rejected: Counter) -> tuple[list, dict]:
    candidates = []
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for line in stream:
            digest.update(line)
            try:
                candidates.append(clean_record(line))
            except ValueError as error:
                rejected[str(error)] += 1

    provenance = {"path": str(source), "sha256": digest.hexdigest()}
    metadata = source.with_suffix(".source.json")
    if metadata.exists():
        upstream = json.loads(metadata.read_text(encoding="utf-8"))
        if not isinstance(upstream, dict) or upstream.get("sha256") != provenance["sha256"]:
            raise ValueError("Source metadata does not match the input file hash")
        provenance["upstream"] = upstream
    return candidates, provenance


def partition(candidates: list, rejected: Counter) -> dict:
    # Prefer a labeled version, then break ties consistently across input orders.
    candidates.sort(key=lambda r: ("group_id" not in r, r["id"], r["sha256"]))
    splits = {name: [] for name in SPLITS}
    seen_ids = set()
    seen_text = {}
    for record in candidates:
        key = record["sha256"]
        if key in seen_text:
            group = record.get("group_id")
            if group and group != seen_text[key]:
                raise ValueError("Conflicting group_id values for identical text")
            rejected["duplicate_text"] += 1
        elif record["id"] in seen_ids:
            rejected["duplicate_id"] += 1
        else:
            seen_ids.add(record["id"])
            seen_text[key] = record.get("group_id")
            splits[split_for(record)].append(record)

    empty = [name for name in SPLITS if not splits[name]]
    if empty:
        raise ValueError(f"Empty splits: {', '.join(empty)}. Add more distinct stories.")
    return splits


def prepare(source: Path, output: Path = Path("data/splits")) -> dict:
    filenames = [f"{name}.jsonl" for name in SPLITS] + ["manifest.json"]
    for filename in filenames:
        if source.resolve() == (output / filename).resolve():
            raise ValueError("Input file cannot also be a split output")

    rejected = Counter()
    candidates, provenance = read_source(source, rejected)
    splits = partition(candidates, rejected)
    retained = sum(len(rows) for rows in splits.values())
    manifest = {
        "source": provenance,
        "input_lines": retained + sum(rejected.values()),
        "retained": retained,
        "rejected": dict(rejected),
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    # Finish all writes before replacing any previous split. Publish the manifest last.
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for name, records in splits.items():
            path = staging / f"{name}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            manifest["splits"][name] = {"count": len(records), "sha256": file_hash(path)}
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for filename in filenames:
            (staging / filename).replace(output / filename)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    try:
        manifest = prepare(args.input, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
