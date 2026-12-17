import hashlib
import json

import pytest

from ned.prepare import prepare, split_for


# SHA-256 buckets 70, 93 and 99 give a tiny fixture with all three splits.
STORIES = [
    {"id": "a", "text": "The fox found a tiny drum."},
    {"id": "b", "text": "A dog hid 33 socks."},
    {"id": "c", "text": "A dog hid 54 socks."},
]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_clean_and_deduplicate(tmp_path):
    source = tmp_path / "stories.jsonl"
    output = tmp_path / "splits"
    text = "Hello, चाँद! 🚀\nGood night.\n"
    write_rows(source, STORIES + [
        {"id": "d", "text": "Hello, चाँद! 🚀\r\nGood night.\r"},
        {"id": "e", "text": text},
        {"id": "f", "text": " \r\n\t"},
        {"id": "g", "text": ""},
        {"id": "h", "text": 4},
        {"text": "No ID"},
        {"id": "a", "text": "A red kite flew."},
    ])
    with source.open("ab") as stream:
        stream.write(b"not JSON\n\xff\n")

    manifest = prepare(source, output)
    assert manifest["input_lines"] == 12
    assert manifest["retained"] == 4
    assert manifest["rejected"] == {
        "duplicate_text": 1, "duplicate_id": 1, "empty_text": 2,
        "invalid_text": 1, "invalid_id": 1, "invalid_json_or_utf8": 2,
    }
    rows = read_rows(output / "train.jsonl")
    assert rows[-1] == {"id": "d", "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}


@pytest.mark.parametrize("bucket, expected", [
    (0, "train"), (89, "train"), (90, "valid"), (94, "valid"), (95, "test"), (99, "test")
])
def test_split_boundaries(bucket, expected):
    assert split_for({"sha256": f"{bucket:064x}"}) == expected


def test_splits_are_disjoint_stable_and_auditable(tmp_path):
    source = tmp_path / "stories.jsonl"
    output = tmp_path / "splits"
    records = STORIES + [
        {"id": "d", "text": "The clock rang.", "group_id": "clock"},
        {"id": "e", "text": "A dog hid 72 socks.", "group_id": "clock"},
    ]
    write_rows(source, records)
    manifest = prepare(source, output)
    snapshot = {file.name: file.read_bytes() for file in output.iterdir()}
    assert json.loads(snapshot["manifest.json"]) == manifest
    assert manifest["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()

    by_id = {}
    hashes = set()
    for name in ("train", "valid", "test"):
        path = output / f"{name}.jsonl"
        rows = read_rows(path)
        assert rows
        assert manifest["splits"][name] == {
            "count": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
        for row in rows:
            assert row["id"] not in by_id
            assert row["sha256"] not in hashes
            by_id[row["id"]] = name
            hashes.add(row["sha256"])
    assert set(by_id) == {"a", "b", "c", "d", "e"}
    assert by_id["d"] == by_id["e"]

    prepare(source, output)
    assert snapshot == {file.name: file.read_bytes() for file in output.iterdir()}
    write_rows(source, reversed(records))
    assert prepare(source, output)["splits"] == manifest["splits"]


def test_empty_split_preserves_previous_results(tmp_path):
    source = tmp_path / "stories.jsonl"
    output = tmp_path / "splits"
    write_rows(source, STORIES)
    prepare(source, output)
    before = {file.name: file.read_bytes() for file in output.iterdir()}
    write_rows(source, STORIES[:1])
    with pytest.raises(ValueError, match="Empty splits: valid, test"):
        prepare(source, output)
    assert before == {file.name: file.read_bytes() for file in output.iterdir()}


def test_conflicting_group_labels(tmp_path):
    source = tmp_path / "stories.jsonl"
    write_rows(source, STORIES + [
        {"id": "x", "text": "Two versions.", "group_id": "v1"},
        {"id": "y", "text": "Two versions.", "group_id": "v2"},
    ])
    with pytest.raises(ValueError, match="Conflicting group_id"):
        prepare(source, tmp_path / "splits")


@pytest.mark.parametrize("name", ["train.jsonl", "manifest.json"])
def test_input_cannot_be_replaced_by_output(tmp_path, name):
    source = tmp_path / name
    write_rows(source, STORIES)
    with pytest.raises(ValueError, match="Input file"):
        prepare(source, tmp_path)
    assert read_rows(source) == STORIES
