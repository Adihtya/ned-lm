import json
import sys
from types import SimpleNamespace

import pytest

from ned.import_tinystories import import_stories_direct
from ned.prepare import prepare


REVISION = "ab" * 20


def test_stream_limit_and_provenance(tmp_path, monkeypatch):
    def load_dataset(name, **kwargs):
        assert name == "roneneldan/TinyStories"
        assert kwargs == {"split": "train", "streaming": True, "revision": REVISION}
        yield {"text": "The fox found a tiny drum."}
        yield {"text": "A dog hid 33 socks."}
        yield {"text": "A dog hid 54 socks."}
        pytest.fail("Importer read past its limit")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    source = tmp_path / "sample.jsonl"
    info = import_stories_direct(source, REVISION, 3)
    assert info["count"] == 3
    assert info["revision"] == REVISION
    assert json.loads((tmp_path / "sample.source.json").read_text()) == info
    manifest = prepare(source, tmp_path / "splits")
    assert manifest["source"]["upstream"] == info
    assert manifest["retained"] == 3
    with pytest.raises(FileExistsError):
        import_stories_direct(source, REVISION, 3)
    with source.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="hash"):
        prepare(source, tmp_path / "splits")


def test_bad_arguments_before_import(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        import_stories_direct(tmp_path / "out.jsonl", REVISION, 0)
    with pytest.raises(ValueError, match="revision"):
        import_stories_direct(tmp_path / "out.jsonl", "main", 3)


def test_interrupted_stream_leaves_no_partial_sample(tmp_path, monkeypatch):
    def load_dataset(*args, **kwargs):
        yield {"text": "One story."}
        raise ConnectionError("interrupted")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    with pytest.raises(ConnectionError):
        import_stories_direct(tmp_path / "out.jsonl", REVISION, 2)
    assert not list(tmp_path.iterdir())
