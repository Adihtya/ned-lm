import json

import numpy as np
import pytest

from ned.prepare import SPLITS, file_hash
from ned.tokenize import SPECIAL, encode, fit, load_tokenizer, train_tokenizer


@pytest.fixture
def tokenizer():
    return train_tokenizer(["The tiny boat. A little cat."], vocab_size=268)


@pytest.mark.parametrize("text", [
    "  Spaces\tand\nnewlines\r\n ",
    "Hello! “Where's the moon?”",
    "A 🐈 with a 🧶.",
    "नमस्ते दुनिया!",
    "Hey Peter, notes kholo!",
    "literal <pad> <bos> <eos> <unk>",
    "",
])
def test_round_trip(tokenizer, text):
    ids = tokenizer.encode(text).ids
    special_ids = [tokenizer.token_to_id(s) for s in SPECIAL]
    assert ids[0] == special_ids[1]
    assert ids[-1] == special_ids[2]
    assert not set(special_ids).intersection(ids[1:-1])
    assert all(0 <= token < 268 for token in ids)
    assert tokenizer.decode(ids) == text


@pytest.fixture
def prepared(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    texts = {
        "train": ["The tiny boat.", "A little cat."],
        "valid": ["खोलो! 🔑", "  A\tB\n"],
        "test": ["The sign read <eos>."],
    }
    manifest = {"splits": {}}
    for name, stories in texts.items():
        path = splits / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for i, text in enumerate(stories):
                stream.write(json.dumps({"id": f"{name}-{i}", "text": text}) + "\n")
        manifest["splits"][name] = {"sha256": file_hash(path), "count": len(stories)}
    (splits / "manifest.json").write_text(json.dumps(manifest))
    return splits, texts


def test_fit_reads_only_train_and_checks_size(tmp_path, prepared):
    splits, _ = prepared
    # A missing held-out file must not affect learning the vocabulary.
    (splits / "valid.jsonl").rename(splits / "heldout.jsonl")
    info = fit(tmp_path, splits, 268)
    assert info["vocab_size"] == 268
    assert info["sha256"] == file_hash(tmp_path / "tokenizer.json")
    assert set(info["special_ids"].values()) == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="of 4096"):
        fit(tmp_path, splits)
    assert load_tokenizer(tmp_path)[1] == info


@pytest.mark.parametrize("size", [259, 4097])
def test_invalid_vocabulary(size):
    with pytest.raises(ValueError, match="Vocabulary"):
        train_tokenizer(["tiny"], size)


def test_saved_tokens_and_document_offsets(tmp_path, prepared):
    splits, texts = prepared
    fit(tmp_path, splits, 268)
    tokenizer, info = load_tokenizer(tmp_path)
    manifest = encode(tmp_path)
    encoded = tmp_path / "encoded"
    assert manifest == json.loads((encoded / "manifest.json").read_text())
    assert manifest["tokenizer_sha256"] == info["sha256"]
    assert manifest["dtype"] == "<u2"
    for name in SPLITS:
        split = manifest["splits"][name]
        path = encoded / f"{name}.bin"
        assert split["sha256"] == file_hash(path)
        assert split["source_sha256"] == file_hash(splits / f"{name}.jsonl")
        ids = np.fromfile(path, dtype="<u2")
        assert ids.max() < info["vocab_size"]
        offsets = split["offsets"]
        assert offsets[0] == 0
        assert offsets[-1] == split["token_count"] == len(ids)
        assert len(offsets) - 1 == split["document_count"] == len(texts[name])
        for i, text in enumerate(texts[name]):
            story = ids[offsets[i]:offsets[i + 1]].tolist()
            assert story == tokenizer.encode(text).ids
            assert tokenizer.decode(story) == text
            assert story.count(info["special_ids"]["<bos>"]) == 1
            assert story.count(info["special_ids"]["<eos>"]) == 1


def test_modified_tokenizer_rejected(tmp_path, prepared):
    splits, _ = prepared
    fit(tmp_path, splits, 268)
    with (tmp_path / "tokenizer.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="Tokenizer hash"):
        encode(tmp_path)


def test_changed_splits_do_not_replace_existing_tokens(tmp_path, prepared):
    splits, _ = prepared
    fit(tmp_path, splits, 268)
    encode(tmp_path)
    output = tmp_path / "encoded"
    before = {f.name: f.read_bytes() for f in output.iterdir()}
    with (splits / "valid.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="valid split hash"):
        encode(tmp_path)
    path = splits / "manifest.json"
    updated = json.loads(path.read_text())
    updated["splits"]["train"]["sha256"] = "0" * 64
    path.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="Training split changed"):
        encode(tmp_path)
    assert before == {f.name: f.read_bytes() for f in output.iterdir()}
