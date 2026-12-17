import json

import numpy as np
import pytest
import torch

from ned.data import BatchSampler
from ned.prepare import file_hash
from ned.tokenize import train_tokenizer


@pytest.fixture
def write_data(tmp_path):
    encoded = tmp_path / "encoded"
    encoded.mkdir()
    model = tmp_path / "tokenizer.json"
    train_tokenizer(["Tiny story."], 260).save(str(model))
    info = {"vocab_size": 260, "sha256": file_hash(model)}
    (tmp_path / "tokenizer.meta.json").write_text(json.dumps(info))

    def write(**streams):
        manifest = {
            "tokenizer_sha256": info["sha256"],
            "vocab_size": 260,
            "dtype": "<u2",
            "splits": {},
        }
        for name, ids in streams.items():
            path = encoded / f"{name}.bin"
            np.asarray(ids, dtype="<u2").tofile(path)
            manifest["splits"][name] = {"token_count": len(ids), "sha256": file_hash(path)}
        (encoded / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path

    return write


def test_one_token_shift(write_data):
    data = write_data(train=[8, 19, 42, 17, 3])
    sampler = BatchSampler(data, context_length=4)
    x, y = sampler.train_batch(1)
    assert x.tolist() == [[8, 19, 42, 17]]
    assert y.tolist() == [[19, 42, 17, 3]]


def test_exact_257_token_boundary(write_data):
    sampler = BatchSampler(write_data(train=range(257)))
    x, y = sampler.train_batch(2)
    for tensor in (x, y):
        assert tensor.shape == (2, 256)
        assert tensor.dtype == torch.long
        assert tensor.is_contiguous()
        assert tensor.device.type == "cpu"
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert y[:, -1].tolist() == [256, 256]
    # A caller can edit a batch without modifying its targets or the source.
    x[0, 1] = 99
    assert y[0, 0].item() == 1
    assert sampler.train_batch(1)[0][0, 1].item() == 1


def test_last_legal_window_and_story_boundary(write_data):
    data = write_data(train=[8, 9, 2, 1, 10, 11], valid=[50] * 5)
    sampler = BatchSampler(data, context_length=4)
    x, y = sampler.batch_at("train", [0, 1])
    assert x.tolist() == [[8, 9, 2, 1], [9, 2, 1, 10]]
    assert y.tolist() == [[9, 2, 1, 10], [2, 1, 10, 11]]
    for invalid in ([-1], [2], [0.5], []):
        with pytest.raises(ValueError):
            sampler.batch_at("train", invalid)


def test_training_does_not_change_validation_or_debug_batches(write_data):
    data = write_data(train=range(100), valid=range(100, 200))
    sampler = BatchSampler(data, context_length=8, seed=7)
    reference = BatchSampler(data, context_length=8, seed=7)
    validation = sampler.validation_batch(3, index=2)
    fixed = sampler.train_batch(3, fixed=True)
    assert validation[0].min() >= 100
    assert not torch.equal(validation[0], sampler.validation_batch(3, index=1)[0])
    for _ in range(5):
        batch = sampler.train_batch(3)
        assert batch[1].max() < 100
        torch.testing.assert_close(batch, reference.train_batch(3))
        torch.testing.assert_close(sampler.validation_batch(3, index=2), validation)
        torch.testing.assert_close(sampler.train_batch(3, fixed=True), fixed)
    assert not torch.equal(batch[0], fixed[0])


@pytest.mark.parametrize("count", [0, 256])
def test_split_too_short(write_data, count):
    sampler = BatchSampler(write_data(train=range(count)))
    with pytest.raises(ValueError, match="needs at least 257"):
        sampler.train_batch(1)


def test_invalid_id_even_outside_sampled_window(write_data):
    sampler = BatchSampler(write_data(train=[0, 1, 259, 260]), context_length=2)
    with pytest.raises(ValueError, match="token ID"):
        sampler.batch_at("train", [0])


@pytest.mark.parametrize("damage, message", [
    ("truncate", "file length"),
    ("change_byte", "file hash"),
    ("tokenizer_sha256", "tokenizer hash"),
    ("vocab_size", "vocabulary size"),
    ("dtype", "little-endian"),
])
def test_corrupt_artifacts(write_data, damage, message):
    data = write_data(train=[1, 10, 12, 2])
    binary = data / "encoded/train.bin"
    if damage == "truncate":
        binary.write_bytes(binary.read_bytes()[:-1])
    elif damage == "change_byte":
        binary.write_bytes(b"\x03" + binary.read_bytes()[1:])
    else:
        path = data / "encoded/manifest.json"
        manifest = json.loads(path.read_text())
        manifest[damage] = "wrong"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        BatchSampler(data, context_length=3).train_batch(1)


def test_invalid_arguments(write_data):
    data = write_data(train=[1, 2, 3])
    with pytest.raises(ValueError, match="context_length"):
        BatchSampler(data, context_length=0)
    sampler = BatchSampler(data, context_length=2)
    with pytest.raises(ValueError, match="batch_size"):
        sampler.train_batch(0)
    with pytest.raises(ValueError, match="index"):
        sampler.validation_batch(1, index=-1)
    with pytest.raises(ValueError, match="Unknown split"):
        sampler.batch_at("other", [0])
