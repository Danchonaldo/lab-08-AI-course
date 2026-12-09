"""The part that remembers: save, load, and resume through a file without replaying."""

import json
import math

import numpy as np
import pytest

from shoplearn import checkpoint, trainer
from shoplearn.checkpoint import CheckpointError


def trained(days, **kw):
    settings = trainer.Settings(**{"fee": 200, "seed": 4, **kw})
    return trainer.train(trainer.start(settings), days)


def assert_same_state(a, b):
    assert a.settings == b.settings
    assert a.days_trained == b.days_trained
    assert np.array_equal(a.q, b.q)
    assert np.array_equal(a.visits, b.visits)
    assert a.state == b.state
    assert a.env.get_state() == b.env.get_state()
    assert a.agent_rng.bit_generator.state == b.agent_rng.bit_generator.state


@pytest.mark.parametrize("days", [0, 1, 100, 1234])
def test_round_trip_restores_everything(tmp_path, days):
    ts = trained(days, half_life=math.inf)
    checkpoint.save(ts, tmp_path / "c.json")
    assert_same_state(checkpoint.load(tmp_path / "c.json"), ts)


@pytest.mark.parametrize("a, b", [(1, 1), (100, 1), (99, 101), (250, 750), (1999, 1)])
def test_resume_through_file_equals_one_go_bit_for_bit(tmp_path, a, b):
    checkpoint.save(trained(a), tmp_path / "c.json")
    resumed = trainer.train(checkpoint.load(tmp_path / "c.json"), b)
    whole = trained(a + b)
    assert_same_state(resumed, whole)
    assert trainer.q_sha256(resumed.q) == trainer.q_sha256(whole.q)


def test_many_sessions_equal_one(tmp_path):
    path = tmp_path / "c.json"
    checkpoint.save(trainer.start(trainer.Settings(fee=50, seed=9)), path)
    for days in [3, 97, 1, 199, 500]:
        checkpoint.save(trainer.train(checkpoint.load(path), days), path)
    one = trainer.train(trainer.start(trainer.Settings(fee=50, seed=9)), 800)
    assert_same_state(checkpoint.load(path), one)


def test_resume_does_not_replay_earlier_days(tmp_path, monkeypatch):
    checkpoint.save(trained(5000), tmp_path / "c.json")
    calls = []
    real_update = trainer.q_update
    monkeypatch.setattr(trainer, "q_update", lambda *a: (calls.append(1), real_update(*a)))
    trainer.train(checkpoint.load(tmp_path / "c.json"), 10)
    assert len(calls) == 10


def test_save_leaves_no_temporary_files(tmp_path):
    checkpoint.save(trained(10), tmp_path / "c.json")
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0.0, 0.1, 0.5, 0.99])
def test_truncated_file(tmp_path, keep):
    path = tmp_path / "c.json"
    checkpoint.save(trained(300), path)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep)])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_altered_number_fails_checksum(tmp_path):
    path = tmp_path / "c.json"
    checkpoint.save(trained(300), path)
    doc = json.loads(path.read_text())
    doc["payload"]["days_trained"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "c.json"
    path.write_bytes(b"\x00\xff\xfe garbage")
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


@pytest.mark.parametrize("version", [0, 2, "1", None])
def test_unknown_format_version(tmp_path, version):
    path = tmp_path / "c.json"
    doc = checkpoint.to_document(trained(10))
    doc["format_version"] = version
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_other_json_is_not_a_checkpoint(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_inconsistent_payload_with_valid_checksum_is_rejected(tmp_path):
    """A file whose checksum was recomputed after an edit is still checked for sense."""
    doc = checkpoint.to_document(trained(10))
    doc["payload"]["q"][10][5] = "0x0.0p+0"  # an order that does not fit gets a finite value
    doc["sha256"] = __import__("hashlib").sha256(checkpoint._canonical(doc["payload"])).hexdigest()
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.from_document(doc)


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError):
        checkpoint.load(tmp_path)


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX file modes")
def test_checkpoint_gets_the_usual_file_mode(tmp_path):
    import os
    mask = os.umask(0o022)
    try:
        checkpoint.save(trained(1), tmp_path / "c.json")
    finally:
        os.umask(mask)
    assert (tmp_path / "c.json").stat().st_mode & 0o777 == 0o644
