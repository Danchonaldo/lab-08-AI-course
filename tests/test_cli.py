"""The command line, run as a real subprocess, the way the marking script runs it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("SHOPLEARN_DEBUG", None)
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          env=env, capture_output=True, text=True, timeout=120)


def ok(*args):
    proc = run(*args)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def assert_clean_failure(proc, *words):
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr and "Traceback" not in proc.stdout
    assert proc.stdout == ""
    assert proc.stderr.strip(), "a failure must say what is wrong"
    for word in words:
        assert word in proc.stderr


def train(tmp_path, name, days, *extra, fee=200, seed=1):
    out = tmp_path / name
    ok("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)
    return out


# --- the contract ---------------------------------------------------------------------------

def test_train_then_evaluate_reports_every_required_key(tmp_path):
    report = ok("evaluate", train(tmp_path, "c.json", 500))
    for key in ["days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"]:
        assert key in report
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 1
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert len(report["q_sha256"]) == 64


@pytest.mark.parametrize("a, b", [(1, 1), (100, 200), (1234, 766)])
def test_resume_in_a_new_process_equals_one_go(tmp_path, a, b):
    whole = ok("evaluate", train(tmp_path, "whole.json", a + b))
    part = train(tmp_path, "part.json", a)
    ok("train", "--fee", 200, "--days", b, "--seed", 1, "--resume", part, "--out", part)
    resumed = ok("evaluate", part)
    assert resumed == whole


def test_resume_to_another_file_keeps_the_original(tmp_path):
    part = train(tmp_path, "part.json", 50)
    before = part.read_bytes()
    ok("train", "--fee", 200, "--days", 50, "--seed", 1, "--resume", part,
       "--out", tmp_path / "next.json")
    assert part.read_bytes() == before
    assert ok("evaluate", tmp_path / "next.json")["days_trained"] == 100


def test_resume_takes_saved_learning_settings(tmp_path):
    extra = ["--alpha", "0.25", "--half-life", "inf", "--epsilon", "0.4"]
    whole = ok("evaluate", train(tmp_path, "w.json", 300, *extra))
    part = train(tmp_path, "p.json", 120, *extra)
    ok("train", "--fee", 200, "--days", 180, "--seed", 1, "--resume", part, "--out", part)
    ok_again = ok("evaluate", part)
    assert ok_again == whole and ok_again["half_life"] == "inf"


def test_resume_accepts_matching_learning_settings(tmp_path):
    part = train(tmp_path, "p.json", 10, "--alpha", "0.3")
    ok("train", "--fee", 200, "--days", 10, "--seed", 1, "--alpha", "0.3", "--half-life", "50",
       "--epsilon", "0.2", "--resume", part, "--out", part)


def test_same_command_same_output(tmp_path):
    a = train(tmp_path, "a.json", 700, seed=3)
    b = train(tmp_path, "b.json", 700, seed=3)
    assert a.read_bytes() == b.read_bytes()
    assert ok("evaluate", a) == ok("evaluate", b)


def test_runs_from_another_working_directory(tmp_path):
    out = tmp_path / "c.json"
    proc = run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", out, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr


def test_compare_prints_one_route_per_row():
    result = ok("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert result["fee"] == 200 and result["days"] == 500 and result["n_seeds"] == 2
    assert [r["route"] for r in result["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    for r in result["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= r.keys()
    assert result == ok("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)


# --- when something is wrong ----------------------------------------------------------------

@pytest.mark.parametrize("args, word", [
    (["--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "0", "--seed", "0"], "--days"),
    (["--fee", "0", "--days", "5"], "--seed"),
    (["--fee", "-1", "--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "1.5", "--days", "5", "--seed", "0"], "--fee"),
    (["--fee", "0", "--days", "0", "--seed", "0"], "--days"),
    (["--fee", "0", "--days", "x", "--seed", "0"], "--days"),
    (["--fee", "0", "--days", "5", "--seed", "-3"], "--seed"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"], "--alpha"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "1.01"], "--alpha"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "0"], "--half-life"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "-inf"], "--half-life"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "nan"], "--half-life"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "-0.01"], "--epsilon"),
    (["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "2"], "--epsilon"),
])
def test_bad_train_argument(tmp_path, args, word):
    out = tmp_path / "c.json"
    assert_clean_failure(run("train", *args, "--out", out), word)
    assert not out.exists()


def test_missing_out(tmp_path):
    assert_clean_failure(run("train", "--fee", 0, "--days", 5, "--seed", 0), "--out")


@pytest.mark.parametrize("args", [[], ["--fee", "0", "--days", "5", "--n-seeds", "1"],
                                  ["--fee", "0", "--days", "0", "--n-seeds", "2"]])
def test_bad_compare_argument(args):
    assert_clean_failure(run("compare", *args))


def test_no_command_and_unknown_command():
    assert_clean_failure(run())
    assert_clean_failure(run("fly"))


@pytest.mark.parametrize("change, word", [
    (["--fee", "100", "--seed", "1"], "--fee"),
    (["--fee", "200", "--seed", "2"], "--seed"),
    (["--fee", "200", "--seed", "1", "--alpha", "0.4"], "--alpha"),
    (["--fee", "200", "--seed", "1", "--half-life", "inf"], "--half-life"),
    (["--fee", "200", "--seed", "1", "--epsilon", "0.1"], "--epsilon"),
])
def test_resume_with_other_settings(tmp_path, change, word):
    part = train(tmp_path, "p.json", 20)
    before = part.read_bytes()
    out = tmp_path / "next.json"
    proc = run("train", "--days", 5, *change, "--resume", part, "--out", out)
    assert_clean_failure(proc, word, "match")
    assert not out.exists() and part.read_bytes() == before


def test_resume_needs_fee_and_seed(tmp_path):
    part = train(tmp_path, "p.json", 20)
    assert_clean_failure(run("train", "--days", 5, "--seed", 1, "--resume", part, "--out", part))


def damaged(tmp_path, kind):
    path = train(tmp_path, "c.json", 150)
    data = path.read_bytes()
    if kind == "truncated":
        path.write_bytes(data[: len(data) // 2])
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "edited":
        path.write_bytes(data.replace(b'"days_trained": 150', b'"days_trained": 151'))
    elif kind == "version":
        path.write_bytes(data.replace(b'"format_version": 1', b'"format_version": 99'))
    elif kind == "garbage":
        path.write_bytes(os.urandom(64))
    return path


@pytest.mark.parametrize("kind, word", [("truncated", "damaged"), ("empty", "damaged"),
                                        ("edited", "damaged"), ("version", "version"),
                                        ("garbage", "damaged")])
def test_evaluate_bad_checkpoint(tmp_path, kind, word):
    assert_clean_failure(run("evaluate", damaged(tmp_path, kind)), word)


@pytest.mark.parametrize("kind", ["truncated", "edited", "version"])
def test_resume_from_bad_checkpoint_writes_nothing(tmp_path, kind):
    path = damaged(tmp_path, kind)
    out = tmp_path / "next.json"
    proc = run("train", "--fee", 200, "--days", 5, "--seed", 1, "--resume", path, "--out", out)
    assert_clean_failure(proc)
    assert not out.exists()


def test_missing_checkpoint(tmp_path):
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"), "not found")
    out = tmp_path / "o.json"
    proc = run("train", "--fee", 0, "--days", 5, "--seed", 0, "--resume", tmp_path / "nope.json",
               "--out", out)
    assert_clean_failure(proc, "not found")
    assert not out.exists()


def test_unwritable_out(tmp_path):
    assert_clean_failure(run("train", "--fee", 0, "--days", 5, "--seed", 0,
                             "--out", tmp_path / "no" / "such" / "dir.json"), "cannot write")
