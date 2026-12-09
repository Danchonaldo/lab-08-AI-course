"""The training loop gives the table of run_q_learning, and splitting it changes nothing."""

import math

import numpy as np
import pytest

import lab08_core as core
from shoplearn import trainer
from shoplearn.learners import epsilon_greedy, q_update


def reference_q(settings: trainer.Settings, days: int) -> np.ndarray:
    """The table run_q_learning builds, captured through the update function it calls."""
    seen = {}

    def spy_update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params, trainer.GAMMA, days, settings.seed, epsilon_greedy,
                        spy_update, settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"].copy()


@pytest.mark.parametrize("settings, days", [
    (trainer.Settings(fee=0, seed=0), 1),
    (trainer.Settings(fee=200, seed=3), 1234),
    (trainer.Settings(fee=50, seed=7, alpha=0.3, half_life=math.inf, epsilon=0.5), 777),
    (trainer.Settings(fee=500, seed=11, alpha=1.0, half_life=5.0, epsilon=0.0), 250),
])
def test_one_session_equals_run_q_learning(settings, days):
    ts = trainer.train(trainer.start(settings), days)
    assert ts.days_trained == days
    assert np.array_equal(ts.q, reference_q(settings, days))


@pytest.mark.parametrize("a, b", [(1, 1), (99, 1), (100, 100), (150, 333), (1, 999)])
def test_split_in_memory_equals_one_go(a, b):
    settings = trainer.Settings(fee=200, seed=5)
    split = trainer.train(trainer.train(trainer.start(settings), a), b)
    whole = trainer.train(trainer.start(settings), a + b)
    assert split.days_trained == whole.days_trained == a + b
    assert np.array_equal(split.q, whole.q)
    assert np.array_equal(split.visits, whole.visits)
    assert split.state == whole.state


def test_illegal_orders_stay_minus_infinity():
    ts = trainer.train(trainer.start(trainer.Settings(fee=0, seed=1)), 2000)
    assert np.all(np.isneginf(ts.q[~ts.mask]))
    assert np.all(np.isfinite(ts.q[ts.mask]))


@pytest.mark.parametrize("bad", [
    dict(fee=-1, seed=0), dict(fee=0, seed=-1), dict(fee=0, seed=0, alpha=0.0),
    dict(fee=0, seed=0, alpha=1.5), dict(fee=0, seed=0, half_life=0.0),
    dict(fee=0, seed=0, half_life=math.nan), dict(fee=0, seed=0, epsilon=-0.1),
    dict(fee=0, seed=0, epsilon=1.1), dict(fee=1.5, seed=0),
])
def test_settings_reject_values_outside_the_allowed_range(bad):
    with pytest.raises(ValueError):
        trainer.Settings(**bad)


def test_evaluate_reports_consistent_numbers():
    ts = trainer.train(trainer.start(trainer.Settings(fee=200, seed=0)), 3000)
    report = trainer.evaluate(ts)
    assert report["days_trained"] == 3000
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] > -1e-6  # nothing beats value iteration
    assert len(report["policy"]) == 11
    for stock, order in enumerate(report["policy"]):
        assert 0 <= order <= 10 - stock
    assert report["policy"] == list(core.greedy_policy(ts.q, ts.mask).probs.argmax(axis=1))
