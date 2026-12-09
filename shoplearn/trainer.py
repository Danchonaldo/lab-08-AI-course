"""Q-learning that can stop after any day and continue later as if it had never stopped.

The loop is the loop of ``lab08_core.run_q_learning``, line for line, but split in two: ``start``
does what ``run_q_learning`` does before its ``for`` loop, and ``train`` runs any number of its
iterations on a ``TrainingState``. Everything one iteration reads is in that state, so running
``train(s, a)`` then ``train(s, b)`` is the same computation as ``train(s, a + b)``.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
"""Discount factor, fixed for the whole program."""

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. A resume must use the same settings."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the ranges the README allows."""
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or not self.half_life > 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> core.ShopParams:
        """The shop these settings train on."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the next day of training depends on.

    Attributes:
        settings: Fee, seed and the learning settings.
        days_trained: Days trained over all sessions so far.
        q: The table, shape ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: Updates so far of each (state, action) pair; sets the step size.
        state: Stock on the shelf the next morning.
        env: The shop, including its day counter and demand generator.
        agent_rng: The agent's own exploration generator.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    state: int
    env: core.InventoryEnv
    agent_rng: np.random.Generator

    @property
    def mask(self) -> np.ndarray:
        """Legal (stock, order) pairs."""
        return core.legal_mask(self.env.params)


def start(settings: Settings) -> TrainingState:
    """A fresh run: exactly what ``run_q_learning`` sets up before its first day."""
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(settings.params)
    mask = core.legal_mask(settings.params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    state, _ = env.reset(seed=env_seed)
    return TrainingState(settings, 0, q, visits, state, env, agent_rng)


def train(ts: TrainingState, days: int) -> TrainingState:
    """Run ``days`` more days of Q-learning on ``ts``, in place, and return it.

    The body is the body of the ``for`` loop of ``run_q_learning``; keep the two in step.
    """
    if days < 0:
        raise ValueError("days must not be negative")
    s = ts.settings
    mask = ts.mask
    q, visits, env, rng = ts.q, ts.visits, ts.env, ts.agent_rng
    state = ts.state
    for _ in range(days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    ts.state = state
    ts.days_trained += days
    return ts


def evaluate(ts: TrainingState) -> dict[str, Any]:
    """The report of ``python -m shoplearn evaluate``: how good the greedy policy of ``q`` is."""
    params = ts.settings.params
    mask = ts.mask
    policy = core.greedy_policy(ts.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": ts.days_trained,
        "fee": ts.settings.fee,
        "seed": ts.settings.seed,
        "alpha": ts.settings.alpha,
        "half_life": ts.settings.half_life,
        "epsilon": ts.settings.epsilon,
        "gamma": GAMMA,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": core.describe_policy(policy),
        "q_sha256": q_sha256(ts.q),
    }


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that the README defines (little-endian float64, C order)."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
