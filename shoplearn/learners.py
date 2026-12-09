"""The three learning functions of Lab 07, unchanged in behaviour.

They are the student functions of ``lab07_three_routes.ipynb`` (Lab 07), moved into a module so
that the program and the tests can import them. Their signatures are the ones ``lab08_core``
expects (``BackupFn``, ``ChooseFn``, ``UpdateFn``).
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One value-iteration lookahead: ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table of shape ``(actions, states, states)``.
        reward: Expected reward of shape ``(states, actions)``.
        mask: Legal (state, action) pairs, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)`` with ``-inf`` on orders that do not fit.
    """
    # p_next[a, s, s2] @ v sums over the NEXT state s2 and gives expected_next[a, s];
    # transpose to (states, actions) so it lines up with reward[s, a].
    expected_next = (p_next @ v).T
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)  # orders that do not fit are never a candidate


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Draws ``rng.random()`` once, and ``rng.choice`` once more only when exploring. Ties in the
    greedy branch go to the smaller order (``np.argmax`` takes the first maximum).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))            # explore: uniform over the legal orders
    values = q[state, legal]
    return int(legal[np.argmax(values)])         # exploit: best legal order (ties -> the smaller)


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place. Returns nothing.

    The 100-day calendar cut is truncation, not termination, so the target always bootstraps
    from the best legal value of the next stock.
    """
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
