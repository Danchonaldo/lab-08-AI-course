"""Saving and loading a ``TrainingState`` as one JSON file.

Format (version 1)::

    {
      "format": "shoplearn-checkpoint",
      "format_version": 1,
      "sha256": "<hash of the canonical JSON of payload>",
      "payload": {
        "settings": {"fee": int, "seed": int, "alpha": hex, "half_life": hex, "epsilon": hex},
        "gamma": hex,
        "days_trained": int,
        "q": [[hex, ...] x 11] x 11,        # float.hex, so every bit survives; "-inf" if illegal
        "visits": [[int, ...] x 11] x 11,
        "state": int,                       # stock on the shelf the next morning
        "env": InventoryEnv.get_state(),    # stock, day in the episode, demand generator
        "agent_rng": Generator.bit_generator.state
      }
    }

Floats are written with ``float.hex`` rather than as JSON numbers: the conversion is exact both
ways, and it also spells ``inf`` and ``-inf``, which strict JSON cannot. The checksum makes a
damaged file (a flipped digit, a hand edit) fail to load instead of loading a different table.
The file is written to a temporary name and renamed, so a crash never leaves half a checkpoint
under the real name.
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.trainer import GAMMA, Settings, TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """The checkpoint is missing, damaged, or of a format this program does not read."""


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def to_document(ts: TrainingState) -> dict[str, Any]:
    """The JSON document of ``ts`` (plain dicts, lists, ints and strings only)."""
    s = ts.settings
    payload = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": float(s.alpha).hex(),
                     "half_life": float(s.half_life).hex(), "epsilon": float(s.epsilon).hex()},
        "gamma": float(GAMMA).hex(),
        "days_trained": ts.days_trained,
        "q": [[float(x).hex() for x in row] for row in ts.q],
        "visits": [[int(x) for x in row] for row in ts.visits],
        "state": int(ts.state),
        "env": ts.env.get_state(),
        "agent_rng": ts.agent_rng.bit_generator.state,
    }
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "sha256": hashlib.sha256(_canonical(payload)).hexdigest(),
        "payload": payload,
    }


def save(ts: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``ts`` to ``path`` atomically (temporary file in the same folder, then rename)."""
    path = Path(path)
    text = json.dumps(to_document(ts), indent=1, allow_nan=False) + "\n"
    folder = path.parent if str(path.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=folder)
    try:
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes it owner-only; use the usual mode
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: With a short reason, if the file is missing, unreadable, truncated,
            altered, of another format or version, or does not describe a valid state.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint is a directory, not a file: {path}") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON; "
                              f"truncated or overwritten?)") from None
    return from_document(doc, str(path))


def from_document(doc: Any, where: str = "checkpoint") -> TrainingState:
    """Rebuild a ``TrainingState`` from the document of ``to_document``, checking everything."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise CheckpointError(f"{where} is not a shoplearn checkpoint")
    version = doc.get("format_version")
    if version != FORMAT_VERSION:
        raise CheckpointError(f"{where} has format version {version!r}; this program reads "
                              f"version {FORMAT_VERSION} only")
    payload = doc.get("payload")
    if not isinstance(payload, dict):
        raise CheckpointError(f"{where} is damaged (no payload)")
    try:
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
    except (TypeError, ValueError):
        raise CheckpointError(f"{where} is damaged (payload cannot be re-encoded)") from None
    if digest != doc.get("sha256"):
        raise CheckpointError(f"{where} is damaged (checksum does not match its contents)")
    try:
        return _rebuild(payload)
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        raise CheckpointError(f"{where} is damaged ({type(exc).__name__}: {exc})") from None


def _int(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("expected an integer, got a boolean")
    return operator.index(value)


def _rebuild(p: dict[str, Any]) -> TrainingState:
    s = p["settings"]
    settings = Settings(fee=_int(s["fee"]), seed=_int(s["seed"]),
                        alpha=float.fromhex(s["alpha"]), half_life=float.fromhex(s["half_life"]),
                        epsilon=float.fromhex(s["epsilon"]))
    if float.fromhex(p["gamma"]) != GAMMA:
        raise CheckpointError(f"checkpoint was trained with gamma {float.fromhex(p['gamma'])}, "
                              f"this program uses {GAMMA}")
    days = _int(p["days_trained"])
    if days < 0:
        raise ValueError("days_trained is negative")

    params = settings.params
    mask = core.legal_mask(params)
    q = np.array([[float.fromhex(x) for x in row] for row in p["q"]], dtype=float)
    visits = np.array([[_int(x) for x in row] for row in p["visits"]], dtype=float)
    if q.shape != mask.shape or visits.shape != mask.shape:
        raise ValueError(f"q and visits must have shape {mask.shape}")
    if not (np.all(np.isfinite(q[mask])) and np.all(np.isneginf(q[~mask]))):
        raise ValueError("q must be finite on legal orders and -inf on the others")
    if (visits < 0).any() or visits[~mask].any() or visits.sum() != days:
        raise ValueError("visit counts do not add up to days_trained")

    state = _int(p["state"])
    env = core.InventoryEnv(params)
    env.set_state(p["env"])
    env_state = env.get_state()
    if env_state["rng"] is None or env_state["stock"] != state:
        raise ValueError("shop state does not match the saved stock")
    if env_state["day"] >= params.horizon or env_state["day"] != days % params.horizon:
        raise ValueError("day in the episode does not match days_trained")

    agent_rng = np.random.default_rng(0)
    rng_state = p["agent_rng"]
    if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
        raise ValueError("agent generator state is not a PCG64 state")
    agent_rng.bit_generator.state = rng_state
    return TrainingState(settings, days, q, visits, state, env, agent_rng)
