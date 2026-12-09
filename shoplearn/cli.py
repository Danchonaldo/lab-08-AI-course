"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every error the user can cause (a bad argument, a missing or damaged checkpoint, a resume with
other settings) ends the program with a non-zero exit code and one short line on standard
error, never a traceback, and never writes ``--out``. Exit codes: 2 for an argument that
``argparse`` rejects, 1 for every other error, 130 when interrupted with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from typing import Any

import lab08_core as core
from shoplearn import __version__, checkpoint, trainer
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

PROG = "python -m shoplearn"


class UsageError(Exception):
    """A request that is well-formed but cannot be carried out (e.g. a settings mismatch)."""


# --- argument types: each raises ArgumentTypeError, which argparse turns into a usage error ---

def _integer(text: str) -> int:
    try:
        return int(text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None


def non_negative_int(text: str) -> int:
    value = _integer(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be an integer >= 0, got {value}")
    return value


def positive_int(text: str) -> int:
    value = _integer(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {value}")
    return value


def at_least_two(text: str) -> int:
    value = _integer(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {value}")
    return value


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("must be a number, got nan")
    return value


def alpha_value(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_value(text: str) -> float:
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_value(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Q-learning for the Lab 07 shop, with checkpoints.")
    parser.add_argument("--version", action="version", version=f"shoplearn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{train,evaluate,compare}")

    t = sub.add_parser("train", help="train (or resume training) and write a checkpoint")
    t.add_argument("--fee", type=non_negative_int, required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    t.add_argument("--days", type=positive_int, required=True,
                   help="days to train in this run, integer >= 1")
    t.add_argument("--seed", type=non_negative_int, required=True, help="seed, integer >= 0")
    t.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    t.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    t.add_argument("--alpha", type=alpha_value,
                   help=f"first step size in (0, 1] (default {trainer.DEFAULT_ALPHA})")
    t.add_argument("--half-life", type=half_life_value, dest="half_life",
                   help=f"step-size half-life in visits, > 0 or inf "
                        f"(default {trainer.DEFAULT_HALF_LIFE:g})")
    t.add_argument("--epsilon", type=epsilon_value,
                   help=f"exploration in [0, 1] (default {trainer.DEFAULT_EPSILON})")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (JSON)")
    e.add_argument("file", metavar="FILE", help="checkpoint to evaluate")

    c = sub.add_parser("compare", help="run the three routes of Lab 07 (JSON)")
    c.add_argument("--fee", type=non_negative_int, required=True, help="delivery fee >= 0")
    c.add_argument("--days", type=positive_int, required=True,
                   help="days of Q-learning per seed, >= 1")
    c.add_argument("--n-seeds", type=at_least_two, required=True, dest="n_seeds",
                   help="seeds 0 .. K-1, K >= 2")
    return parser


# --- commands ---

def _json_number(x: float) -> float | str:
    """Strict JSON has no infinity; write it as the string the command line accepts."""
    return x if math.isfinite(x) else ("inf" if x > 0 else "-inf")


def _resolve_settings(args: argparse.Namespace) -> tuple[trainer.TrainingState, str]:
    """The state to train from: a fresh one, or the checkpoint after checking its settings."""
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume is None:
        settings = trainer.Settings(
            fee=args.fee, seed=args.seed,
            **{k: v for k, v in given.items() if v is not None})
        return trainer.start(settings), "new"
    ts = checkpoint.load(args.resume)
    saved = ts.settings
    mismatches = []
    for name, value in [("fee", args.fee), ("seed", args.seed), *given.items()]:
        if value is not None and value != getattr(saved, name):
            flag = "--" + name.replace("_", "-")
            mismatches.append(f"{flag} {value:g} but the checkpoint has {getattr(saved, name):g}")
    if mismatches:
        raise UsageError(f"resume settings do not match {args.resume}: " + "; ".join(mismatches))
    return ts, "resumed"


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    ts, how = _resolve_settings(args)
    before = ts.days_trained
    trainer.train(ts, args.days)
    try:
        checkpoint.save(ts, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write checkpoint {args.out}: {exc.strerror or exc}") from None
    return {"run": how, "out": os.fspath(args.out), "days_this_run": args.days,
            "days_before": before, "days_trained": ts.days_trained,
            "q_sha256": trainer.q_sha256(ts.q)}


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    report = trainer.evaluate(checkpoint.load(args.file))
    report["half_life"] = _json_number(report["half_life"])
    return report


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    params = core.ShopParams(order_fixed_cost=args.fee)
    cmp = core.compare_strategies(params, trainer.GAMMA, backup=bellman_backup,
                                  choose_action=epsilon_greedy, update=q_update,
                                  q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = []
    for row in cmp.rows():
        row = dict(row)
        row.pop("seconds_per_run")  # wall-clock time: the only number that differs run to run
        routes.append(row)
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "gamma": trainer.GAMMA, "optimum": cmp.optimum, "routes": routes}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = build_parser().parse_args(argv)  # exits with code 2 and a usage line on bad input
    try:
        result = COMMANDS[args.command](args)
    except (checkpoint.CheckpointError, UsageError, ValueError) as exc:
        print(f"{PROG} {args.command}: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{PROG} {args.command}: interrupted; nothing was written", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - last resort: a message, not a traceback
        if os.environ.get("SHOPLEARN_DEBUG"):
            raise
        print(f"{PROG} {args.command}: unexpected error: {type(exc).__name__}: {exc} "
              f"(set SHOPLEARN_DEBUG=1 for a traceback)", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0
