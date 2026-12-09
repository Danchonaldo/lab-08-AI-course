# shoplearn — Lab 08

[![tests](https://github.com/Danchonaldo/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/Danchonaldo/lab-08-AI-course/actions/workflows/tests.yml)

The Q-learning shop agent of Lab 07 as a command-line program. It trains, saves everything it
learned to a checkpoint file, and in a later session continues exactly where it stopped:
training 1000 days and then 2000 more gives the same table, bit for bit, as training 3000 days in
one go, without replaying the first 1000.

Reinforcement Learning (CSS-4007), Narxoz University. Assignment text: the
[template repository](https://github.com/unreal-kz/lab-08-AI-course). Design notes: [DESIGN.md](DESIGN.md).

## Quick start (from a fresh clone)

You need **git** and **Python 3.12**. Pick one of the two installation routes; both install the
same pinned versions.

**With [uv](https://docs.astral.sh/uv/)** (recommended; uv fetches Python 3.12 itself if needed):

```bash
git clone https://github.com/Danchonaldo/lab-08-AI-course.git
cd lab-08-AI-course
uv sync                                   # installs the versions pinned in uv.lock

uv run python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.ckpt
uv run python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.ckpt --out shop.ckpt
uv run python -m shoplearn evaluate shop.ckpt
uv run pytest                             # the tests
```

**With pip** (macOS / Linux; on Windows use `.venv\Scripts\activate` instead of the `source` line):

```bash
git clone https://github.com/Danchonaldo/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt           # exact == versions, plus the package itself (-e .)

python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.ckpt
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
python -m pytest                          # the tests
```

`evaluate` prints one JSON object. On my machine the run above printed (`policy` is the order for
stock 0, 1, …, 10):

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "gamma": 0.95, "score": 5432.083278649932, "optimum": 6065.478214693592,
 "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "policy_description": "irregular",
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

`train --fee 200 --days 3000 --seed 0 --out once.ckpt` in a single session gives the same
`q_sha256`. (The real output is one line; it is wrapped here.)

## Commands

The discount factor is γ = 0.95 everywhere.

### train

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 |
| `--days` | days to train in this run | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint to write (may be the `--resume` file) | path |
| `--resume` | checkpoint to continue from | path |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

Without `--resume` the table is the one the loop of `lab08_core.run_q_learning` produces for the
same fee, seed, days and settings. With `--resume`, `--fee` and `--seed` must be given and must
match the file; `--alpha`, `--half-life` and `--epsilon` are taken from the file and, if given,
must match it. `train` prints a one-line JSON summary (days before and after, `q_sha256`).

### evaluate

```
python -m shoplearn evaluate FILE
```

One JSON object: `days_trained`, `fee`, `seed`, the learning settings, `score` (exact discounted
return of the greedy policy, ties to the smaller order), `optimum` (value iteration with
`bellman_backup`), `regret = optimum - score`, `policy` (11 integers), `policy_description` and
`q_sha256`. An infinite half-life is written as the string `"inf"` (strict JSON has no infinity).

### compare

```
python -m shoplearn compare --fee F --days N --n-seeds K
```

Runs `compare_strategies` (Q-learning gets N days, seeds 0 … K−1, K ≥ 2, default sweep) and prints
one JSON object with `fee`, `days`, `n_seeds`, `gamma`, `optimum` and one entry per route in
`routes`, with the fields of `Comparison.rows()` except `seconds_per_run`: wall-clock time is the
only number that would differ between two runs of the same command.

### Errors

A missing, truncated, edited or wrong-version checkpoint, a missing or out-of-range argument, a
resume whose settings do not match, or an `--out` that cannot be written: the program prints one
line on standard error, exits with a non-zero code (2 for argument errors, 1 for the others), shows
no traceback and does not write `--out`.

## Repository layout

```
lab08_core.py          the supplied shop and harness (unchanged; a test checks its SHA-256)
shoplearn/
  learners.py          my three Lab 07 functions: bellman_backup, epsilon_greedy, q_update
  trainer.py           Settings, TrainingState, start(), train(), evaluate()
  checkpoint.py        save / load the TrainingState as versioned, checksummed JSON
  cli.py, __main__.py  the command line
tests/                 pytest: learners, trainer, checkpoint, command line, supplied file
.github/workflows/     CI: tests on every push (uv on Linux/macOS/Windows, and pip)
pyproject.toml, uv.lock, requirements.txt, .python-version   pinned dependencies
DESIGN.md              design notes and AI-use declaration
```

Checkpoints are outputs, not source: `*.ckpt`, `*.ckpt.json` and `checkpoints/` are in
`.gitignore`, which is why the examples write `shop.ckpt` (the file inside is JSON; the name is
free).
