# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed | Saved | They define the run; a resume must check them against `--fee` / `--seed`, and `evaluate` reports them. |
| α, half-life, ε | Saved (as `float.hex`) | A resume without these flags must use the same values, and a resume with them must be checked. `inf` must survive, which a JSON number cannot. |
| γ = 0.95 | Saved, and checked on load | It is a constant of the program; saving it makes a checkpoint from a build with another γ fail loudly instead of continuing wrongly. |
| Days trained over all sessions | Saved | `evaluate` must report it; it is also cross-checked against the visit counts and the day in the episode. |
| Table Q (11 × 11, `-inf` on illegal orders) | Saved (as `float.hex`) | It is what was learned; it cannot be recomputed without replaying every day. Hex floats round-trip every bit. |
| Visit counts per (stock, order) | Saved | The step size of the next update of a pair is α / (1 + visits / half-life). Without them the next day's update would differ. |
| Stock on the shelf next morning | Saved | The next action is chosen in that state. |
| Shop: day within the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state()`) | The episode reset happens after day 100 of the episode, and the demand of the next day comes from that exact generator state. |
| Agent's exploration generator state | Saved (`bit_generator.state`) | The next ε-draw and random order come from it. Reseeding it would change every later choice. |
| Legal-order mask, shop parameters | Recomputed | They follow from the fee via `ShopParams(order_fixed_cost=fee)`. |
| Score, optimum, regret, greedy policy, `q_sha256` | Recomputed by `evaluate` | They are functions of Q and the fee; value iteration takes milliseconds, and storing them would allow them to disagree with the table. |
| Format name, format version, SHA-256 of the payload | Saved | To refuse files that are not checkpoints, are of a version I do not read, or were damaged. |

**Why not save only fee, seed and days, and replay?** Because the program is deterministic, replaying
would give the same table, but:

- **Cost grows with the history.** Training 1 000 000 days took 17.47 s on the
  development machine; resuming that checkpoint for one more day took 0.13 s (about the same as a
  fresh 1-day run, 0.11 s), and the checkpoint is 4 758 bytes whatever the number of days. With
  replay, every resume would pay for all earlier days again, so a long training in many short
  sessions would cost quadratically.
- **Replay is fragile.** It reproduces the table only if *everything* that produced it is
  unchanged: my three functions, `lab08_core.py`, numpy's generator streams and its floating-point
  results, and every setting. Fixing a bug in `q_update` or upgrading numpy would silently turn an
  old "checkpoint" into a different table. A saved table stays the table that was learned.
- **It is not what was asked.** The assignment says the program must remember, not recompute.

## 2. Tools and storage

- **Checkpoint format — one JSON file** (format name, version, SHA-256 of the payload, payload;
  floats as `float.hex`). *Alternative considered:* `numpy.savez` (`.npz`) for Q and the visit
  counts plus a JSON side file for the rest. *Why JSON:* `get_state()` of both generators is already a
  dict of ints that `json` writes directly; one file means one atomic rename (temporary file in the
  same folder, `fsync`, `os.replace`), so a crash never leaves half a checkpoint; it is readable in
  a text editor; and it needs no extra dependency. Pickle was rejected outright: loading a pickle
  can run arbitrary code, and a damaged pickle gives obscure errors. The checksum turns a truncated
  or hand-edited file into a clear "damaged" message instead of a silently different table.
- **Command line library — `argparse`** (standard library). *Alternative:* Typer / Click. *Why:*
  no extra pinned dependency, and its `type=` hooks reject out-of-range values (`--alpha 0`,
  `--half-life nan`, `--days 0`) with a usage message and exit code 2 and no traceback, which is
  exactly the required behaviour.
- **Test tool — pytest** (pinned 9.2.0). *Alternative:* `unittest`. *Why:* `parametrize` lets one
  test cover many splits A + B and many bad arguments, `tmp_path` gives every test its own folder
  for checkpoints, and `monkeypatch` let me count `q_update` calls to prove a resume does not replay.
  The CLI tests run the program as a real subprocess (`python -m shoplearn`), the way the marking
  script will.
- **Dependency pinning — uv** (`pyproject.toml` + committed `uv.lock`, `.python-version` = 3.12),
  plus a `requirements.txt` with exact `==` versions exported from the lock (and `-e .`).
  *Alternative:* only a hand-written `requirements.txt` with `pip`. *Why:* the lock file pins every
  transitive package with hashes and uv installs Python 3.12 itself; the exported requirements file
  keeps the plain-pip route working for anyone without uv. CI checks both routes.
- **CI — GitHub Actions** (`.github/workflows/tests.yml`). *Alternative:* GitLab CI or a local
  pre-commit hook. *Why:* the repository lives on GitHub, Actions is free for public repositories,
  and a matrix runs the tests on Linux, macOS and Windows with `uv sync --locked`, smoke-runs the
  README commands, and runs the tests once more after `pip install -r requirements.txt`.

## 3. Failure behaviour

All failures: one line on standard error starting with `python -m shoplearn <command>: error:`,
non-zero exit code, no traceback, `--out` not written (it is written only after training succeeds,
and atomically).

| Failure | What the program does | Which test covers it |
|---|---|---|
| Required argument missing (`--fee`, `--days`, `--seed`, `--out`, `--n-seeds`, no command) | argparse usage line, exit 2 | `test_cli.py::test_bad_train_argument`, `test_missing_out`, `test_bad_compare_argument`, `test_no_command_and_unknown_command` |
| Argument out of range or not a number (`--fee -1`, `--fee 1.5`, `--days 0`, `--alpha 0` / `1.01`, `--half-life 0` / `-inf` / `nan`, `--epsilon 2`, `--n-seeds 1`) | Names the argument and the allowed range, exit 2 | `test_cli.py::test_bad_train_argument`, `test_bad_compare_argument`; `test_trainer.py::test_settings_reject_values_outside_the_allowed_range` |
| Checkpoint missing | "checkpoint not found: …", exit 1 | `test_cli.py::test_missing_checkpoint`; `test_checkpoint.py::test_missing_file` |
| Checkpoint truncated, empty, or not JSON | "… is damaged (not valid JSON; truncated or overwritten?)", exit 1 | `test_cli.py::test_evaluate_bad_checkpoint`, `test_resume_from_bad_checkpoint_writes_nothing`; `test_checkpoint.py::test_truncated_file`, `test_binary_garbage` |
| Checkpoint edited (a number changed) | "… is damaged (checksum does not match its contents)", exit 1 | `test_cli.py::test_evaluate_bad_checkpoint[edited]`; `test_checkpoint.py::test_altered_number_fails_checksum` |
| Checkpoint edited and checksum recomputed, contents inconsistent | Contents are checked (shape, `-inf` pattern, visits add up to days, day in episode, stock) → "damaged", exit 1 | `test_checkpoint.py::test_inconsistent_payload_with_valid_checksum_is_rejected` |
| Format version I do not read | "has format version 99; this program reads version 1 only", exit 1 | `test_cli.py::test_evaluate_bad_checkpoint[version]`; `test_checkpoint.py::test_unknown_format_version` |
| Some other JSON file | "is not a shoplearn checkpoint", exit 1 | `test_checkpoint.py::test_other_json_is_not_a_checkpoint` |
| Resume with another fee, seed, α, half-life or ε | Lists each mismatch ("--fee 100 but the checkpoint has 200"), exit 1, both files untouched | `test_cli.py::test_resume_with_other_settings`, `test_resume_needs_fee_and_seed` |
| `--out` cannot be written (folder missing, no permission) | "cannot write checkpoint …", exit 1 | `test_cli.py::test_unwritable_out` |
| Ctrl-C during training | "interrupted; nothing was written", exit 130; the old checkpoint is intact | not automated (the atomic write is covered by `test_save_leaves_no_temporary_files`) |
| Any unexpected exception | One-line message, exit 1; `SHOPLEARN_DEBUG=1` shows the traceback | not automated |

**A failure the program does not handle: a different numpy version.** A checkpoint holds the raw
state of numpy's PCG64 generators and continues them with `rng.random()` / `rng.choice()`. If the
checkpoint is resumed under another numpy whose `choice` or float rounding differs, the
continuation silently diverges from a one-go run on the old version, and nothing reports it. The
pins prevent this inside this repository, but a checkpoint copied to another environment is not
protected. Handling it would take saving `numpy.__version__` (and the platform) in the payload and,
on resume, refusing — or requiring an explicit `--allow-other-numpy` — when they differ. Two
processes writing the same `--out` at once are not handled either (the last rename wins); that
would need a lock file.

## 4. AI-use declaration

I used **Claude (Anthropic, model Claude Opus 5.5)**, as a coding agent with access to my GitHub
account through the browser, and the use was substantial:

- **Code.** Claude wrote `shoplearn/trainer.py`, `shoplearn/checkpoint.py`, `shoplearn/cli.py`,
  `shoplearn/__main__.py`, `shoplearn/__init__.py`, all tests in `tests/`, the CI workflow,
  `pyproject.toml`, `uv.lock` (generated by `uv lock`), `requirements.txt` (exported by
  `uv export`) and the `.gitignore` additions. `shoplearn/learners.py` contains my three Lab 07
  functions copied unchanged from my Lab 07 notebook (those were also written with Claude, as
  declared in Lab 07's `JUSTIFICATION.md`), with docstrings and type hints added.
- **Documents.** Claude drafted `README.md` and this `DESIGN.md`. Every number in them (scores,
  regret, `q_sha256`, 17.47 s / 0.13 s / 0.11 s, 4 758 bytes) was printed by this program on the
  development machine.
- **Repository.** Claude created the repository from the template and made the commits; the
  history follows the order in which the parts were built and tested.
- **`lab08_core.py`** is the supplied file, unchanged (`tests/test_supplied_core.py` checks it).

I have read all of the code and both documents and am responsible for them; I can explain why the
split into `start()` / `train()` reproduces `run_q_learning` exactly, what the checkpoint stores and
why, and how each failure in §3 is detected.
