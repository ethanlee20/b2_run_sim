# b2_run_sim

Run reproducible Belle II (`basf2`) Monte Carlo parameter-scan campaigns on IBM Spectrum LSF (or locally for smoke tests) from a single YAML file.

Built for both physicists and LLM agents: every CLI command prints pure JSON on `stdout` (progress goes to `stderr`) and exits non-zero on error. The package itself never calls an LLM.

## Install

Requires Python ≥ 3.11 on the submitter host (`PyYAML`, `typer`, `pydantic`, `numpy`). Workers only need `basf2` and shared filesystem access.

```bash
pip install -e .
pip install -e ".[parquet]" # optional: export ROOT outputs to Parquet
pip install -e ".[dev]"     # adds pytest, flake8, and parquet deps
```

## Quickstart

Using the bundled example in [`examples/btokstll/`](examples/btokstll/):

```bash
cd examples/btokstll

b2-run-sim validate campaign_train.yaml
b2-run-sim plan campaign_train.yaml
b2-run-sim setup campaign_train.yaml              # add --exist-ok to reuse an identical run dir

b2-run-sim submit campaign_train.yaml             # dry-run by default
b2-run-sim submit campaign_train.yaml --limit 1 --no-dry-run --yes   # 1-job smoke test
b2-run-sim submit campaign_train.yaml --no-dry-run --yes             # submit remaining jobs

b2-run-sim poll --campaign campaign_train.yaml    # or --run-dir <dir>; --no-bjobs skips LSF query
b2-run-sim report --campaign campaign_train.yaml --tail 20           # failed jobs + log tails
b2-run-sim submit campaign_train.yaml --failed --no-dry-run --yes    # retry failed jobs
b2-run-sim export --campaign campaign_train.yaml                     # ROOT -> Parquet (optional extra)
```

Pass `--backend local` to `submit` to run wrappers synchronously via `bash` without LSF, and `--quiet` to suppress per-job `stderr` lines.

## Campaign YAML

Paths are resolved relative to the YAML file. Unknown keys are rejected.

```yaml
split: train                 # single directory name under parent_dir
parent_dir: data
sim_steer: steer_sim.py
recon_steer: steer_recon.py
template_dec: dec.dec

total_num_events: 1000       # must divide evenly by num_trials * num_subtrials_per_trial
num_trials: 5
num_subtrials_per_trial: 1

sampling_type: grid          # "grid", "random", or "ccd" (weighted face-centered CCD)
seed: 42                     # required for "random" and weighted "ccd"; optional for "grid"
parameter_bounds:
  dC_7: [0, 0]               # [left, right] with left <= right
  dC_9: [-2, 1]
  dC_10: [0, 0]
parameter_grid_counts:       # required for "grid" (product == num_trials); omit otherwise
  dC_7: 1
  dC_9: 5
  dC_10: 1
# ccd:                       # optional for "ccd" (defaults shown); omit otherwise
#   corner_weight: 1         # trials per factorial corner (+-1, ..., +-1)
#   face_weight: 4           # trials per axial face center (+-1 on one varying axis)
#   center_weight: 8         # trials at the midpoint of all varying axes
#   half_fraction: false     # true uses 2^(d-1) Resolution V+ corners (requires d >= 5)

# Optional (defaults shown)
queue: l
keep_sim: false              # delete sim_<i>.root after recon succeeds
max_jobs: 500                # null disables
max_retries: null            # skip failed jobs once retries >= max_retries
```

`setup` freezes a resolved `campaign.yaml` (with absolute paths and SHA-256 hashes of `template_dec`, `sim_steer`, and `recon_steer`) inside `<parent_dir>/<split>/`. Re-running `setup --exist-ok` fails if the config or hashed files changed.

## Steering & Decay Contract

Decay templates use `{parameter_name}` placeholders matching `parameter_bounds` one-to-one. Generated wrappers run:

```bash
basf2 <sim_steer> <decay_file> <sim_output> <num_events>
basf2 <recon_steer> <sim_output> <recon_output>
```

When `seed` is set, wrappers export `B2_RUN_SIM_SEED`, a positive 31-bit integer in `[1, 2^31 - 1]` deterministically derived via SHA-256 of `(seed, split, trial, subtrial)` (so consecutive split seeds or identical seeds across different splits never collide). Random parameter sampling likewise hashes `(seed, split)`. See [`examples/btokstll/steer_sim.py`](examples/btokstll/steer_sim.py).

## Outputs & Job States

`setup` creates `<parent_dir>/<split>/` containing `campaign.yaml`, `parameters.csv`, `status.json`, and `<trial>/` subdirectories (`decay.dec`, `metadata.json`, `job_<i>.sh`, `log_<i>.log`, `recon_<i>.root`).

Jobs transition through `ready` → `submitted` → `running` → `complete` | `failed`:

- **`complete`:** wrapper exited `0` and `recon_<i>.root` is non-empty.
- **`failed`:** non-zero exit, exit `0` without output, LSF `EXIT`/`ZOMBI`, or an LSF job missing from `bjobs` without an exit code.
- **JSON responses:** every command returns `{"ok": true|false, ...}` (`"issues": [...]` on error). `poll` and `report` include `status` (`state`, `trials`, and `jobs` counts per state); `report` also includes `failed_jobs` with `error`, `retries`, `log_path`, and `log_tail`.
- **Parquet export (`[parquet]` extra):** `b2-run-sim export` converts each completed `recon_<i>.root` file's data `TTree`s (skipping `persistent` by default; filter with `--tree`) into `<out_dir>/<tree>/trial_<t>/subtrial_<i>.parquet` (default `<out_dir>` = `<run_dir>/parquet`), adding `trial_num`, `subtrial`, and parameter columns and casting `float64` → `float32` (`--no-float32` keeps `float64`). Filter ROOT branches before reading with repeatable or comma-separated `--column`/`-c` names or globs (metadata/parameter columns are always included), choose `--compression` (`snappy`, `zstd`, `gzip`, `none`), and pass `--merge` to stream all trials into a single `<out_dir>/<tree>.parquet` per tree. Load partitioned outputs with `pd.read_parquet("<out_dir>/<tree>")` (`--allow-incomplete`, `--overwrite`).

## Restricted SSH AI Gate

To allow an AI agent to run autonomous MC campaigns over SSH without shell access, arbitrary code execution, or access outside a dedicated work directory, use the built-in forced-command gate (`b2-run-sim gate`). See [`docs/ai_gate.md`](docs/ai_gate.md).

## Python API

```python
from b2_run_sim import (
    validate,
    plan,
    setup,
    submit,
    poll,
    report,
    export,
    retry_failed,
)

validate("campaign_train.yaml")
run_dir = setup("campaign_train.yaml", exist_ok=True)["run_dir"]
submit("campaign_train.yaml", dry_run=False, yes=True, limit=1)
poll(run_dir)
report(run_dir, log_tail_lines=20)
export(run_dir)
```

## Development

```bash
pytest -v
flake8 src tests
```

Modules under `src/b2_run_sim/`: `model.py` (Pydantic schemas & I/O), `runner.py` (wrappers, LSF/local submission, `bjobs` polling), `export.py` (optional ROOT → Parquet export), `api.py` (campaign workflow), `cli.py` (Typer JSON CLI).
