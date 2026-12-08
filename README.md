# b2_run_sim

Run reproducible Belle II (`basf2`) Monte Carlo parameter-scan campaigns on IBM Spectrum LSF — or locally for smoke testing — from a single YAML file.

`b2_run_sim` turns a decay template, a pair of `basf2` steering scripts, and a parameter space (e.g. Wilson coefficients $\Delta C_7, \Delta C_9, \Delta C_{10}$) into an organized run directory, per-job bash wrappers, an LSF submission batch, and a resumable job ledger. Every CLI command emits pure JSON on `stdout` so it can be driven reliably by either a physicist or an autonomous agent. The package itself never calls an LLM.

---

## Core Concepts

A **campaign** scans a parameter space over `num_trials` points and splits each trial into `num_subtrials_per_trial` parallel batch jobs:

- **Sampling:** Either a Cartesian `grid` (`np.linspace` + `meshgrid`) or seeded uniform `random` sampling (`np.random.default_rng(seed)`).
- **Deterministic seeding:** When `seed` is set, job `(trial, subtrial)` receives `B2_RUN_SIM_SEED = seed + trial * num_subtrials_per_trial + subtrial`.
- **Provenance snapshot:** `setup` resolves relative paths to absolute paths, hashes `template_dec`, `sim_steer`, and `recon_steer` (SHA-256), and writes a frozen `campaign.yaml` inside the run directory. Re-running `setup --exist-ok` succeeds only if the campaign identity and file hashes still match.
- **Safe by default:** `submit` runs in dry-run mode unless both `--no-dry-run` and `--yes` are passed, supports `--limit N` canary runs, and enforces `max_jobs` and `max_retries`.

---

## Installation

Requires **Python ≥ 3.11** on the submitter host (`PyYAML`, `typer`, `pydantic`, `numpy`). Worker nodes only need `basf2` and access to the shared filesystem.

```bash
pip install -e .

# Include pytest and flake8 for development
pip install -e ".[dev]"
```

---

## Walkthrough

Using the bundled $B^0 \to K^{*0} \mu^+ \mu^-$ example in [`examples/btokstll/`](examples/btokstll/):

```bash
cd examples/btokstll

# 1. Validate schema, sizing, files, and decay-template placeholders
b2-run-sim validate campaign_train.yaml

# 2. Inspect computed event counts, paths, and steering contract (no side effects)
b2-run-sim plan campaign_train.yaml

# 3. Create the run directory, sampled parameters.csv, trial decay.dec files, and ledger
b2-run-sim setup campaign_train.yaml

# 4. Preview planned bsub commands (dry-run is the default)
b2-run-sim submit campaign_train.yaml

# 5. Submit a single canary job first, then submit the remaining jobs
b2-run-sim submit campaign_train.yaml --limit 1 --no-dry-run --yes
b2-run-sim submit campaign_train.yaml --no-dry-run --yes

# 6. Poll LSF (bjobs) + disk markers to refresh status.json
b2-run-sim poll --campaign campaign_train.yaml

# 7. Inspect failed jobs together with trailing log lines
b2-run-sim report --campaign campaign_train.yaml --tail 30

# 8. Re-queue only failed jobs
b2-run-sim submit campaign_train.yaml --failed --no-dry-run --yes
```

### Example `poll` output

Every command prints valid JSON to `stdout`, writes optional per-job progress lines to `stderr`, and exits `0` when `"ok": true` or `1` on any validation, I/O, or submission error:

```json
{
  "ok": true,
  "status": {
    "jobs": {
      "complete": 3,
      "failed": 1,
      "ready": 0,
      "running": 1,
      "submitted": 0,
      "total": 5
    },
    "message": "one or more trials failed",
    "run_dir": "/path/to/examples/btokstll/data/train",
    "state": "failed",
    "trials": {
      "complete": 3,
      "failed": 1,
      "ready": 0,
      "running": 1,
      "submitted": 0,
      "total": 5
    }
  }
}
```

---

## CLI Reference

| Command | Description | Key options |
| --- | --- | --- |
| `b2-run-sim validate <yaml>` | Validate YAML schema, divisibility, files, and `{param}` placeholders | — |
| `b2-run-sim plan <yaml>` | Print full campaign plan with resolved paths (no side effects) | — |
| `b2-run-sim setup <yaml>` | Create run directory, `parameters.csv`, `decay.dec`, and initial ledger | `--exist-ok / --no-exist-ok` |
| `b2-run-sim submit <yaml>` | Generate wrappers and submit `ready`/`failed` jobs | `--dry-run / --no-dry-run`, `--yes`, `--failed`, `--backend lsf\|local`, `--limit N`, `--quiet` |
| `b2-run-sim poll` | Refresh trial ledgers and `status.json` | `--run-dir DIR` or `--campaign YAML`, `--bjobs / --no-bjobs` |
| `b2-run-sim report` | Refresh status and list failed jobs with log tails | `--run-dir DIR` or `--campaign YAML`, `--tail N`, `--bjobs / --no-bjobs` |

Use `b2-run-sim --version` or `b2-run-sim <command> --help` for full details.

---

## Campaign YAML

Relative paths (`parent_dir`, `sim_steer`, `recon_steer`, `template_dec`) are resolved relative to the YAML file's directory. Unknown keys are rejected.

```yaml
# Identity & input files
split: train                 # single directory name under parent_dir
parent_dir: data
sim_steer: steer_sim.py
recon_steer: steer_recon.py
template_dec: dec.dec

# Sizing (total_num_events must be divisible by num_trials * num_subtrials_per_trial)
total_num_events: 1000
num_trials: 5
num_subtrials_per_trial: 1

# Parameter sampling
sampling_type: grid          # "grid" or "random"
seed: 42                     # required for "random"; optional for "grid"
parameter_bounds:
  dC_7: [0, 0]               # [left, right] with left <= right
  dC_9: [-2, 1]
  dC_10: [0, 0]
parameter_grid_counts:       # required for "grid" (product == num_trials); omit for "random"
  dC_7: 1
  dC_9: 5
  dC_10: 1

# Optional execution, guardrails, and provenance
queue: l                     # LSF queue name (default: "l")
keep_sim: false              # keep sim_<i>.root after recon succeeds (default: false)
max_jobs: 500                # fail validation/submit if exceeded; null disables (default: 500)
max_retries: 3               # skip failed jobs once retries >= max_retries (default: null)
basf2_release: null          # exported as B2_RUN_SIM_RELEASE when set
globaltag: null              # exported as B2_RUN_SIM_GLOBALTAG when set
background_overlay: null     # exported as B2_RUN_SIM_BG_OVERLAY when set
```

---

## Steering & Decay Template Contract

### Decay template

Placeholders use `{parameter_name}` syntax and must match `parameter_bounds` one-to-one:

```text
Decay MyB0
1.000 MyK*0 mu+ mu- BTOSLLNPR 0 0 {dC_7} 0 1 {dC_9} 0 2 {dC_10} 0;
Enddecay
```

Other braces in comments (e.g. `{1}`) are left untouched.

### Steering scripts

Each generated `job_<i>.sh` runs two `basf2` commands in sequence, appending combined stdout/stderr to `log_<i>.log`:

```bash
basf2 <sim_steer> <decay_file> <sim_output> <num_events>
basf2 <recon_steer> <sim_output> <recon_output>
```

If `keep_sim` is `false`, `<sim_output>` is deleted after reconstruction succeeds.

### Exported environment variables

When configured on the campaign, wrappers export:

| Variable | Source field |
| --- | --- |
| `B2_RUN_SIM_SEED` | `seed + trial_num * num_subtrials_per_trial + subtrial` |
| `B2_RUN_SIM_RELEASE` | `basf2_release` |
| `B2_RUN_SIM_GLOBALTAG` | `globaltag` |
| `B2_RUN_SIM_BG_OVERLAY` | `background_overlay` |

See [`examples/btokstll/steer_sim.py`](examples/btokstll/steer_sim.py) for an example reading `B2_RUN_SIM_SEED` and `B2_RUN_SIM_GLOBALTAG`.

---

## Run Directory Layout & Job Lifecycle

```text
<parent_dir>/<split>/
├── campaign.yaml        # resolved snapshot with absolute paths and SHA-256 hashes
├── template.dec         # copy of the input decay template
├── parameters.csv       # trial_num, num_events, and sampled parameter columns
├── status.json          # aggregate run state and trial/job counts
└── <trial_num>/
    ├── decay.dec        # rendered decay file for this trial
    ├── metadata.json    # per-subtrial ledger (state, job_id, seed, retries, exit_code, error)
    ├── job_<i>.sh       # executable bash wrapper
    ├── started_<i>.txt  # UTC timestamp written when execution begins
    ├── exit_<i>.txt     # atomically written wrapper exit status
    ├── log_<i>.log      # combined basf2 stdout/stderr with attempt headers
    ├── log_<i>.lsf.out  # LSF stdout/stderr (-o)
    └── recon_<i>.root   # reconstruction output (sim_<i>.root retained if keep_sim: true)
```

### State transitions

Each subtrial transitions through `ready` → `submitted` → `running` → `complete` | `failed`:

- **`complete`:** `exit_<i>.txt` is `0` **and** `recon_<i>.root` exists and is non-empty.
- **`failed`:** Non-zero `exit_<i>.txt`, exit `0` without a non-empty `recon_<i>.root`, LSF status `EXIT`/`ZOMBI`, or an active LSF job disappearing from `bjobs` without writing an exit code (e.g. OOM or walltime `SIGKILL`).
- **LSF polling:** `poll` and `report` issue a single batched `bjobs -noheader <ids...>` query before reading disk exit codes. If `bjobs` is unavailable (or `--no-bjobs` is passed), state falls back cleanly to `started_<i>.txt` and `exit_<i>.txt`.
- **Local smoke testing:** Pass `--backend local` to `submit` to run wrappers synchronously via `bash` without LSF.

---

## Python API

```python
from b2_run_sim import validate, plan, setup, submit, poll, report, retry_failed

assert validate("campaign_train.yaml")["ok"]
info = plan("campaign_train.yaml")
run_dir = setup("campaign_train.yaml", exist_ok=True)["run_dir"]

submit("campaign_train.yaml", dry_run=True)
submit("campaign_train.yaml", dry_run=False, yes=True, limit=1)

status = poll(run_dir)
failures = report(run_dir, log_tail_lines=20)["failed_jobs"]
if failures:
    retry_failed("campaign_train.yaml", dry_run=False, yes=True)
```

---

## Development

```bash
pip install -e ".[dev]"
pytest -v
flake8 src tests
```

The package consists of four modules under `src/b2_run_sim/`:

- `model.py` — Pydantic v2 schemas, validation, path helpers, and atomic I/O
- `runner.py` — bash wrapper generation, LSF/local execution, and `bjobs` state refresh
- `api.py` — campaign workflow (`validate`, `plan`, `setup`, `submit`, `retry_failed`, `poll`, `report`)
- `cli.py` — Typer CLI enforcing JSON stdout and structured error exits
