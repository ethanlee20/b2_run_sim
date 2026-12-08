# b2_run_sim

Deterministic helper for running Belle II (`basf2`) Monte Carlo parameter-scan campaigns on IBM Spectrum LSF (or locally for smoke tests).

Designed to be driven by humans or LLM agents through a small JSON CLI and Python API. The package does **not** call an LLM.

- **Submitter dependencies:** `PyYAML`, `typer`, `pydantic`, `numpy` (Python ≥ 3.11)
- **Worker dependencies:** `basf2` + shared filesystem only

## Installation

```bash
pip install -e .
# With test/lint tools:
pip install -e ".[dev]"
```

## Quickstart

```bash
b2-run-sim validate campaign.yaml
b2-run-sim plan campaign.yaml
b2-run-sim setup campaign.yaml

# Dry-run (default) — prints planned commands to stderr and JSON to stdout
b2-run-sim submit campaign.yaml

# Submit a 1-job canary before launching the full campaign
b2-run-sim submit campaign.yaml --limit 1 --no-dry-run --yes
b2-run-sim submit campaign.yaml --no-dry-run --yes

# Monitor progress (queries bjobs when available; disable with --no-bjobs)
b2-run-sim poll --campaign campaign.yaml
b2-run-sim report --campaign campaign.yaml --tail 20

# Retry only failed jobs
b2-run-sim submit campaign.yaml --failed --no-dry-run --yes
```

Every CLI command emits pure JSON on `stdout` (per-job progress lines go to `stderr`) and exits non-zero on failure.

## Campaign YAML

A single Pydantic `Campaign` model serves as both the input configuration and the resolved provenance snapshot saved inside the run directory. See [examples/btokstll/](examples/btokstll/) for complete examples.

```yaml
split: train
parent_dir: data
sim_steer: steer_sim.py
recon_steer: steer_recon.py
template_dec: dec.dec

total_num_events: 1000
num_trials: 5
num_subtrials_per_trial: 1
sampling_type: grid # "grid" or "random"
seed: 42 # required for "random"; seeds per-job B2_RUN_SIM_SEED

parameter_bounds:
  dC_7: [0, 0]
  dC_9: [-2, 1]
  dC_10: [0, 0]
parameter_grid_counts: # required for "grid", omitted for "random"
  dC_7: 1
  dC_9: 5
  dC_10: 1

# Optional execution, guardrails, and provenance fields
queue: l
keep_sim: false
max_jobs: 500
max_retries: 3
basf2_release: null
globaltag: null
background_overlay: null
```

`setup --exist-ok` reuses an existing run directory only when the campaign identity — including SHA-256 hashes of `template_dec`, `sim_steer`, and `recon_steer` — matches exactly.

## Steering contract

Generated bash wrappers invoke `basf2` with positional arguments:

```bash
basf2 <sim_steer> <decay_file> <sim_output> <num_events>
basf2 <recon_steer> <sim_output> <recon_output>
```

- Decay templates use `{parameter_name}` placeholders matching `parameter_bounds`.
- Wrappers export `B2_RUN_SIM_SEED` (when `seed` is set) plus `B2_RUN_SIM_RELEASE`, `B2_RUN_SIM_GLOBALTAG`, and `B2_RUN_SIM_BG_OVERLAY` when configured.

## Run directory layout

```text
<parent_dir>/<split>/
├── campaign.yaml      # resolved absolute paths + SHA-256 provenance
├── template.dec       # copy of input decay template
├── parameters.csv     # trial_num, num_events, and sampled parameters
├── status.json        # aggregate run status and trial/job state counts
└── <trial_num>/
    ├── decay.dec      # formatted decay file for this trial
    ├── metadata.json  # per-subtrial job ledger (job_id, state, retries, error)
    ├── job_<i>.sh     # generated wrapper script
    ├── started_<i>.txt
    ├── exit_<i>.txt   # atomically written wrapper exit code
    ├── log_<i>.log    # combined basf2 stdout/stderr (with attempt headers)
    ├── log_<i>.lsf.out
    └── recon_<i>.root # expected reconstruction output (sim_<i>.root kept if keep_sim)
```

## Job lifecycle

Each subtrial moves through `ready` → `submitted` → `running` → `complete` | `failed`:

- **`complete`** requires `exit_<i>.txt == 0` **and** a non-empty `recon_<i>.root`.
- **`failed`** triggers on non-zero exit code, exit `0` without output, LSF `EXIT`/`ZOMBI`, or an LSF job vanishing from `bjobs` without writing an exit code (e.g. OOM / walltime `SIGKILL`).
- **`poll` / `report`** batch a single `bjobs -noheader` call for active numeric job IDs and fall back cleanly to `started_<i>.txt` when `bjobs` is unavailable (or with `--no-bjobs`).
- **`--backend local`** executes wrappers synchronously with `bash` for local smoke testing.

## Python API

```python
from b2_run_sim import validate, plan, setup, submit, poll, report, retry_failed

validate("campaign.yaml")
setup("campaign.yaml", exist_ok=True)
submit("campaign.yaml", dry_run=True)
poll("data/train")
report("data/train", log_tail_lines=20)
```

## Package layout

```text
src/b2_run_sim/
├── model.py   # Pydantic models, validation, paths, atomic I/O
├── runner.py  # wrapper generation, LSF/local execution, bjobs polling
├── api.py     # validate / plan / setup / submit / poll / report
└── cli.py     # Typer CLI (JSON stdout)
```
