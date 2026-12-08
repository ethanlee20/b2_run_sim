# b2_run_sim

Deterministic helper for Belle II (`basf2`) Monte Carlo campaigns on IBM Spectrum LSF.

The package is meant to be driven by humans or LLM agents: it validates a campaign config, lays out run directories, submits jobs, and reports structured JSON status. It does **not** call an LLM itself.

Install (submitter Python; workers only need `basf2` + shared files):

```bash
pip install b2-run-sim
# or from a checkout:
pip install -e .
```

## Campaign workflow

```bash
b2-run-sim validate campaign.yaml
b2-run-sim plan campaign.yaml
b2-run-sim setup campaign.yaml
b2-run-sim submit campaign.yaml                 # dry-run (default)
b2-run-sim submit campaign.yaml --no-dry-run --yes
b2-run-sim poll --campaign campaign.yaml
b2-run-sim report --campaign campaign.yaml
b2-run-sim retry-failed campaign.yaml --no-dry-run --yes
```

Every command prints JSON suitable for agents (and uses non-zero exit codes on failure).

## Campaign YAML

See `examples/btokstll/campaign_train.yaml`. Important fields:

- `parameter_bounds` + `sampling_type` (`grid` or `random`)
- `seed` (required for random sampling; also seeds per-subtrial job metadata)
- `max_jobs`, `keep_sim`, `queue`
- optional provenance: `basf2_release`, `globaltag`, `background_overlay`

## Steering contract

Simulation and reconstruction steers still take positional arguments (so existing `basf2` scripts keep working):

```
basf2 sim_steer.py <decay> <output> <n_events>
basf2 recon_steer.py <sim_file> <output>
```

Decay templates use `{parameter_name}` placeholders.

Each LSF job runs a generated wrapper (`job_<subtrial>.sh`) that records an exit code in `exit_<subtrial>.txt` and writes a per-subtrial log. Completion is driven by that ledger plus recon outputs—not by guessing from a single shared log.

## Library API

```python
from b2_run_sim import workflow

workflow.validate("campaign.yaml")
workflow.setup("campaign.yaml")
workflow.submit("campaign.yaml", dry_run=True)
workflow.poll("data/train")
```

`setup_run_dir` / `submit_jobs` remain available for scripts; `submit_jobs` defaults to dry-run and requires `yes=True` for real submission.
