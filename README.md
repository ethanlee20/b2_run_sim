# b2_run_sim

Deterministic helper for Belle II (`basf2`) Monte Carlo campaigns on IBM Spectrum LSF.

Humans or LLM agents drive a small public API / CLI. The package does **not** call an LLM.

```
src/b2_run_sim/
  api.py      # validate / plan / setup / submit / poll / report
  model.py    # Campaign, Trial, JobRecord, paths, status
  layout.py   # sampling, run-dir setup, status refresh
  submit.py   # wrappers + LSF/local submission
  cli.py      # b2-run-sim entry point
  util.py     # file hashing helper
```

Submitter deps: `PyYAML`, `click`, `pydantic`, `numpy`. Workers only need `basf2` + shared files.

```bash
pip install -e .
```

## Campaign workflow

```bash
b2-run-sim validate campaign.yaml
b2-run-sim plan campaign.yaml
b2-run-sim setup campaign.yaml
b2-run-sim submit campaign.yaml                         # dry-run (default)
b2-run-sim submit campaign.yaml --limit 1 --no-dry-run --yes  # smoke test
b2-run-sim submit campaign.yaml --no-dry-run --yes
b2-run-sim poll --campaign campaign.yaml
b2-run-sim report --campaign campaign.yaml              # includes log tails
b2-run-sim submit campaign.yaml --failed --no-dry-run --yes
```

Every command prints pure JSON on stdout (progress lines go to stderr) and exits non-zero on failure. `poll` and `report` query `bjobs` for active LSF job IDs when available (disable with `--no-bjobs`).

## Campaign YAML

See `examples/btokstll/campaign_*.yaml`. One `Campaign` model is both the input YAML and the run-dir snapshot (`campaign.yaml` with absolute paths + hashes). There is no separate run-metadata type. Optional guardrails and provenance fields include `max_jobs`, `max_retries`, `basf2_release`, `globaltag`, and `background_overlay`.

## Steering contract

```
basf2 sim_steer.py <decay> <output> <n_events>
basf2 recon_steer.py <sim_file> <output>
```

Decay templates use `{parameter_name}` placeholders. Wrappers export `B2_RUN_SIM_SEED` (and `B2_RUN_SIM_GLOBALTAG`, `B2_RUN_SIM_BG_OVERLAY`, `B2_RUN_SIM_RELEASE` when configured).

## Library API

```python
from b2_run_sim import validate, plan, setup, submit, poll, report

validate("campaign.yaml")
setup("campaign.yaml")
submit("campaign.yaml", dry_run=True)
poll("data/train")
```
