"""Example: set up and dry-run submit via the library API.

Prefer the CLI for agent use:
  b2-run-sim validate campaign_train.yaml
  b2-run-sim plan campaign_train.yaml
  b2-run-sim setup campaign_train.yaml
  b2-run-sim submit campaign_train.yaml          # dry-run
  b2-run-sim submit campaign_train.yaml --no-dry-run --yes
  b2-run-sim poll --campaign campaign_train.yaml
  b2-run-sim report --campaign campaign_train.yaml
"""

from b2_run_sim import load_campaign, workflow

for name in ("campaign_train.yaml", "campaign_val.yaml"):
    print(f"== {name} ==")
    print(workflow.validate(name))
    print(workflow.plan(name))
    setup = workflow.setup(name, exist_ok=True)
    print(setup)
    submit = workflow.submit(name, dry_run=True, verbose=True)
    print({"planned_jobs": submit["planned_jobs"], "dry_run": True})
