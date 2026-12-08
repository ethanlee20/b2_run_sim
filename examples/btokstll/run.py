"""Example: drive campaigns through the public API.

Prefer the CLI for agent use:
  b2-run-sim validate campaign_train.yaml
  b2-run-sim plan campaign_train.yaml
  b2-run-sim setup campaign_train.yaml
  b2-run-sim submit campaign_train.yaml
  b2-run-sim submit campaign_train.yaml --no-dry-run --yes
  b2-run-sim poll --campaign campaign_train.yaml
  b2-run-sim report --campaign campaign_train.yaml
  b2-run-sim submit campaign_train.yaml --failed --no-dry-run --yes
"""

from b2_run_sim import plan, setup, submit, validate

for name in ("campaign_train.yaml", "campaign_val.yaml"):
    print(f"== {name} ==")
    print(validate(name))
    print(plan(name))
    print(setup(name, exist_ok=True))
    result = submit(name, dry_run=True, verbose=False)
    print({"planned_jobs": result["planned_jobs"], "dry_run": True})
