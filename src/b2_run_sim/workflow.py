from __future__ import annotations

from pathlib import Path

from .campaign import (
    campaign_plan,
    load_campaign,
    validate_campaign,
)
from .setup import setup_from_campaign
from .status import refresh_run_status, report_run
from .submit import submit_from_campaign
from .submitter import Submitter


def validate(campaign_path: Path | str) -> dict:
    campaign = load_campaign(campaign_path)
    issues = validate_campaign(campaign)
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "campaign_path": str(Path(campaign_path).resolve()),
        "run_dir": str(campaign.run_dir),
    }


def plan(campaign_path: Path | str) -> dict:
    campaign = load_campaign(campaign_path)
    issues = validate_campaign(campaign)
    result = campaign_plan(campaign)
    result["ok"] = len(issues) == 0
    result["issues"] = issues
    return result


def setup(
    campaign_path: Path | str,
    *,
    exist_ok: bool = False,
) -> dict:
    campaign = load_campaign(campaign_path)
    issues = validate_campaign(campaign)
    if issues:
        return {
            "ok": False,
            "issues": issues,
            "run_dir": str(campaign.run_dir),
        }
    run_dir = setup_from_campaign(campaign, exist_ok=exist_ok)
    status = refresh_run_status(run_dir)
    return {
        "ok": True,
        "run_dir": str(run_dir),
        "status": status.__dict__,
    }


def submit(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    submitter: Submitter | str = "lsf",
    verbose: bool = True,
) -> dict:
    campaign = load_campaign(campaign_path)
    issues = validate_campaign(campaign)
    if issues:
        return {"ok": False, "issues": issues}
    if not campaign.run_dir.exists():
        return {
            "ok": False,
            "issues": [
                f"run directory missing: {campaign.run_dir}."
                " Run setup first."
            ],
        }
    result = submit_from_campaign(
        campaign,
        dry_run=dry_run,
        yes=yes,
        only_failed=only_failed,
        submitter=submitter,
        verbose=verbose,
    )
    result["ok"] = True
    return result


def poll(run_dir: Path | str) -> dict:
    status = refresh_run_status(run_dir)
    return {"ok": True, "status": status.__dict__}


def report(run_dir: Path | str) -> dict:
    result = report_run(run_dir)
    result["ok"] = True
    return result


def retry_failed(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    submitter: Submitter | str = "lsf",
    verbose: bool = True,
) -> dict:
    return submit(
        campaign_path,
        dry_run=dry_run,
        yes=yes,
        only_failed=True,
        submitter=submitter,
        verbose=verbose,
    )


def resolve_run_dir(
    run_dir: Path | str | None,
    campaign_path: Path | str | None,
) -> Path:
    if run_dir is not None:
        return Path(run_dir)
    if campaign_path is None:
        raise ValueError("Provide --run-dir or a campaign file")
    campaign = load_campaign(campaign_path)
    return campaign.run_dir
