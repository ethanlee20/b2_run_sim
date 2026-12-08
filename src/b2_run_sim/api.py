from __future__ import annotations

from pathlib import Path

from .layout import report_run, refresh_status, setup_campaign
from .model import (
    Campaign,
    decay_template_parameters,
    load_campaign,
)
from .submit import submit_campaign


def validate_campaign(campaign: Campaign) -> list[str]:
    issues: list[str] = []
    for label, path in (
        ("sim_steer", campaign.sim_steer_path),
        ("recon_steer", campaign.recon_steer_path),
        ("template_dec", campaign.template_dec_path),
    ):
        if not path.is_file():
            issues.append(f"{label} not found: {path}")

    try:
        _ = campaign.num_events_per_subtrial
    except Exception as exc:  # noqa: BLE001
        issues.append(f"invalid campaign sizing: {exc}")

    if campaign.template_dec_path.is_file():
        text = campaign.template_dec_path.read_text(encoding="utf-8")
        template_params = decay_template_parameters(text)
        bound_params = set(campaign.parameter_bounds)
        missing = template_params - bound_params
        extra = bound_params - template_params
        if missing:
            issues.append(
                "decay template parameters missing from"
                f" parameter_bounds: {sorted(missing)}"
            )
        if extra:
            issues.append(
                "parameter_bounds not used in decay template:"
                f" {sorted(extra)}"
            )

    if campaign.total_num_events <= 0:
        issues.append("total_num_events must be positive")
    if campaign.num_trials <= 0:
        issues.append("num_trials must be positive")
    if campaign.num_subtrials_per_trial <= 0:
        issues.append("num_subtrials_per_trial must be positive")
    if campaign.max_jobs is not None and campaign.max_jobs <= 0:
        issues.append("max_jobs must be positive when set")
    if (
        campaign.max_jobs is not None
        and campaign.jobs_total > campaign.max_jobs
    ):
        issues.append(
            f"campaign would create {campaign.jobs_total} jobs but"
            f" max_jobs={campaign.max_jobs}"
        )
    return issues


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
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "split": campaign.split,
        "run_dir": str(campaign.run_dir),
        "num_trials": campaign.num_trials,
        "num_subtrials_per_trial": campaign.num_subtrials_per_trial,
        "jobs_total": campaign.jobs_total,
        "total_num_events": campaign.total_num_events,
        "events_per_trial": campaign.num_events_per_trial,
        "events_per_subtrial": campaign.num_events_per_subtrial,
        "sampling_type": campaign.sampling_type,
        "seed": campaign.seed,
        "queue": campaign.queue,
        "keep_sim": campaign.keep_sim,
        "max_jobs": campaign.max_jobs,
        "parameter_names": sorted(campaign.parameter_bounds),
        "sim_steer": str(campaign.sim_steer_path),
        "recon_steer": str(campaign.recon_steer_path),
        "template_dec": str(campaign.template_dec_path),
        "steering_contract": {
            "sim": "basf2 sim_steer decay out n_events",
            "recon": "basf2 recon_steer sim out",
        },
    }


def setup(campaign_path: Path | str, *, exist_ok: bool = False) -> dict:
    campaign = load_campaign(campaign_path)
    issues = validate_campaign(campaign)
    if issues:
        return {
            "ok": False,
            "issues": issues,
            "run_dir": str(campaign.run_dir),
        }
    run_dir = setup_campaign(campaign, exist_ok=exist_ok)
    status = refresh_status(run_dir)
    return {"ok": True, "run_dir": str(run_dir), "status": status.model_dump()}


def submit(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    backend: str = "lsf",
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
    result = submit_campaign(
        campaign,
        dry_run=dry_run,
        yes=yes,
        only_failed=only_failed,
        backend=backend,
        verbose=verbose,
    )
    result["ok"] = True
    return result


def poll(run_dir: Path | str) -> dict:
    return {"ok": True, "status": refresh_status(run_dir).model_dump()}


def report(run_dir: Path | str) -> dict:
    result = report_run(run_dir)
    result["ok"] = True
    return result


def retry_failed(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    backend: str = "lsf",
    verbose: bool = True,
) -> dict:
    return submit(
        campaign_path,
        dry_run=dry_run,
        yes=yes,
        only_failed=True,
        backend=backend,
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
    return load_campaign(campaign_path).run_dir
