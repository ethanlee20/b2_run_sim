from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from .layout import refresh_status, report_run, setup_campaign
from .model import (
    Campaign,
    decay_template_parameters,
    load_campaign,
)
from .submit import submit_campaign


def format_error(exc: Exception) -> list[str]:
    if isinstance(exc, ValidationError):
        issues: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", str(err))
            issues.append(f"{loc}: {msg}" if loc else msg)
        return issues or [str(exc)]
    return [str(exc)]


def _load_or_error(campaign_path: Path | str) -> tuple[Campaign | None, list[str]]:
    try:
        return load_campaign(campaign_path), []
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        return None, format_error(exc)


def validate_campaign(campaign: Campaign) -> list[str]:
    issues: list[str] = []
    if (
        not campaign.split
        or campaign.split in (".", "..")
        or Path(campaign.split).name != campaign.split
    ):
        issues.append(
            f"split must be a single safe directory name: {campaign.split!r}"
        )
    if not campaign.queue.strip():
        issues.append("queue must be non-empty")

    for label, path in (
        ("sim_steer", campaign.sim_steer_path),
        ("recon_steer", campaign.recon_steer_path),
        ("template_dec", campaign.template_dec_path),
    ):
        if not path.is_file():
            issues.append(f"{label} not found: {path}")

    if campaign.total_num_events <= 0:
        issues.append("total_num_events must be positive")
    if campaign.num_trials <= 0:
        issues.append("num_trials must be positive")
    if campaign.num_subtrials_per_trial <= 0:
        issues.append("num_subtrials_per_trial must be positive")
    if (
        campaign.total_num_events > 0
        and campaign.num_trials > 0
        and campaign.num_subtrials_per_trial > 0
    ):
        try:
            _ = campaign.num_events_per_subtrial
        except ValueError as exc:
            issues.append(f"invalid campaign sizing: {exc}")

    if not campaign.parameter_bounds:
        issues.append("parameter_bounds must not be empty")

    if campaign.sampling_type == "random" and campaign.seed is None:
        issues.append("random sampling requires a seed")

    if campaign.sampling_type == "grid":
        counts = campaign.parameter_grid_counts or {}
        if set(counts) != set(campaign.parameter_bounds):
            issues.append(
                "parameter_grid_counts keys must match parameter_bounds"
            )
        else:
            for name, count in counts.items():
                if count < 1:
                    issues.append(
                        f"parameter_grid_counts[{name!r}] must be >= 1"
                    )
                elif count == 1:
                    bounds = campaign.parameter_bounds[name]
                    if bounds.left != bounds.right:
                        issues.append(
                            f"parameter {name!r} has grid count 1 but"
                            f" left ({bounds.left}) != right ({bounds.right})"
                        )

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
    if campaign.max_retries is not None and campaign.max_retries < 0:
        issues.append("max_retries must be non-negative when set")
    return issues


def validate(campaign_path: Path | str) -> dict:
    resolved = str(Path(campaign_path).resolve())
    campaign, load_issues = _load_or_error(campaign_path)
    if campaign is None:
        return {
            "ok": False,
            "issues": load_issues,
            "campaign_path": resolved,
            "run_dir": None,
        }
    issues = validate_campaign(campaign)
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "campaign_path": resolved,
        "run_dir": str(campaign.run_dir),
    }


def plan(campaign_path: Path | str) -> dict:
    campaign, load_issues = _load_or_error(campaign_path)
    if campaign is None:
        return {"ok": False, "issues": load_issues}
    issues = validate_campaign(campaign)
    try:
        events_per_trial: int | None = campaign.num_events_per_trial
    except ValueError:
        events_per_trial = None
    try:
        events_per_subtrial: int | None = campaign.num_events_per_subtrial
    except ValueError:
        events_per_subtrial = None
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "split": campaign.split,
        "run_dir": str(campaign.run_dir),
        "num_trials": campaign.num_trials,
        "num_subtrials_per_trial": campaign.num_subtrials_per_trial,
        "jobs_total": campaign.jobs_total,
        "total_num_events": campaign.total_num_events,
        "events_per_trial": events_per_trial,
        "events_per_subtrial": events_per_subtrial,
        "sampling_type": campaign.sampling_type,
        "seed": campaign.seed,
        "queue": campaign.queue,
        "keep_sim": campaign.keep_sim,
        "max_jobs": campaign.max_jobs,
        "max_retries": campaign.max_retries,
        "basf2_release": campaign.basf2_release,
        "globaltag": campaign.globaltag,
        "background_overlay": campaign.background_overlay,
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
    campaign, load_issues = _load_or_error(campaign_path)
    if campaign is None:
        return {"ok": False, "issues": load_issues, "run_dir": None}
    issues = validate_campaign(campaign)
    if issues:
        return {
            "ok": False,
            "issues": issues,
            "run_dir": str(campaign.run_dir),
        }
    run_dir = setup_campaign(campaign, exist_ok=exist_ok)
    status = refresh_status(run_dir, query_lsf=False)
    return {"ok": True, "run_dir": str(run_dir), "status": status.model_dump()}


def submit(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    backend: str = "lsf",
    limit: int | None = None,
    verbose: bool = True,
) -> dict:
    campaign, load_issues = _load_or_error(campaign_path)
    if campaign is None:
        return {"ok": False, "issues": load_issues}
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
        limit=limit,
        verbose=verbose,
    )
    result["ok"] = True
    return result


def poll(run_dir: Path | str, *, query_lsf: bool = True) -> dict:
    return {
        "ok": True,
        "status": refresh_status(run_dir, query_lsf=query_lsf).model_dump(),
    }


def report(
    run_dir: Path | str,
    *,
    log_tail_lines: int = 20,
    query_lsf: bool = True,
) -> dict:
    result = report_run(
        run_dir,
        log_tail_lines=log_tail_lines,
        query_lsf=query_lsf,
    )
    result["ok"] = True
    return result


def retry_failed(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    backend: str = "lsf",
    limit: int | None = None,
    verbose: bool = True,
) -> dict:
    return submit(
        campaign_path,
        dry_run=dry_run,
        yes=yes,
        only_failed=True,
        backend=backend,
        limit=limit,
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
