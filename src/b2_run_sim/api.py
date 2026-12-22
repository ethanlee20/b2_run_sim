from __future__ import annotations

import csv
import hashlib
import io
import itertools
import shutil
import sys
from pathlib import Path
from time import sleep

import numpy as np
import yaml
from pydantic import ValidationError

from .model import (
    Backend,
    Campaign,
    CCDSampling,
    GridSampling,
    Interval,
    JobRecord,
    ParquetCompression,
    RandomSampling,
    RunPaths,
    Trial,
    TrialPaths,
    atomic_write,
    file_sha256,
    format_error,
    render_decay_text,
    tail_lines,
)
from .params import serialize_steer_params
from .runner import refresh_run_status, submit_job, write_wrapper

_MAX_JOB_SEED = (1 << 31) - 1


def derive_param_seed(seed: int, split: str) -> int:
    """Deterministically derive a 128-bit RNG seed for parameter sampling."""
    payload = f"b2_run_sim:params:v1\0{seed}\0{split}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:16], "big")


def derive_job_seed(
    seed: int,
    split: str,
    trial_num: int,
    subtrial: int,
    *,
    collision_attempt: int = 0,
) -> int:
    """Deterministically derive a positive 31-bit per-job RNG seed.

    Hashes ``(seed, split, trial_num, subtrial)`` with SHA-256 so adjacent
    split seeds (e.g. ``820001..820007``) or identical seeds across different
    splits never produce overlapping ``B2_RUN_SIM_SEED`` streams.
    """
    suffix = "" if collision_attempt == 0 else f"\0{collision_attempt}"
    payload = (
        f"b2_run_sim:job:v1\0{seed}\0{split}\0{trial_num}\0{subtrial}{suffix}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return 1 + (int.from_bytes(digest[:8], "big") % _MAX_JOB_SEED)


def _sample_grid(
    bounds: dict[str, Interval], cfg: GridSampling
) -> list[dict[str, float]]:
    """Return one parameter-value mapping per Cartesian grid point."""
    names = list(bounds)
    axes = [
        np.linspace(bounds[name].left, bounds[name].right, cfg.counts[name])
        for name in names
    ]
    stacked = np.column_stack(
        [grid.ravel() for grid in np.meshgrid(*axes, indexing="ij")]
    )
    return [dict(zip(names, row.tolist())) for row in stacked]


def _sample_ccd(
    bounds: dict[str, Interval], cfg: CCDSampling
) -> list[dict[str, float]]:
    """Return one parameter-value mapping per face-centered CCD trial.

    Includes all hypercube corners, face centers, and the box center, each
    repeated by its configured weight, with fixed parameters held constant.
    """
    active = [
        name
        for name, interval in bounds.items()
        if interval.left < interval.right
    ]
    center = {
        name: 0.5 * (interval.left + interval.right)
        for name, interval in bounds.items()
    }

    rows: list[dict[str, float]] = []

    for signs in itertools.product((-1, 1), repeat=len(active)):
        point = center.copy()
        for name, sign in zip(active, signs):
            point[name] = bounds[name].left if sign < 0 else bounds[name].right
        rows.extend(point.copy() for _ in range(cfg.corner_weight))

    for name in active:
        for edge in (bounds[name].left, bounds[name].right):
            point = center.copy()
            point[name] = edge
            rows.extend(point.copy() for _ in range(cfg.face_weight))

    rows.extend(center.copy() for _ in range(cfg.center_weight))
    return rows


def _sample_random(
    bounds: dict[str, Interval],
    cfg: RandomSampling,
    *,
    seed: int | None,
    split: str,
) -> list[dict[str, float]]:
    """Return one uniformly sampled parameter-value mapping per trial."""
    if seed is None:
        raise ValueError("random sampling requires a seed")
    names = list(bounds)
    rng = np.random.default_rng(derive_param_seed(seed, split))
    lows = [bounds[name].left for name in names]
    highs = [bounds[name].right for name in names]
    samples = rng.uniform(lows, highs, size=(cfg.num_trials, len(names)))
    return [dict(zip(names, row.tolist())) for row in samples]


def _sample_parameters(campaign: Campaign) -> list[dict[str, float]]:
    """Return one parameter-value mapping per trial for the campaign."""
    if isinstance(campaign.sampling, GridSampling):
        return _sample_grid(campaign.parameter_bounds, campaign.sampling)
    if isinstance(campaign.sampling, CCDSampling):
        return _sample_ccd(campaign.parameter_bounds, campaign.sampling)
    return _sample_random(
        campaign.parameter_bounds,
        campaign.sampling,
        seed=campaign.seed,
        split=campaign.split,
    )


def _next_job_seed(
    campaign: Campaign,
    trial_num: int,
    subtrial: int,
    seen_seeds: set[int],
) -> int | None:
    """Derive a collision-free per-job seed for ``(trial_num, subtrial)``."""
    if campaign.seed is None:
        return None
    collision_attempt = 0
    while True:
        job_seed = derive_job_seed(
            campaign.seed,
            campaign.split,
            trial_num,
            subtrial,
            collision_attempt=collision_attempt,
        )
        if job_seed not in seen_seeds:
            seen_seeds.add(job_seed)
            return job_seed
        collision_attempt += 1


def _make_trials(campaign: Campaign) -> list[Trial]:
    """Build Trial records with sampled parameters and unique job seeds."""
    trials: list[Trial] = []
    num_subtrials = campaign.num_subtrials_per_trial
    seen_seeds: set[int] = set()
    for trial_num, params in enumerate(_sample_parameters(campaign)):
        jobs = [
            JobRecord(
                subtrial=subtrial,
                seed=_next_job_seed(campaign, trial_num, subtrial, seen_seeds),
            )
            for subtrial in range(num_subtrials)
        ]
        trials.append(
            Trial(
                trial_num=trial_num,
                num_events=campaign.events_per_trial,
                num_subtrials=num_subtrials,
                parameter_values=params,
                jobs=jobs,
            )
        )
    return trials


def _write_parameters_csv(path: Path, trials: list[Trial]) -> None:
    """Write a CSV table of trial numbers, event counts, and parameters."""
    if not trials:
        atomic_write(path, "")
        return
    names = sorted(trials[0].parameter_values)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["trial_num", "num_events", *names])
    writer.writeheader()
    for trial in trials:
        writer.writerow(
            {
                "trial_num": trial.trial_num,
                "num_events": trial.num_events,
                **trial.parameter_values,
            }
        )
    atomic_write(path, buf.getvalue())


def _load_and_check(
    campaign_path: Path | str,
) -> tuple[Campaign | None, list[str]]:
    """Load a campaign YAML and check input files, returning errors as text."""
    try:
        campaign = Campaign.load(campaign_path)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        return None, format_error(exc)
    return campaign, campaign.check_files()


def plan(campaign_path: Path | str) -> dict:
    """Validate a campaign YAML and preview its resolved execution plan."""
    campaign, issues = _load_and_check(campaign_path)
    if campaign is None:
        return {"ok": False, "issues": issues}
    return {
        "ok": not issues,
        "issues": issues,
        **campaign.to_yaml_dict(absolute_paths=True),
        "run_dir": str(campaign.run_dir),
        "num_trials": campaign.num_trials,
        "jobs_total": campaign.jobs_total,
        "events_per_trial": campaign.events_per_trial,
        "events_per_subtrial": campaign.events_per_subtrial,
    }


def _verify_existing_run(
    run_paths: RunPaths, campaign: Campaign, *, exist_ok: bool
) -> None:
    """Validate that an existing run directory may be safely reused."""
    if not exist_ok:
        raise FileExistsError(
            f"Run directory already exists: {run_paths.root}."
            " Pass exist_ok=True to reuse an identical layout."
        )
    if not run_paths.campaign.is_file():
        raise FileExistsError(
            f"Run directory exists without campaign.yaml: {run_paths.root}"
        )
    if Campaign.from_run(run_paths.root).identity() != campaign.identity():
        raise FileExistsError(
            f"Run directory exists with different campaign: {run_paths.root}"
        )


def setup(campaign_path: Path | str, *, exist_ok: bool = False) -> dict:
    """Create the run directory, per-trial decay files, and initial status."""
    campaign, issues = _load_and_check(campaign_path)
    if campaign is None or issues:
        return {
            "ok": False,
            "issues": issues,
            "run_dir": None if campaign is None else str(campaign.run_dir),
        }

    campaign = campaign.with_provenance()
    run_paths = RunPaths(campaign.run_dir)

    if run_paths.root.exists():
        _verify_existing_run(run_paths, campaign, exist_ok=exist_ok)
        run_status = refresh_run_status(
            run_paths.root, query_lsf_queue=False
        )
        return {
            "ok": True,
            "run_dir": str(run_paths.root),
            "status": run_status.model_dump(),
        }

    decay_template = campaign.template_dec_path.read_text(encoding="utf-8")
    trials = _make_trials(campaign)
    decay_texts = [
        render_decay_text(decay_template, trial.parameter_values)
        for trial in trials
    ]

    run_paths.root.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write(
            run_paths.campaign,
            yaml.safe_dump(
                campaign.to_yaml_dict(absolute_paths=True), sort_keys=False
            ),
        )
        if campaign.has_steer_params:
            atomic_write(
                run_paths.steer_params,
                serialize_steer_params(
                    campaign.sim_params, campaign.recon_params
                ),
            )
        shutil.copy2(campaign.template_dec_path, run_paths.template)
        for trial, decay_text in zip(trials, decay_texts):
            trial_paths = run_paths.trial(trial.trial_num)
            trial_paths.root.mkdir()
            atomic_write(trial_paths.decay, decay_text)
            trial.save(trial_paths.root)
        _write_parameters_csv(run_paths.parameters, trials)
        run_status = refresh_run_status(
            run_paths.root, query_lsf_queue=False
        )
    except BaseException:
        # Clean up half-built run dir (even on Ctrl+C), then re-raise.
        shutil.rmtree(run_paths.root, ignore_errors=True)
        raise

    return {
        "ok": True,
        "run_dir": str(run_paths.root),
        "status": run_status.model_dump(),
    }


def _actionable_jobs(
    run_paths: RunPaths,
    *,
    only_failed: bool,
    max_retries: int | None,
) -> tuple[list[tuple[TrialPaths, Trial, JobRecord]], int]:
    """Collect submittable jobs and count failed jobs at max_retries."""
    planned: list[tuple[TrialPaths, Trial, JobRecord]] = []
    skipped = 0
    allowed = ("failed",) if only_failed else ("ready", "failed")
    for trial_paths, trial, job in run_paths.iter_jobs():
        if job.state not in allowed:
            continue
        if (
            job.state == "failed"
            and max_retries is not None
            and job.retries >= max_retries
        ):
            skipped += 1
            continue
        planned.append((trial_paths, trial, job))
    return planned, skipped


def _verify_provenance(run_paths: RunPaths, campaign: Campaign) -> Path:
    """Verify frozen template, steering hashes, and steer_params.json."""
    template_path = (
        run_paths.template
        if run_paths.template.is_file()
        else campaign.template_dec_path
    )
    for label, path, expected_hash in (
        ("decay_template", template_path, campaign.decay_template_hash),
        ("sim_steer", campaign.sim_steer_path, campaign.sim_steer_hash),
        ("recon_steer", campaign.recon_steer_path, campaign.recon_steer_hash),
    ):
        if expected_hash is not None and file_sha256(path) != expected_hash:
            raise RuntimeError(f"{label} hash mismatch since setup: {path}")

    if campaign.has_steer_params:
        expected_params = serialize_steer_params(
            campaign.sim_params, campaign.recon_params
        )
        if (
            not run_paths.steer_params.is_file()
            or run_paths.steer_params.read_text(encoding="utf-8")
            != expected_params
        ):
            raise RuntimeError(
                "steer_params.json missing or modified since setup:"
                f" {run_paths.steer_params}"
            )
    return template_path


def _submit_one_job(
    trial_paths: TrialPaths,
    campaign: Campaign,
    trial: Trial,
    job: JobRecord,
    *,
    decay_template: str | None,
    dry_run: bool,
    backend: Backend,
    verbose: bool,
) -> dict:
    """Prepare files, submit one subtrial job, and persist its JobRecord."""
    subtrial = job.subtrial
    was_failed = job.state == "failed"
    wrapper = trial_paths.wrapper(subtrial)

    if not dry_run:
        if not trial_paths.decay.is_file():
            assert decay_template is not None
            atomic_write(
                trial_paths.decay,
                render_decay_text(decay_template, trial.parameter_values),
            )
        for stale in (
            trial_paths.exit_code(subtrial),
            trial_paths.started(subtrial),
            trial_paths.recon(subtrial),
        ):
            stale.unlink(missing_ok=True)
        write_wrapper(
            trial_paths,
            campaign,
            trial,
            job,
            attempt=job.retries + (2 if was_failed else 1),
        )

    result = submit_job(
        wrapper,
        queue=campaign.queue,
        lsf_log=trial_paths.lsf_log(subtrial),
        dry_run=dry_run,
        backend=backend,
    )
    if verbose:
        prefix = "[dry-run] " if dry_run else ""
        print(
            f"{prefix}trial={trial.trial_num} subtrial={subtrial}"
            f" job_id={result.job_id} cmd={result.command}",
            file=sys.stderr,
        )
    if not dry_run:
        job.job_id = result.job_id
        job.log_path = str(trial_paths.log(subtrial))
        job.wrapper_path = str(wrapper)
        if was_failed:
            job.retries += 1
        if backend == "local" and result.returncode != 0:
            job.state = "failed"
            job.exit_code = result.returncode
            job.error = f"local job failed (exit {result.returncode})"
        else:
            job.state = "submitted"
            job.exit_code = None
            job.error = None
        trial.save(trial_paths.root)

    return {
        "trial_num": trial.trial_num,
        "subtrial": subtrial,
        "command": result.command,
        "job_id": result.job_id,
        "dry_run": result.dry_run,
    }


def submit(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    backend: Backend = "lsf",
    limit: int | None = None,
    batch_size: int = 200,
    batch_wait_sec: int = 30,
    job_wait_sec: float = 0.1,
    verbose: bool = True,
) -> dict:
    """Submit ready/failed jobs for a campaign (dry-run by default)."""
    campaign, issues = _load_and_check(campaign_path)
    if campaign is None or issues:
        return {"ok": False, "issues": issues}
    if not campaign.run_dir.exists():
        return {
            "ok": False,
            "issues": [
                f"run directory missing: {campaign.run_dir}. Run setup first."
            ],
        }
    if not dry_run and not yes:
        raise RuntimeError(
            "Refusing to submit without yes=True"
            " (or pass dry_run=True to plan only)."
        )
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when set")

    run_paths = RunPaths(campaign.run_dir)
    if run_paths.campaign.is_file():
        campaign = Campaign.from_run(run_paths.root)
    template_path = _verify_provenance(run_paths, campaign)

    planned, skipped_max_retries = _actionable_jobs(
        run_paths,
        only_failed=only_failed,
        max_retries=campaign.max_retries,
    )
    if limit is not None:
        planned = planned[:limit]
    if campaign.max_jobs is not None and len(planned) > campaign.max_jobs:
        raise RuntimeError(
            f"Refusing to submit {len(planned)} jobs;"
            f" max_jobs={campaign.max_jobs}"
        )

    decay_template = (
        None if dry_run else template_path.read_text(encoding="utf-8")
    )
    results: list[dict] = []
    submitted = 0

    try:
        for idx, (trial_paths, trial, job) in enumerate(planned):
            results.append(
                _submit_one_job(
                    trial_paths,
                    campaign,
                    trial,
                    job,
                    decay_template=decay_template,
                    dry_run=dry_run,
                    backend=backend,
                    verbose=verbose,
                )
            )
            if not dry_run:
                submitted += 1
                if backend == "lsf" and idx + 1 < len(planned):
                    sleep(job_wait_sec)
                    if submitted % batch_size == 0:
                        sleep(batch_wait_sec)
    finally:
        run_status = refresh_run_status(
            run_paths.root, query_lsf_queue=False
        )

    return {
        "ok": True,
        "dry_run": dry_run,
        "planned_jobs": len(planned),
        "submitted_jobs": 0 if dry_run else submitted,
        "skipped_max_retries": skipped_max_retries,
        "jobs": results,
        "status": run_status.model_dump(),
    }


def _format_failed_job(
    trial_paths: TrialPaths,
    trial: Trial,
    job: JobRecord,
    log_tail_lines: int,
) -> dict:
    """Build a JSON-serializable summary (with optional log tails) for a failed job."""
    failed_job: dict = {
        "trial_num": trial.trial_num,
        **job.model_dump(
            include={
                "subtrial",
                "job_id",
                "exit_code",
                "log_path",
                "error",
                "retries",
            }
        ),
    }
    if log_tail_lines > 0:
        log_file = trial_paths.log(job.subtrial)
        if log_file.is_file():
            failed_job["log_tail"] = tail_lines(log_file, log_tail_lines)
        lsf_log = trial_paths.lsf_log(job.subtrial)
        if lsf_log.is_file():
            failed_job["lsf_log_path"] = str(lsf_log)
            failed_job["lsf_log_tail"] = tail_lines(lsf_log, log_tail_lines)
    return failed_job


def status(
    run_dir: Path | str,
    *,
    log_tail_lines: int = 20,
    query_lsf: bool = True,
) -> dict:
    """Refresh job states and return aggregate counts plus failed-job details."""
    run_status = refresh_run_status(run_dir, query_lsf_queue=query_lsf)
    failed_jobs = [
        _format_failed_job(trial_paths, trial, job, log_tail_lines)
        for trial_paths, trial, job in RunPaths(Path(run_dir)).iter_jobs()
        if job.state == "failed"
    ]
    return {
        "ok": True,
        "status": run_status.model_dump(),
        "failed_jobs": failed_jobs,
    }


def export(
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    trees: list[str] | None = None,
    columns: list[str] | None = None,
    float32: bool = False,
    compression: ParquetCompression = "zstd",
    merge: bool = False,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    query_lsf: bool = True,
) -> dict:
    """Export recon ROOT trees to Parquet files with trial metadata."""
    from .export import export_run

    return export_run(
        run_dir,
        out_dir=out_dir,
        trees=trees,
        columns=columns,
        float32=float32,
        compression=compression,
        merge=merge,
        allow_incomplete=allow_incomplete,
        overwrite=overwrite,
        query_lsf=query_lsf,
    )
