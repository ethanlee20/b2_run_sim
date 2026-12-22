from __future__ import annotations

import csv
import hashlib
import io
import itertools
import math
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
    CCDConfig,
    JobRecord,
    ParquetCompression,
    RunPaths,
    Trial,
    TrialPaths,
    atomic_write,
    file_sha256,
    format_decay,
    format_error,
    tail_lines,
)
from .params import serialize_steer_params
from .runner import refresh_run, submit_job, write_wrapper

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
    collision_nonce: int = 0,
) -> int:
    """Deterministically derive a positive 31-bit per-job RNG seed.

    Hashes ``(seed, split, trial_num, subtrial)`` with SHA-256 so adjacent
    split seeds (e.g. ``820001..820007``) or identical seeds across different
    splits never produce overlapping ``B2_RUN_SIM_SEED`` streams.
    """
    suffix = "" if collision_nonce == 0 else f"\0{collision_nonce}"
    payload = (
        f"b2_run_sim:job:v1\0{seed}\0{split}\0{trial_num}\0{subtrial}{suffix}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return 1 + (int.from_bytes(digest[:8], "big") % _MAX_JOB_SEED)


def _sample_ccd(campaign: Campaign) -> list[dict[str, float]]:
    cfg = campaign.ccd or CCDConfig()
    bounds = campaign.parameter_bounds
    active = [n for n, b in bounds.items() if b.left < b.right]
    center = {n: 0.5 * (b.left + b.right) for n, b in bounds.items()}

    rows: list[dict[str, float]] = []

    for signs in itertools.product((-1, 1), repeat=len(active)):
        if cfg.half_fraction and math.prod(signs) != 1:
            continue
        point = dict(center)
        for name, s in zip(active, signs):
            point[name] = bounds[name].left if s < 0 else bounds[name].right
        rows.extend(dict(point) for _ in range(cfg.corner_weight))

    for name in active:
        for edge in (bounds[name].left, bounds[name].right):
            point = dict(center)
            point[name] = edge
            rows.extend(dict(point) for _ in range(cfg.face_weight))

    rows.extend(dict(center) for _ in range(cfg.center_weight))
    return rows


def sample_parameters(campaign: Campaign) -> list[dict[str, float]]:
    names = list(campaign.parameter_bounds)
    if campaign.sampling_type == "grid":
        counts = campaign.parameter_grid_counts or {}
        axes = [
            np.linspace(
                campaign.parameter_bounds[n].left,
                campaign.parameter_bounds[n].right,
                counts[n],
            )
            for n in names
        ]
        stacked = np.column_stack(
            [g.ravel() for g in np.meshgrid(*axes, indexing="ij")]
        )
        return [dict(zip(names, row.tolist())) for row in stacked]

    if campaign.sampling_type == "ccd":
        return _sample_ccd(campaign)

    if campaign.seed is None:
        raise ValueError("random sampling requires a seed")
    rng = np.random.default_rng(
        derive_param_seed(campaign.seed, campaign.split)
    )
    lows = [campaign.parameter_bounds[n].left for n in names]
    highs = [campaign.parameter_bounds[n].right for n in names]
    samples = rng.uniform(lows, highs, size=(campaign.num_trials, len(names)))
    return [dict(zip(names, row.tolist())) for row in samples]


def _make_trials(campaign: Campaign) -> list[Trial]:
    trials: list[Trial] = []
    n_sub = campaign.num_subtrials_per_trial
    seen_seeds: set[int] = set()
    for trial_num, params in enumerate(sample_parameters(campaign)):
        jobs: list[JobRecord] = []
        for i in range(n_sub):
            if campaign.seed is None:
                job_seed = None
            else:
                nonce = 0
                job_seed = derive_job_seed(
                    campaign.seed, campaign.split, trial_num, i
                )
                while job_seed in seen_seeds:
                    nonce += 1
                    job_seed = derive_job_seed(
                        campaign.seed,
                        campaign.split,
                        trial_num,
                        i,
                        collision_nonce=nonce,
                    )
                seen_seeds.add(job_seed)
            jobs.append(JobRecord(subtrial=i, seed=job_seed))
        trials.append(
            Trial(
                trial_num=trial_num,
                num_events=campaign.events_per_trial,
                num_subtrials=n_sub,
                parameter_values=params,
                jobs=jobs,
            )
        )
    return trials


def _write_parameters_csv(path: Path, trials: list[Trial]) -> None:
    if not trials:
        atomic_write(path, "")
        return
    names = sorted(trials[0].parameter_values)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["trial_num", "num_events", *names])
    writer.writeheader()
    for t in trials:
        writer.writerow(
            {
                "trial_num": t.trial_num,
                "num_events": t.num_events,
                **t.parameter_values,
            }
        )
    atomic_write(path, buf.getvalue())


def _load_and_check(
    campaign_path: Path | str,
) -> tuple[Campaign | None, list[str]]:
    try:
        campaign = Campaign.load(campaign_path)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        return None, format_error(exc)
    return campaign, campaign.check_files()


def validate(campaign_path: Path | str) -> dict:
    resolved = str(Path(campaign_path).resolve())
    campaign, issues = _load_and_check(campaign_path)
    return {
        "ok": campaign is not None and not issues,
        "issues": issues,
        "campaign_path": resolved,
        "run_dir": None if campaign is None else str(campaign.run_dir),
    }


def plan(campaign_path: Path | str) -> dict:
    campaign, issues = _load_and_check(campaign_path)
    if campaign is None:
        return {"ok": False, "issues": issues}
    base = campaign.model_dump(
        exclude={
            "parent_dir",
            "sim_steer",
            "recon_steer",
            "template_dec",
            "parameter_bounds",
            "parameter_grid_counts",
            "decay_template_hash",
            "sim_steer_hash",
            "recon_steer_hash",
            "params_schema_hash",
        }
    )
    return {
        "ok": not issues,
        "issues": issues,
        **base,
        "run_dir": str(campaign.run_dir),
        "jobs_total": campaign.jobs_total,
        "events_per_trial": campaign.events_per_trial,
        "events_per_subtrial": campaign.events_per_subtrial,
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
                f"Run directory exists with different campaign:"
                f" {run_paths.root}"
            )
        status = refresh_run(run_paths.root, query_lsf_queue=False)
        return {
            "ok": True,
            "run_dir": str(run_paths.root),
            "status": status.model_dump(),
        }

    template = campaign.template_dec_path.read_text(encoding="utf-8")
    trials = _make_trials(campaign)
    decays = [format_decay(template, t.parameter_values) for t in trials]

    run_paths.root.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write(
            run_paths.campaign,
            yaml.safe_dump(
                campaign.to_yaml_dict(absolute_paths=True), sort_keys=False
            ),
        )
        if campaign.sim_params or campaign.recon_params:
            atomic_write(
                run_paths.steer_params,
                serialize_steer_params(
                    campaign.sim_params, campaign.recon_params
                ),
            )
        shutil.copy2(campaign.template_dec_path, run_paths.template)
        for trial, decay_text in zip(trials, decays):
            tpaths = run_paths.trial(trial.trial_num)
            tpaths.root.mkdir()
            atomic_write(tpaths.decay, decay_text)
            trial.save(tpaths.root)
        _write_parameters_csv(run_paths.parameters, trials)
        status = refresh_run(run_paths.root, query_lsf_queue=False)
    except BaseException:
        shutil.rmtree(run_paths.root, ignore_errors=True)
        raise

    return {
        "ok": True,
        "run_dir": str(run_paths.root),
        "status": status.model_dump(),
    }


def _actionable_jobs(
    run_paths: RunPaths,
    *,
    only_failed: bool,
    max_retries: int | None,
) -> tuple[list[tuple[TrialPaths, Trial, JobRecord]], int]:
    planned: list[tuple[TrialPaths, Trial, JobRecord]] = []
    skipped = 0
    allowed = ("failed",) if only_failed else ("ready", "failed")
    for trial_dir in run_paths.trial_dirs():
        trial = Trial.load(trial_dir)
        tpaths = TrialPaths(trial_dir)
        for job in trial.jobs:
            if job.state not in allowed:
                continue
            if (
                job.state == "failed"
                and max_retries is not None
                and job.retries >= max_retries
            ):
                skipped += 1
                continue
            planned.append((tpaths, trial, job))
    return planned, skipped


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

    template_path = (
        run_paths.template
        if run_paths.template.is_file()
        else campaign.template_dec_path
    )
    if (
        campaign.decay_template_hash is not None
        and file_sha256(template_path) != campaign.decay_template_hash
    ):
        raise RuntimeError(
            f"Decay template hash mismatch: {template_path}"
        )
    for label, spath, shash in (
        ("sim_steer", campaign.sim_steer_path, campaign.sim_steer_hash),
        ("recon_steer", campaign.recon_steer_path, campaign.recon_steer_hash),
    ):
        if shash is not None and file_sha256(spath) != shash:
            raise RuntimeError(f"{label} hash mismatch since setup: {spath}")
    if campaign.sim_params or campaign.recon_params:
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

    template = None if dry_run else template_path.read_text(encoding="utf-8")
    results: list[dict] = []
    submitted = 0

    try:
        for idx, (tpaths, trial, job) in enumerate(planned):
            i = job.subtrial
            was_failed = job.state == "failed"
            wrapper = tpaths.wrapper(i)

            if not dry_run:
                if not tpaths.decay.is_file():
                    assert template is not None
                    atomic_write(
                        tpaths.decay,
                        format_decay(template, trial.parameter_values),
                    )
                for stale in (
                    tpaths.exit_code(i),
                    tpaths.started(i),
                    tpaths.recon(i),
                ):
                    stale.unlink(missing_ok=True)
                write_wrapper(
                    tpaths,
                    campaign,
                    trial,
                    job,
                    attempt=job.retries + (2 if was_failed else 1),
                )

            res = submit_job(
                wrapper,
                queue=campaign.queue,
                lsf_log=tpaths.lsf_log(i),
                dry_run=dry_run,
                backend=backend,
            )
            results.append(
                {
                    "trial_num": trial.trial_num,
                    "subtrial": i,
                    "command": res.command,
                    "job_id": res.job_id,
                    "dry_run": res.dry_run,
                }
            )
            if verbose:
                prefix = "[dry-run] " if dry_run else ""
                print(
                    f"{prefix}trial={trial.trial_num} subtrial={i}"
                    f" job_id={res.job_id} cmd={res.command}",
                    file=sys.stderr,
                )
            if not dry_run:
                job.job_id = res.job_id
                job.log_path = str(tpaths.log(i))
                job.wrapper_path = str(wrapper)
                if was_failed:
                    job.retries += 1
                if backend == "local" and res.returncode != 0:
                    job.state = "failed"
                    job.exit_code = res.returncode
                    job.error = f"local job failed (exit {res.returncode})"
                else:
                    job.state = "submitted"
                    job.exit_code = None
                    job.error = None
                trial.save(tpaths.root)
                submitted += 1
                if backend == "lsf" and idx + 1 < len(planned):
                    sleep(job_wait_sec)
                    if submitted % batch_size == 0:
                        sleep(batch_wait_sec)
    finally:
        status = refresh_run(run_paths.root, query_lsf_queue=False)

    return {
        "ok": True,
        "dry_run": dry_run,
        "planned_jobs": len(planned),
        "submitted_jobs": 0 if dry_run else submitted,
        "skipped_max_retries": skipped_max_retries,
        "jobs": results,
        "status": status.model_dump(),
    }


def retry_failed(
    campaign_path: Path | str,
    *,
    dry_run: bool = True,
    yes: bool = False,
    backend: Backend = "lsf",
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


def poll(run_dir: Path | str, *, query_lsf: bool = True) -> dict:
    status = refresh_run(run_dir, query_lsf_queue=query_lsf)
    return {"ok": True, "status": status.model_dump()}


def report(
    run_dir: Path | str,
    *,
    log_tail_lines: int = 20,
    query_lsf: bool = True,
) -> dict:
    status = refresh_run(run_dir, query_lsf_queue=query_lsf)
    failed: list[dict] = []
    for trial_dir in RunPaths(Path(run_dir)).trial_dirs():
        trial = Trial.load(trial_dir)
        tpaths = TrialPaths(trial_dir)
        for job in trial.jobs:
            if job.state != "failed":
                continue
            entry: dict = {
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
                log_file = tpaths.log(job.subtrial)
                if log_file.is_file():
                    entry["log_tail"] = tail_lines(log_file, log_tail_lines)
                lsf_log = tpaths.lsf_log(job.subtrial)
                if lsf_log.is_file():
                    entry["lsf_log_path"] = str(lsf_log)
                    entry["lsf_log_tail"] = tail_lines(lsf_log, log_tail_lines)
            failed.append(entry)
    return {"ok": True, "status": status.model_dump(), "failed_jobs": failed}


def resolve_run_dir(
    run_dir: Path | str | None,
    campaign_path: Path | str | None,
) -> Path:
    if run_dir is not None:
        return Path(run_dir)
    if campaign_path is None:
        raise ValueError("Provide --run-dir or --campaign")
    return Campaign.load(campaign_path).run_dir


def export(
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    trees: list[str] | None = None,
    columns: list[str] | None = None,
    float32: bool = True,
    compression: ParquetCompression = "snappy",
    merge: bool = False,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    query_lsf: bool = True,
) -> dict:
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
