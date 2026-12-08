from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from subprocess import run
from time import sleep

from .layout import refresh_status, trial_dirs
from .model import (
    Campaign,
    FilePaths,
    decay_template_parameters,
    load_campaign_from_run,
    load_trial,
    save_trial,
)

BSUB_JOB_RE = re.compile(r"Job <(\d+)> is submitted")


@dataclass
class SubmitResult:
    job_id: str | None
    command: str
    dry_run: bool = False
    stdout: str = ""
    stderr: str = ""


def submit_wrapper(
    wrapper_path: Path | str,
    *,
    queue: str,
    log_path: Path | str | None = None,
    dry_run: bool = False,
    backend: str = "lsf",
) -> SubmitResult:
    wrapper_path = Path(wrapper_path)
    backend = backend.lower()
    if backend == "local":
        command = f"bash {wrapper_path}"
        if dry_run:
            return SubmitResult(job_id=None, command=command, dry_run=True)
        completed = run(
            ["bash", str(wrapper_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "local job failed"
                f" (exit {completed.returncode}):"
                f" stderr={completed.stderr!r}"
            )
        return SubmitResult(
            job_id=f"local-{wrapper_path.stem}",
            command=command,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )

    if backend != "lsf":
        raise ValueError(f"Unknown submitter backend: {backend!r}")

    parts = ["bsub", "-q", queue]
    if log_path is not None:
        parts.extend(["-o", str(log_path)])
    parts.append(str(wrapper_path))
    command = " ".join(parts)
    if dry_run:
        return SubmitResult(job_id=None, command=command, dry_run=True)
    completed = run(parts, capture_output=True, text=True, check=False)
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    match = BSUB_JOB_RE.search(stdout) or BSUB_JOB_RE.search(stderr)
    if completed.returncode != 0 or match is None:
        raise RuntimeError(
            "bsub failed"
            f" (exit {completed.returncode}):"
            f" stdout={stdout!r} stderr={stderr!r}"
        )
    return SubmitResult(
        job_id=match.group(1),
        command=command,
        stdout=stdout,
        stderr=stderr,
    )


def format_decay(template: str, parameter_values: dict[str, float]) -> str:
    template_params = decay_template_parameters(template)
    missing_in_template = set(parameter_values) - template_params
    if missing_in_template:
        raise ValueError(
            "Parameter name not found in decay file string:"
            f" {sorted(missing_in_template)}"
        )
    missing_values = template_params - set(parameter_values)
    if missing_values:
        raise ValueError(
            "Not all decay file parameters were specified:"
            f" {sorted(missing_values)}"
        )
    return template.format(**parameter_values)


def write_job_wrapper(
    *,
    wrapper_path: Path | str,
    sim_steer_file_path: Path | str,
    recon_steer_file_path: Path | str,
    decay_file_path: Path | str,
    sim_file_path: Path | str,
    recon_file_path: Path | str,
    log_file_path: Path | str,
    exit_code_path: Path | str,
    num_events: int,
    keep_sim: bool,
    seed: int | None = None,
) -> Path:
    wrapper_path = Path(wrapper_path)
    seed_export = ""
    if seed is not None:
        seed_export = f'export B2_RUN_SIM_SEED="{seed}"\n'
    keep_line = "true" if keep_sim else f'rm -f "{sim_file_path}"'
    script = f"""#!/usr/bin/env bash
set -u
{seed_export}LOG="{log_file_path}"
EXIT_FILE="{exit_code_path}"
cleanup() {{
  status=$?
  echo "$status" > "$EXIT_FILE"
  exit "$status"
}}
trap cleanup EXIT
set -e
basf2 "{sim_steer_file_path}" "{decay_file_path}" "{sim_file_path}" {num_events} >>"$LOG" 2>&1
basf2 "{recon_steer_file_path}" "{sim_file_path}" "{recon_file_path}" >>"$LOG" 2>&1
{keep_line}
"""
    wrapper_path.write_text(script, encoding="utf-8")
    wrapper_path.chmod(wrapper_path.stat().st_mode | 0o111)
    return wrapper_path


def _iter_actionable_jobs(run_dir: Path, *, only_failed: bool = False):
    for trial_dir in trial_dirs(run_dir):
        trial = load_trial(trial_dir)
        paths = FilePaths(trial_dir)
        for job in trial.jobs:
            if only_failed:
                actionable = job.state == "failed"
            else:
                actionable = job.state in ("ready", "failed")
            if not actionable:
                continue
            yield trial_dir, trial, paths, job


def submit_campaign(
    campaign: Campaign,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    backend: str = "lsf",
    batch_size: int = 200,
    batch_wait_sec: int = 30,
    job_wait_sec: float = 0.1,
    verbose: bool = True,
) -> dict:
    """Submit ready/failed jobs for a campaign's run directory."""
    if not dry_run and not yes:
        raise RuntimeError(
            "Refusing to submit without yes=True"
            " (or pass dry_run=True to plan only)."
        )

    run_dir = campaign.run_dir
    # Prefer the run-dir snapshot when present (absolute paths).
    if (run_dir / "campaign.yaml").is_file():
        campaign = load_campaign_from_run(run_dir)

    planned = list(_iter_actionable_jobs(run_dir, only_failed=only_failed))
    if campaign.max_jobs is not None and len(planned) > campaign.max_jobs:
        raise RuntimeError(
            f"Refusing to submit {len(planned)} jobs;"
            f" max_jobs={campaign.max_jobs}"
        )

    template = campaign.template_dec_path.read_text(encoding="utf-8")
    results = []
    submitted = 0
    for trial_dir, trial, paths, job in planned:
        wrapper_path = paths.wrapper(job.subtrial)
        if not dry_run:
            paths.decay.write_text(
                format_decay(template, trial.parameter_values),
                encoding="utf-8",
            )
            write_job_wrapper(
                wrapper_path=wrapper_path,
                sim_steer_file_path=campaign.sim_steer_path,
                recon_steer_file_path=campaign.recon_steer_path,
                decay_file_path=paths.decay,
                sim_file_path=paths.sim(job.subtrial),
                recon_file_path=paths.recon(job.subtrial),
                log_file_path=paths.log(job.subtrial),
                exit_code_path=paths.exit_code(job.subtrial),
                num_events=trial.num_events_per_subtrial,
                keep_sim=campaign.keep_sim,
                seed=job.seed,
            )
            exit_path = paths.exit_code(job.subtrial)
            if exit_path.exists():
                exit_path.unlink()

        result = submit_wrapper(
            wrapper_path,
            queue=campaign.queue,
            log_path=paths.log(job.subtrial).with_suffix(".lsf.out"),
            dry_run=dry_run,
            backend=backend,
        )
        results.append(
            {
                "trial_num": trial.trial_num,
                "subtrial": job.subtrial,
                "command": result.command,
                "job_id": result.job_id,
                "dry_run": result.dry_run,
            }
        )
        if verbose:
            print(
                f"{'[dry-run] ' if dry_run else ''}"
                f"trial={trial.trial_num} subtrial={job.subtrial}"
                f" job_id={result.job_id} cmd={result.command}"
            )
        if not dry_run:
            job.state = "submitted"
            job.job_id = result.job_id
            job.log_path = str(paths.log(job.subtrial))
            job.wrapper_path = str(wrapper_path)
            job.exit_code = None
            job.error = None
            if only_failed or job.retries:
                job.retries += 1
            save_trial(trial, trial_dir)
            submitted += 1
            sleep(job_wait_sec)
            if submitted % batch_size == 0:
                sleep(batch_wait_sec)

    status = refresh_status(run_dir)
    return {
        "dry_run": dry_run,
        "planned_jobs": len(planned),
        "submitted_jobs": 0 if dry_run else submitted,
        "jobs": results,
        "status": status.model_dump(),
    }
