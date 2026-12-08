from __future__ import annotations

import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from subprocess import run
from time import sleep

from .layout import format_decay, refresh_status, trial_dirs
from .model import (
    Campaign,
    FilePaths,
    load_campaign_from_run,
    load_trial,
    save_trial,
)
from .util import atomic_write_text

BSUB_JOB_RE = re.compile(r"Job <(\d+)> is submitted")


@dataclass
class SubmitResult:
    job_id: str | None
    command: str
    dry_run: bool = False
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0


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
        parts = ["bash", str(wrapper_path)]
        command = shlex.join(parts)
        if dry_run:
            return SubmitResult(job_id=None, command=command, dry_run=True)
        completed = run(
            parts,
            capture_output=True,
            text=True,
            check=False,
        )
        return SubmitResult(
            job_id=f"local-{wrapper_path.stem}",
            command=command,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            returncode=completed.returncode,
        )

    if backend != "lsf":
        raise ValueError(f"Unknown submitter backend: {backend!r}")

    parts = ["bsub", "-q", queue]
    if log_path is not None:
        parts.extend(["-o", str(log_path)])
    parts.append(str(wrapper_path))
    command = shlex.join(parts)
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
        returncode=completed.returncode,
    )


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
    started_path: Path | str | None = None,
    attempt: int = 1,
    basf2_release: str | None = None,
    globaltag: str | None = None,
    background_overlay: str | None = None,
) -> Path:
    wrapper_path = Path(wrapper_path)
    q = shlex.quote

    exports: list[str] = []
    for env_name, env_val in (
        ("B2_RUN_SIM_SEED", None if seed is None else str(seed)),
        ("B2_RUN_SIM_RELEASE", basf2_release),
        ("B2_RUN_SIM_GLOBALTAG", globaltag),
        ("B2_RUN_SIM_BG_OVERLAY", background_overlay),
    ):
        if env_val is not None:
            exports.append(f"export {env_name}={q(env_val)}")
    export_block = ("\n".join(exports) + "\n") if exports else ""

    started_block = ""
    if started_path is not None:
        started_block = (
            f"STARTED_FILE={q(str(started_path))}\n"
            'date -u +"%Y-%m-%dT%H:%M:%SZ" > "$STARTED_FILE"\n'
        )

    keep_line = "true" if keep_sim else 'rm -f "$SIM_OUT"'
    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        f"{export_block}LOG={q(str(log_file_path))}",
        f"EXIT_FILE={q(str(exit_code_path))}",
        f"SIM_STEER={q(str(sim_steer_file_path))}",
        f"RECON_STEER={q(str(recon_steer_file_path))}",
        f"DECAY={q(str(decay_file_path))}",
        f"SIM_OUT={q(str(sim_file_path))}",
        f"RECON_OUT={q(str(recon_file_path))}",
        f"NUM_EVENTS={q(str(num_events))}",
        "cleanup() {",
        "  status=$?",
        '  printf "%s\\n" "$status" > "${EXIT_FILE}.tmp"',
        '  mv -f "${EXIT_FILE}.tmp" "$EXIT_FILE"',
        '  exit "$status"',
        "}",
        "trap cleanup EXIT",
        "set -e",
        'rm -f "$RECON_OUT" "$EXIT_FILE"',
        f"{started_block}printf '\\n=== b2_run_sim attempt {attempt}"
        ' start=%s ===\\n\' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" >>"$LOG"',
        'basf2 "$SIM_STEER" "$DECAY" "$SIM_OUT" "$NUM_EVENTS" >>"$LOG" 2>&1',
        'basf2 "$RECON_STEER" "$SIM_OUT" "$RECON_OUT" >>"$LOG" 2>&1',
        keep_line,
        "",
    ]
    atomic_write_text(wrapper_path, "\n".join(lines))
    wrapper_path.chmod(wrapper_path.stat().st_mode | 0o111)
    return wrapper_path


def _iter_actionable_jobs(
    run_dir: Path,
    *,
    only_failed: bool = False,
    max_retries: int | None = None,
):
    skipped_max_retries = 0
    actionable_jobs = []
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
            if (
                job.state == "failed"
                and max_retries is not None
                and job.retries >= max_retries
            ):
                skipped_max_retries += 1
                continue
            actionable_jobs.append((trial_dir, trial, paths, job))
    return actionable_jobs, skipped_max_retries


def submit_campaign(
    campaign: Campaign,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    backend: str = "lsf",
    limit: int | None = None,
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
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when set")

    run_dir = campaign.run_dir
    # Prefer the run-dir snapshot when present (absolute paths).
    if (run_dir / "campaign.yaml").is_file():
        campaign = load_campaign_from_run(run_dir)

    planned, skipped_max_retries = _iter_actionable_jobs(
        run_dir,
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

    template = campaign.template_dec_path.read_text(encoding="utf-8")
    results = []
    submitted = 0
    is_local = backend.lower() == "local"

    try:
        for idx, (trial_dir, trial, paths, job) in enumerate(planned):
            wrapper_path = paths.wrapper(job.subtrial)
            was_failed = job.state == "failed"
            next_attempt = job.retries + (2 if was_failed else 1)

            if not dry_run:
                if not paths.decay.is_file():
                    atomic_write_text(
                        paths.decay,
                        format_decay(template, trial.parameter_values),
                    )
                for stale in (
                    paths.exit_code(job.subtrial),
                    paths.started(job.subtrial),
                    paths.recon(job.subtrial),
                ):
                    stale.unlink(missing_ok=True)
                write_job_wrapper(
                    wrapper_path=wrapper_path,
                    sim_steer_file_path=campaign.sim_steer_path,
                    recon_steer_file_path=campaign.recon_steer_path,
                    decay_file_path=paths.decay,
                    sim_file_path=paths.sim(job.subtrial),
                    recon_file_path=paths.recon(job.subtrial),
                    log_file_path=paths.log(job.subtrial),
                    exit_code_path=paths.exit_code(job.subtrial),
                    started_path=paths.started(job.subtrial),
                    num_events=trial.num_events_per_subtrial,
                    keep_sim=campaign.keep_sim,
                    seed=job.seed,
                    attempt=next_attempt,
                    basf2_release=campaign.basf2_release,
                    globaltag=campaign.globaltag,
                    background_overlay=campaign.background_overlay,
                )

            result = submit_wrapper(
                wrapper_path,
                queue=campaign.queue,
                log_path=paths.lsf_log(job.subtrial),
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
                prefix = "[dry-run] " if dry_run else ""
                print(
                    f"{prefix}trial={trial.trial_num} subtrial={job.subtrial}"
                    f" job_id={result.job_id} cmd={result.command}",
                    file=sys.stderr,
                )
            if not dry_run:
                job.job_id = result.job_id
                job.log_path = str(paths.log(job.subtrial))
                job.wrapper_path = str(wrapper_path)
                if was_failed:
                    job.retries += 1
                if is_local and result.returncode != 0:
                    job.state = "failed"
                    job.exit_code = result.returncode
                    job.error = (
                        f"local job failed (exit {result.returncode})"
                    )
                else:
                    job.state = "submitted"
                    job.exit_code = None
                    job.error = None
                save_trial(trial, trial_dir)
                submitted += 1
                has_more = idx + 1 < len(planned)
                if not is_local and has_more:
                    sleep(job_wait_sec)
                    if submitted % batch_size == 0:
                        sleep(batch_wait_sec)
    finally:
        status = refresh_status(run_dir, query_lsf=False)

    return {
        "dry_run": dry_run,
        "planned_jobs": len(planned),
        "submitted_jobs": 0 if dry_run else submitted,
        "skipped_max_retries": skipped_max_retries,
        "jobs": results,
        "status": status.model_dump(),
    }
