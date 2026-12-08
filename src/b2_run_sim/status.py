from __future__ import annotations

from pathlib import Path

from .config import (
    FilePaths,
    JobRecord,
    JobState,
    RunStatus,
    TrialMetadata,
    load_run_metadata,
    load_trial_metadata,
    save_metadata_to_dir,
)


def trial_dirs(run_dir: Path | str) -> list[Path]:
    run_dir = Path(run_dir)
    dirs = [
        child
        for child in run_dir.iterdir()
        if child.is_dir() and child.name.isdigit()
    ]
    return sorted(dirs, key=lambda p: int(p.name))


def _read_exit_code(path: Path) -> int | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def refresh_job_record(
    trial_dir: Path | str,
    job: JobRecord,
) -> JobRecord:
    paths = FilePaths(trial_dir)
    recon = paths.recon(job.subtrial)
    exit_code = _read_exit_code(paths.exit_code(job.subtrial))
    job.exit_code = exit_code
    job.log_path = str(paths.log(job.subtrial))

    if recon.is_file() and (exit_code is None or exit_code == 0):
        job.state = "complete"
        job.error = None
        return job

    if exit_code is not None and exit_code != 0:
        job.state = "failed"
        job.error = f"wrapper exit code {exit_code}"
        return job

    if job.job_id is not None and job.state in (
        "submitted",
        "running",
        "ready",
        "failed",
    ):
        # Without live LSF queries, treat known submissions without
        # outputs as running/submitted.
        if job.state == "ready":
            job.state = "submitted"
        elif job.state != "failed":
            job.state = "running" if recon.exists() is False else job.state
        return job

    if job.state not in ("complete", "failed", "submitted", "running"):
        job.state = "ready"
    return job


def refresh_trial_metadata(trial_dir: Path | str) -> TrialMetadata:
    trial_dir = Path(trial_dir)
    trial = load_trial_metadata(trial_dir)
    for job in trial.jobs:
        refresh_job_record(trial_dir, job)
    save_metadata_to_dir(trial, trial_dir, overwrite=True)
    return trial


def _trial_aggregate_state(trial: TrialMetadata) -> JobState:
    states = {job.state for job in trial.jobs}
    if states == {"complete"}:
        return "complete"
    if "failed" in states:
        return "failed"
    if "running" in states:
        return "running"
    if "submitted" in states:
        return "submitted"
    return "ready"


def refresh_run_status(run_dir: Path | str) -> RunStatus:
    run_dir = Path(run_dir)
    run_metadata = load_run_metadata(run_dir)
    trials = [refresh_trial_metadata(d) for d in trial_dirs(run_dir)]

    trial_counts = {
        "ready": 0,
        "submitted": 0,
        "running": 0,
        "failed": 0,
        "complete": 0,
    }
    job_counts = {
        "ready": 0,
        "submitted": 0,
        "running": 0,
        "failed": 0,
        "complete": 0,
    }
    for trial in trials:
        trial_counts[_trial_aggregate_state(trial)] += 1
        for job in trial.jobs:
            job_counts[job.state] += 1

    if trial_counts["failed"]:
        state: JobState = "failed"
        message = "one or more trials failed"
    elif trial_counts["complete"] == run_metadata.num_trials and trials:
        state = "complete"
        message = "all trials complete"
    elif trial_counts["running"]:
        state = "running"
        message = "jobs running"
    elif trial_counts["submitted"]:
        state = "submitted"
        message = "jobs submitted"
    else:
        state = "ready"
        message = "ready to submit"

    status = RunStatus(
        state=state,
        run_dir=str(run_dir),
        trials_total=run_metadata.num_trials,
        trials_complete=trial_counts["complete"],
        trials_failed=trial_counts["failed"],
        trials_running=trial_counts["running"],
        trials_submitted=trial_counts["submitted"],
        trials_ready=trial_counts["ready"],
        jobs_total=(
            run_metadata.num_trials * run_metadata.num_subtrials_per_trial
        ),
        jobs_complete=job_counts["complete"],
        jobs_failed=job_counts["failed"],
        jobs_running=job_counts["running"],
        jobs_submitted=job_counts["submitted"],
        jobs_ready=job_counts["ready"],
        message=message,
    )
    save_metadata_to_dir(status, run_dir, overwrite=True)
    return status


def report_run(run_dir: Path | str) -> dict:
    status = refresh_run_status(run_dir)
    run_dir = Path(run_dir)
    failed = []
    for trial_dir in trial_dirs(run_dir):
        trial = load_trial_metadata(trial_dir)
        for job in trial.jobs:
            if job.state == "failed":
                failed.append(
                    {
                        "trial_num": trial.trial_num,
                        "subtrial": job.subtrial,
                        "job_id": job.job_id,
                        "exit_code": job.exit_code,
                        "log_path": job.log_path,
                        "error": job.error,
                        "retries": job.retries,
                    }
                )
    return {
        "status": status.__dict__,
        "failed_jobs": failed,
    }
