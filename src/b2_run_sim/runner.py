from __future__ import annotations

import getpass
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from subprocess import TimeoutExpired, run

from .model import (
    Backend,
    Campaign,
    JobRecord,
    JobState,
    RunPaths,
    RunStatus,
    StateCounts,
    Trial,
    TrialPaths,
    atomic_write,
)

BSUB_JOB_RE = re.compile(r"Job <(\d+)> is submitted")
LSF_TIMEOUT_SEC = 30
LSF_RUNNING_STATES = frozenset({"RUN", "USUSP", "SSUSP"})
LSF_PENDING_STATES = frozenset({"PEND", "PSUSP", "WAIT"})
LSF_LIVE_STATES = LSF_RUNNING_STATES | LSF_PENDING_STATES


@dataclass(frozen=True)
class SubmitResult:
    job_id: str | None
    command: str
    dry_run: bool = False
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0


def write_wrapper(
    paths: TrialPaths,
    campaign: Campaign,
    trial: Trial,
    job: JobRecord,
    *,
    attempt: int = 1,
) -> Path:
    """Write an executable bash wrapper running sim + recon for one subtrial."""
    quote = shlex.quote
    subtrial = job.subtrial
    wrapper = paths.wrapper(subtrial)

    exports: list[str] = []
    if job.seed is not None:
        exports.append(f"export B2_RUN_SIM_SEED={quote(str(job.seed))}")
    if campaign.has_steer_params:
        params_file = RunPaths(paths.root.parent).steer_params
        exports.append(
            f"export B2_RUN_SIM_PARAMS_JSON={quote(str(params_file))}"
        )
    keep_line = "true" if campaign.keep_sim else 'rm -f "$SIM_OUT"'

    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        *exports,
        f"LOG={quote(str(paths.log(subtrial)))}",
        f"EXIT_FILE={quote(str(paths.exit_code(subtrial)))}",
        f"STARTED_FILE={quote(str(paths.started(subtrial)))}",
        f"SIM_STEER={quote(str(campaign.sim_steer_path))}",
        f"RECON_STEER={quote(str(campaign.recon_steer_path))}",
        f"DECAY={quote(str(paths.decay))}",
        f"SIM_OUT={quote(str(paths.sim(subtrial)))}",
        f"RECON_OUT={quote(str(paths.recon(subtrial)))}",
        f"NUM_EVENTS={quote(str(trial.events_per_subtrial))}",
        "cleanup() {",
        "  status=$?",
        '  printf "%s\\n" "$status" > "${EXIT_FILE}.tmp"',
        '  mv -f "${EXIT_FILE}.tmp" "$EXIT_FILE"',
        '  exit "$status"',
        "}",
        "trap cleanup EXIT",
        "set -e",
        'rm -f "$RECON_OUT" "$EXIT_FILE"',
        'date -u +"%Y-%m-%dT%H:%M:%SZ" > "$STARTED_FILE"',
        f"printf '\\n=== b2_run_sim attempt {attempt}"
        ' start=%s ===\\n\' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" >>"$LOG"',
        'basf2 "$SIM_STEER" "$DECAY" "$SIM_OUT" "$NUM_EVENTS" >>"$LOG" 2>&1',
        'basf2 "$RECON_STEER" "$SIM_OUT" "$RECON_OUT" >>"$LOG" 2>&1',
        keep_line,
        "",
    ]
    atomic_write(wrapper, "\n".join(lines))
    wrapper.chmod(wrapper.stat().st_mode | 0o111)
    return wrapper


def submit_job(
    wrapper: Path,
    *,
    queue: str,
    lsf_log: Path,
    dry_run: bool = False,
    backend: Backend = "lsf",
) -> SubmitResult:
    """Submit a job wrapper via LSF ``bsub`` or run it locally with ``bash``."""
    if backend == "local":
        parts = ["bash", str(wrapper)]
        command = shlex.join(parts)
        if dry_run:
            return SubmitResult(job_id=None, command=command, dry_run=True)
        proc = run(parts, capture_output=True, text=True, check=False)
        return SubmitResult(
            job_id=f"local-{wrapper.stem}",
            command=command,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            returncode=proc.returncode,
        )

    parts = ["bsub", "-q", queue, "-o", str(lsf_log), str(wrapper)]
    command = shlex.join(parts)
    if dry_run:
        return SubmitResult(job_id=None, command=command, dry_run=True)
    proc = run(
        parts,
        capture_output=True,
        text=True,
        timeout=LSF_TIMEOUT_SEC,
        check=False,
    )
    stdout, stderr = proc.stdout or "", proc.stderr or ""
    match = BSUB_JOB_RE.search(stdout) or BSUB_JOB_RE.search(stderr)
    if proc.returncode != 0 or match is None:
        raise RuntimeError(
            f"bsub failed (exit {proc.returncode}):"
            f" stdout={stdout!r} stderr={stderr!r}"
        )
    return SubmitResult(
        job_id=match.group(1),
        command=command,
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
    )


def query_lsf(job_ids: list[str]) -> dict[str, str] | None:
    """Query LSF status for the current user's numeric job IDs only.

    Uses ``-u <current_user>`` and ``-o "jobid stat"`` so LSF never queries
    other users' jobs and never emits usernames or hostnames.
    """
    id_set = {jid for jid in job_ids if jid.isdigit()}
    if not id_set:
        return {}
    try:
        proc = run(
            [
                "bjobs",
                "-a",
                "-o",
                "jobid stat",
                "-noheader",
                "-u",
                getpass.getuser(),
            ],
            capture_output=True,
            text=True,
            timeout=LSF_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, TimeoutExpired):
        return None

    states: dict[str, str] = {}
    for line in (proc.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[0] in id_set:
            states[parts[0]] = parts[1]

    stderr_lower = (proc.stderr or "").lower()
    if (
        proc.returncode != 0
        and not states
        and "is not found" not in stderr_lower
        and "no unfinished job found" not in stderr_lower
        and "no job found" not in stderr_lower
    ):
        return None
    return states


def _read_exit_code(path: Path) -> int | None:
    """Read an integer exit code from a job's exit file, or None if absent."""
    if not path.is_file():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def refresh_job_status(
    paths: TrialPaths,
    job: JobRecord,
    *,
    lsf_states: dict[str, str] | None = None,
) -> JobRecord:
    """Reconcile one job's state from exit/output files and optional LSF status."""
    subtrial = job.subtrial
    recon = paths.recon(subtrial)
    recon_ok = recon.is_file() and recon.stat().st_size > 0
    exit_code = _read_exit_code(paths.exit_code(subtrial))
    started = paths.started(subtrial).is_file()

    job.exit_code = exit_code
    job.log_path = str(paths.log(subtrial))

    if exit_code is not None:
        if exit_code == 0 and recon_ok:
            job.state, job.error = "complete", None
        elif exit_code == 0:
            job.state = "failed"
            job.error = "wrapper exited 0 without non-empty recon output"
        else:
            job.state = "failed"
            job.error = f"wrapper exit code {exit_code}"
        return job

    if job.job_id is None:
        if recon_ok and job.state != "failed":
            job.state, job.error = "complete", None
        return job

    if job.state == "failed":
        return job

    if lsf_states is not None and job.job_id.isdigit():
        stat = lsf_states.get(job.job_id)
        if stat in LSF_RUNNING_STATES:
            job.state = "running"
        elif stat in LSF_PENDING_STATES:
            job.state = "submitted"
        elif stat == "DONE":
            if recon_ok:
                job.state, job.error = "complete", None
            else:
                job.state = "failed"
                job.error = "LSF job DONE without non-empty recon output"
        elif stat in ("EXIT", "ZOMBI"):
            job.state = "failed"
            job.error = f"LSF job ended with status {stat}"
        else:
            job.state = "failed"
            job.error = "LSF job no longer in queue without exit code"
        return job

    if started:
        job.state = "running"
    elif job.state == "ready":
        job.state = "submitted"
    return job


def active_job_ids(run_dir: Path | str) -> list[str]:
    """Return sorted numeric LSF job IDs currently submitted/running in a run."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return []
    job_ids = {
        job.job_id
        for _, _, job in RunPaths(run_path).iter_jobs()
        if job.state in ("submitted", "running")
        and job.job_id
        and job.job_id.isdigit()
    }
    return sorted(job_ids)


def refresh_run_status(
    run_dir: Path | str,
    *,
    query_lsf_queue: bool = True,
) -> RunStatus:
    """Reconcile all trial job records, persist ``status.json``, and return it."""
    run_paths = RunPaths(Path(run_dir))
    campaign = Campaign.from_run(run_paths.root)
    trial_dirs = run_paths.trial_dirs()
    trials = [Trial.load(trial_dir) for trial_dir in trial_dirs]

    lsf_states: dict[str, str] | None = None
    if query_lsf_queue:
        active_ids = [
            job.job_id
            for trial in trials
            for job in trial.jobs
            if job.job_id
            and job.job_id.isdigit()
            and job.state not in ("complete", "failed")
        ]
        if active_ids:
            lsf_states = query_lsf(active_ids)

    for trial_dir, trial in zip(trial_dirs, trials):
        trial_paths = TrialPaths(trial_dir)
        before = trial.model_dump()
        for job in trial.jobs:
            refresh_job_status(trial_paths, job, lsf_states=lsf_states)
        if trial.model_dump() != before:
            trial.save(trial_dir)

    trial_counts = StateCounts.from_states(
        (trial.state for trial in trials), total=campaign.num_trials
    )
    job_counts = StateCounts.from_states(
        (job.state for trial in trials for job in trial.jobs),
        total=campaign.jobs_total,
    )

    if trial_counts.failed:
        state: JobState = "failed"
        message = "one or more trials failed"
    elif trials and trial_counts.complete == campaign.num_trials:
        state, message = "complete", "all trials complete"
    elif trial_counts.running:
        state, message = "running", "jobs running"
    elif trial_counts.submitted:
        state, message = "submitted", "jobs submitted"
    else:
        state, message = "ready", "ready to submit"

    status = RunStatus(
        state=state,
        run_dir=str(run_paths.root),
        trials=trial_counts,
        jobs=job_counts,
        message=message,
    )
    status.save(run_paths.root)
    return status
