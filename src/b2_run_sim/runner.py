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
    q = shlex.quote
    i = job.subtrial
    wrapper = paths.wrapper(i)

    exports: list[str] = []
    if job.seed is not None:
        exports.append(f"export B2_RUN_SIM_SEED={q(str(job.seed))}")
    if campaign.sim_params or campaign.recon_params:
        params_file = RunPaths(paths.root.parent).steer_params
        exports.append(f"export B2_RUN_SIM_PARAMS_JSON={q(str(params_file))}")
    keep_line = "true" if campaign.keep_sim else 'rm -f "$SIM_OUT"'

    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        *exports,
        f"LOG={q(str(paths.log(i)))}",
        f"EXIT_FILE={q(str(paths.exit_code(i)))}",
        f"STARTED_FILE={q(str(paths.started(i)))}",
        f"SIM_STEER={q(str(campaign.sim_steer_path))}",
        f"RECON_STEER={q(str(campaign.recon_steer_path))}",
        f"DECAY={q(str(paths.decay))}",
        f"SIM_OUT={q(str(paths.sim(i)))}",
        f"RECON_OUT={q(str(paths.recon(i)))}",
        f"NUM_EVENTS={q(str(trial.events_per_subtrial))}",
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
    if not path.is_file():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def refresh_job(
    paths: TrialPaths,
    job: JobRecord,
    *,
    lsf_states: dict[str, str] | None = None,
) -> JobRecord:
    i = job.subtrial
    recon = paths.recon(i)
    recon_ok = recon.is_file() and recon.stat().st_size > 0
    exit_code = _read_exit_code(paths.exit_code(i))
    started = paths.started(i).is_file()

    job.exit_code = exit_code
    job.log_path = str(paths.log(i))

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
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return []
    jids: set[str] = set()
    for tdir in RunPaths(rdir).trial_dirs():
        if TrialPaths(tdir).metadata.is_file():
            for job in Trial.load(tdir).jobs:
                jid = job.job_id or ""
                if job.state in ("submitted", "running") and jid.isdigit():
                    jids.add(jid)
    return sorted(jids)


def refresh_run(
    run_dir: Path | str,
    *,
    query_lsf_queue: bool = True,
) -> RunStatus:
    run_paths = RunPaths(Path(run_dir))
    campaign = Campaign.from_run(run_paths.root)
    dirs = run_paths.trial_dirs()
    trials = [Trial.load(d) for d in dirs]

    lsf_states: dict[str, str] | None = None
    if query_lsf_queue:
        active_ids = [
            j.job_id
            for t in trials
            for j in t.jobs
            if j.job_id
            and j.job_id.isdigit()
            and j.state not in ("complete", "failed")
        ]
        if active_ids:
            lsf_states = query_lsf(active_ids)

    for trial_dir, trial in zip(dirs, trials):
        tpaths = TrialPaths(trial_dir)
        before = trial.model_dump()
        for job in trial.jobs:
            refresh_job(tpaths, job, lsf_states=lsf_states)
        if trial.model_dump() != before:
            trial.save(trial_dir)

    t_counts = StateCounts.from_states(
        (t.state for t in trials), total=campaign.num_trials
    )
    j_counts = StateCounts.from_states(
        (j.state for t in trials for j in t.jobs), total=campaign.jobs_total
    )

    if t_counts.failed:
        state: JobState = "failed"
        message = "one or more trials failed"
    elif trials and t_counts.complete == campaign.num_trials:
        state, message = "complete", "all trials complete"
    elif t_counts.running:
        state, message = "running", "jobs running"
    elif t_counts.submitted:
        state, message = "submitted", "jobs submitted"
    else:
        state, message = "ready", "ready to submit"

    status = RunStatus(
        state=state,
        run_dir=str(run_paths.root),
        trials=t_counts,
        jobs=j_counts,
        message=message,
    )
    status.save(run_paths.root)
    return status
