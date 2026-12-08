from __future__ import annotations

import csv
import io
import shutil
from pathlib import Path
from subprocess import run

import numpy as np
import yaml

from .model import (
    PARAM_PATTERN,
    Campaign,
    FilePaths,
    Interval,
    JobRecord,
    JobState,
    RunStatus,
    Trial,
    decay_template_parameters,
    load_campaign_from_run,
    load_trial,
    make_trials,
    save_status,
    save_trial,
)
from .util import atomic_write_text, tail_lines


def _axis(bounds: Interval, count: int) -> np.ndarray:
    if count < 1:
        raise ValueError(f"Need at least one grid point; got {count}")
    if count == 1 and bounds.left != bounds.right:
        raise ValueError(
            "If creating only one point, start must equal stop."
        )
    return np.linspace(bounds.left, bounds.right, count)


def sample_parameters(campaign: Campaign) -> list[dict[str, float]]:
    names = list(campaign.parameter_bounds)
    if not names:
        raise ValueError("parameter_bounds must not be empty")
    if campaign.sampling_type == "grid":
        counts = campaign.parameter_grid_counts
        if counts is None or set(counts) != set(names):
            raise ValueError(
                "parameter_grid_counts keys must match parameter_bounds"
            )
        axes = [_axis(campaign.parameter_bounds[n], counts[n]) for n in names]
        grids = np.meshgrid(*axes, indexing="ij")
        stacked = np.column_stack([g.ravel() for g in grids])
        return [dict(zip(names, row.tolist())) for row in stacked]

    if campaign.seed is None:
        raise ValueError("random sampling requires a seed")
    rng = np.random.default_rng(campaign.seed)
    lows = np.array([campaign.parameter_bounds[n].left for n in names])
    highs = np.array([campaign.parameter_bounds[n].right for n in names])
    samples = rng.uniform(lows, highs, size=(campaign.num_trials, len(names)))
    return [dict(zip(names, row.tolist())) for row in samples]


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
    return PARAM_PATTERN.sub(
        lambda m: str(parameter_values[m.group(1)]),
        template,
    )


def write_parameters_csv(path: Path | str, trials: list[Trial]) -> None:
    path = Path(path)
    if not trials:
        atomic_write_text(path, "")
        return
    param_names = sorted(trials[0].parameter_values)
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["trial_num", "num_events", *param_names],
    )
    writer.writeheader()
    for trial in trials:
        writer.writerow(
            {
                "trial_num": trial.trial_num,
                "num_events": trial.num_events,
                **trial.parameter_values,
            }
        )
    atomic_write_text(path, buf.getvalue())


def trial_dirs(run_dir: Path | str) -> list[Path]:
    run_dir = Path(run_dir)
    dirs = [
        child
        for child in run_dir.iterdir()
        if child.is_dir() and child.name.isdigit()
    ]
    return sorted(dirs, key=lambda p: int(p.name))


def setup_campaign(campaign: Campaign, *, exist_ok: bool = False) -> Path:
    campaign = campaign.with_provenance()
    run_dir = campaign.run_dir
    paths = FilePaths(run_dir)

    if run_dir.exists():
        if not exist_ok:
            raise FileExistsError(
                f"Run directory already exists: {run_dir}."
                " Pass exist_ok=True to reuse an identical layout."
            )
        if not paths.campaign.is_file():
            raise FileExistsError(
                f"Run directory exists without campaign.yaml: {run_dir}"
            )
        existing = load_campaign_from_run(run_dir)
        if existing.identity() != campaign.identity():
            raise FileExistsError(
                f"Run directory exists with different campaign: {run_dir}"
            )
        return run_dir

    template = campaign.template_dec_path.read_text(encoding="utf-8")
    trials = make_trials(campaign, sample_parameters(campaign))
    decays = [format_decay(template, t.parameter_values) for t in trials]

    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write_text(
            paths.campaign,
            yaml.safe_dump(
                campaign.to_yaml_dict(absolute_paths=True),
                sort_keys=False,
            ),
        )
        shutil.copy2(campaign.template_dec_path, run_dir / "template.dec")

        for trial, decay_text in zip(trials, decays):
            trial_dir = run_dir / str(trial.trial_num)
            trial_dir.mkdir()
            atomic_write_text(FilePaths(trial_dir).decay, decay_text)
            save_trial(trial, trial_dir)
        write_parameters_csv(paths.parameters, trials)
        save_status(
            RunStatus(
                state="ready",
                run_dir=str(run_dir),
                trials_total=campaign.num_trials,
                trials_ready=campaign.num_trials,
                jobs_total=campaign.jobs_total,
                jobs_ready=campaign.jobs_total,
                message="run directory created",
            ),
            run_dir,
        )
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return run_dir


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


def query_lsf_jobs(job_ids: list[str]) -> dict[str, str] | None:
    """Query LSF status for numeric job IDs; returns None if bjobs unavailable."""
    ids = [jid for jid in job_ids if jid.isdigit()]
    if not ids:
        return {}
    try:
        completed = run(
            ["bjobs", "-noheader", *ids],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None

    states: dict[str, str] = {}
    for line in (completed.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit():
            states[parts[0]] = parts[2]

    stderr_lower = (completed.stderr or "").lower()
    if (
        completed.returncode != 0
        and not states
        and "is not found" not in stderr_lower
        and "no unfinished job found" not in stderr_lower
    ):
        return None
    return states


def refresh_job(
    trial_dir: Path | str,
    job: JobRecord,
    *,
    lsf_states: dict[str, str] | None = None,
) -> JobRecord:
    paths = FilePaths(trial_dir)
    recon = paths.recon(job.subtrial)
    recon_ok = recon.is_file() and recon.stat().st_size > 0
    exit_code = _read_exit_code(paths.exit_code(job.subtrial))
    started = paths.started(job.subtrial).is_file()
    job.exit_code = exit_code
    job.log_path = str(paths.log(job.subtrial))

    if exit_code is not None:
        if exit_code == 0:
            if recon_ok:
                job.state = "complete"
                job.error = None
            else:
                job.state = "failed"
                job.error = (
                    "wrapper exited 0 without non-empty recon output"
                )
        else:
            job.state = "failed"
            job.error = f"wrapper exit code {exit_code}"
        return job

    if job.job_id is None:
        if recon_ok and job.state != "failed":
            job.state = "complete"
            job.error = None
        elif job.state not in ("complete", "failed", "submitted", "running"):
            job.state = "ready"
        return job

    if job.state == "failed":
        return job

    if lsf_states is not None and job.job_id.isdigit():
        stat = lsf_states.get(job.job_id)
        if stat in ("RUN", "USUSP", "SSUSP"):
            job.state = "running"
        elif stat in ("PEND", "PSUSP", "WAIT"):
            job.state = "submitted"
        elif stat == "DONE":
            if recon_ok:
                job.state = "complete"
                job.error = None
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
    elif job.state in ("ready", "submitted"):
        job.state = "submitted"
    return job


def refresh_trial(
    trial_dir: Path | str,
    *,
    lsf_states: dict[str, str] | None = None,
) -> Trial:
    trial_dir = Path(trial_dir)
    trial = load_trial(trial_dir)
    for job in trial.jobs:
        refresh_job(trial_dir, job, lsf_states=lsf_states)
    save_trial(trial, trial_dir)
    return trial


def _trial_state(trial: Trial) -> JobState:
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


def refresh_status(
    run_dir: Path | str,
    *,
    query_lsf: bool = True,
) -> RunStatus:
    run_dir = Path(run_dir)
    campaign = load_campaign_from_run(run_dir)
    dirs = trial_dirs(run_dir)

    lsf_states: dict[str, str] | None = None
    if query_lsf:
        active_ids: list[str] = []
        for trial_dir in dirs:
            trial = load_trial(trial_dir)
            for job in trial.jobs:
                if (
                    job.job_id is not None
                    and job.job_id.isdigit()
                    and job.state not in ("complete", "failed")
                ):
                    active_ids.append(job.job_id)
        if active_ids:
            lsf_states = query_lsf_jobs(active_ids)

    trials = [refresh_trial(d, lsf_states=lsf_states) for d in dirs]

    trial_counts = {
        s: 0 for s in ("ready", "submitted", "running", "failed", "complete")
    }
    job_counts = {s: 0 for s in trial_counts}
    for trial in trials:
        trial_counts[_trial_state(trial)] += 1
        for job in trial.jobs:
            job_counts[job.state] += 1

    if trial_counts["failed"]:
        state: JobState = "failed"
        message = "one or more trials failed"
    elif trial_counts["complete"] == campaign.num_trials and trials:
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
        trials_total=campaign.num_trials,
        trials_complete=trial_counts["complete"],
        trials_failed=trial_counts["failed"],
        trials_running=trial_counts["running"],
        trials_submitted=trial_counts["submitted"],
        trials_ready=trial_counts["ready"],
        jobs_total=campaign.jobs_total,
        jobs_complete=job_counts["complete"],
        jobs_failed=job_counts["failed"],
        jobs_running=job_counts["running"],
        jobs_submitted=job_counts["submitted"],
        jobs_ready=job_counts["ready"],
        message=message,
    )
    save_status(status, run_dir)
    return status


def report_run(
    run_dir: Path | str,
    *,
    log_tail_lines: int = 20,
    query_lsf: bool = True,
) -> dict:
    status = refresh_status(run_dir, query_lsf=query_lsf)
    failed = []
    for trial_dir in trial_dirs(run_dir):
        trial = load_trial(trial_dir)
        paths = FilePaths(trial_dir)
        for job in trial.jobs:
            if job.state == "failed":
                entry: dict = {
                    "trial_num": trial.trial_num,
                    "subtrial": job.subtrial,
                    "job_id": job.job_id,
                    "exit_code": job.exit_code,
                    "log_path": job.log_path,
                    "error": job.error,
                    "retries": job.retries,
                }
                if log_tail_lines > 0:
                    if job.log_path:
                        entry["log_tail"] = tail_lines(
                            job.log_path, log_tail_lines
                        )
                    lsf_log = paths.lsf_log(job.subtrial)
                    if lsf_log.is_file():
                        entry["lsf_log_path"] = str(lsf_log)
                        entry["lsf_log_tail"] = tail_lines(
                            lsf_log, log_tail_lines
                        )
                failed.append(entry)
    return {"status": status.model_dump(), "failed_jobs": failed}
