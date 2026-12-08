from __future__ import annotations

from pathlib import Path
from time import sleep

from .campaign import CampaignConfig, decay_template_parameters
from .config import (
    FilePaths,
    load_run_metadata,
    load_trial_metadata,
    save_metadata_to_dir,
)
from .status import refresh_run_status, trial_dirs
from .submitter import Submitter, get_submitter


def read_dec_file(path: Path | str) -> str:
    return Path(path).read_text(encoding="utf-8")


def format_template_dec_file_string(
    str_: str, parameter_values: dict[str, float]
) -> str:
    template_params = decay_template_parameters(str_)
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
    return str_.format(**parameter_values)


def format_template_dec_file(
    path: Path | str, parameter_values: dict[str, float]
) -> str:
    return format_template_dec_file_string(
        read_dec_file(path), parameter_values
    )


def write_formatted_dec_file(
    formatted_dec_file_path: Path | str,
    template_dec_file_path: Path | str,
    parameter_values: dict[str, float],
) -> None:
    text = format_template_dec_file(
        template_dec_file_path, parameter_values
    )
    Path(formatted_dec_file_path).write_text(text, encoding="utf-8")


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
    """
    Write a bash wrapper that runs sim then recon and records exit status.

    Steering contract (unchanged):
      basf2 sim_steer decay out n_events
      basf2 recon_steer sim out
    """
    wrapper_path = Path(wrapper_path)
    seed_export = ""
    if seed is not None:
        # Available to steers that choose to read it; not required.
        seed_export = f'export B2_RUN_SIM_SEED="{seed}"\n'

    keep_line = (
        "true"
        if keep_sim
        else f'rm -f "{sim_file_path}"'
    )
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


def _iter_actionable_jobs(
    run_dir: Path,
    *,
    only_failed: bool = False,
):
    for trial_dir in trial_dirs(run_dir):
        trial = load_trial_metadata(trial_dir)
        paths = FilePaths(trial_dir)
        for job in trial.jobs:
            if only_failed:
                actionable = job.state == "failed"
            else:
                actionable = job.state in ("ready", "failed")
            if not actionable:
                continue
            if paths.recon(job.subtrial).is_file() and job.state == "complete":
                continue
            yield trial_dir, trial, paths, job


def submit_jobs(
    run_dir: Path | str,
    sim_steer_file_path: Path | str | None = None,
    recon_steer_file_path: Path | str | None = None,
    template_dec_file_path: Path | str | None = None,
    *,
    queue: str | None = None,
    keep_sim: bool | None = None,
    max_jobs: int | None = None,
    batch_size: int = 200,
    batch_wait_sec: int = 30,
    job_wait_sec: float = 0.1,
    submitter: Submitter | str = "lsf",
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    verbose: bool = True,
    debug: bool | None = None,
) -> dict:
    """
    Submit incomplete (or failed) jobs for an existing run directory.

    Dry-run is the default. Pass dry_run=False and yes=True to submit.
    ``debug=True`` is accepted as an alias of dry_run for compatibility.
    """
    if debug is not None:
        dry_run = bool(debug)

    run_dir = Path(run_dir)
    run_metadata = load_run_metadata(run_dir)
    sim_steer_file_path = Path(
        sim_steer_file_path or run_metadata.sim_steer_file
    )
    recon_steer_file_path = Path(
        recon_steer_file_path or run_metadata.recon_steer_file
    )
    template_dec_file_path = Path(
        template_dec_file_path or run_metadata.template_dec_file
    )
    queue = queue or run_metadata.queue
    keep_sim = run_metadata.keep_sim if keep_sim is None else keep_sim
    if max_jobs is None:
        max_jobs = run_metadata.max_jobs

    if not dry_run and not yes:
        raise RuntimeError(
            "Refusing to submit without yes=True"
            " (or pass dry_run=True to plan only)."
        )

    if isinstance(submitter, str):
        submitter = get_submitter(submitter)

    planned = list(
        _iter_actionable_jobs(run_dir, only_failed=only_failed)
    )
    if max_jobs is not None and len(planned) > max_jobs:
        raise RuntimeError(
            f"Refusing to submit {len(planned)} jobs;"
            f" max_jobs={max_jobs}"
        )

    results = []
    submitted = 0
    for trial_dir, trial, paths, job in planned:
        wrapper_path = paths.wrapper(job.subtrial)
        if not dry_run:
            write_formatted_dec_file(
                paths.decay,
                template_dec_file_path,
                trial.parameter_values,
            )
            write_job_wrapper(
                wrapper_path=wrapper_path,
                sim_steer_file_path=sim_steer_file_path,
                recon_steer_file_path=recon_steer_file_path,
                decay_file_path=paths.decay,
                sim_file_path=paths.sim(job.subtrial),
                recon_file_path=paths.recon(job.subtrial),
                log_file_path=paths.log(job.subtrial),
                exit_code_path=paths.exit_code(job.subtrial),
                num_events=trial.num_events_per_subtrial,
                keep_sim=keep_sim,
                seed=job.seed,
            )
            exit_path = paths.exit_code(job.subtrial)
            if exit_path.exists():
                exit_path.unlink()

        result = submitter.submit(
            wrapper_path,
            queue=queue,
            log_path=paths.log(job.subtrial).with_suffix(".lsf.out"),
            dry_run=dry_run,
        )
        job_update = {
            "trial_num": trial.trial_num,
            "subtrial": job.subtrial,
            "command": result.command,
            "job_id": result.job_id,
            "dry_run": result.dry_run,
        }
        results.append(job_update)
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
            save_metadata_to_dir(trial, trial_dir, overwrite=True)
            submitted += 1
            sleep(job_wait_sec)
            if submitted % batch_size == 0:
                sleep(batch_wait_sec)

    status = refresh_run_status(run_dir)
    return {
        "dry_run": dry_run,
        "planned_jobs": len(planned),
        "submitted_jobs": 0 if dry_run else submitted,
        "jobs": results,
        "status": status.__dict__,
    }


def submit_from_campaign(
    campaign: CampaignConfig,
    *,
    dry_run: bool = True,
    yes: bool = False,
    only_failed: bool = False,
    submitter: Submitter | str = "lsf",
    verbose: bool = True,
) -> dict:
    return submit_jobs(
        campaign.run_dir,
        sim_steer_file_path=campaign.sim_steer_path,
        recon_steer_file_path=campaign.recon_steer_path,
        template_dec_file_path=campaign.template_dec_path,
        queue=campaign.queue,
        keep_sim=campaign.keep_sim,
        max_jobs=campaign.max_jobs,
        dry_run=dry_run,
        yes=yes,
        only_failed=only_failed,
        submitter=submitter,
        verbose=verbose,
    )
