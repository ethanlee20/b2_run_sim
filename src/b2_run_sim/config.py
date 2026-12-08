from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from math import prod
from typing import Literal

from .util import (
    Interval,
    load_json,
    save_dataclass_to_json_file,
    safer_convert_to_int,
)

JobState = Literal[
    "ready",
    "submitted",
    "running",
    "failed",
    "complete",
]

AGGREGATE_STATES = (
    "ready",
    "submitted",
    "running",
    "failed",
    "complete",
)


@dataclass
class Filenames:
    metadata: str = "metadata.json"
    status: str = "status.json"
    parameters: str = "parameters.csv"
    decay: str = "decay.dec"
    campaign: str = "campaign.yaml"

    def recon(self, subtrial: int) -> str:
        return f"recon_{subtrial}.root"

    def sim(self, subtrial: int) -> str:
        return f"sim_{subtrial}.root"

    def log(self, subtrial: int) -> str:
        return f"log_{subtrial}.log"

    def wrapper(self, subtrial: int) -> str:
        return f"job_{subtrial}.sh"

    def exit_code(self, subtrial: int) -> str:
        return f"exit_{subtrial}.txt"


@dataclass
class FilePaths:
    dir_: Path | str

    def __post_init__(self):
        self.dir_ = Path(self.dir_)
        names = Filenames()
        self.metadata = self.dir_ / names.metadata
        self.status = self.dir_ / names.status
        self.parameters = self.dir_ / names.parameters
        self.decay = self.dir_ / names.decay
        self.campaign = self.dir_ / names.campaign

    def recon(self, subtrial: int) -> Path:
        return self.dir_ / Filenames().recon(subtrial)

    def sim(self, subtrial: int) -> Path:
        return self.dir_ / Filenames().sim(subtrial)

    def log(self, subtrial: int) -> Path:
        return self.dir_ / Filenames().log(subtrial)

    def wrapper(self, subtrial: int) -> Path:
        return self.dir_ / Filenames().wrapper(subtrial)

    def exit_code(self, subtrial: int) -> Path:
        return self.dir_ / Filenames().exit_code(subtrial)


@dataclass
class JobRecord:
    subtrial: int
    state: JobState = "ready"
    job_id: str | None = None
    seed: int | None = None
    log_path: str | None = None
    wrapper_path: str | None = None
    retries: int = 0
    exit_code: int | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "JobRecord":
        return cls(
            subtrial=int(data["subtrial"]),
            state=data.get("state", "ready"),
            job_id=data.get("job_id"),
            seed=data.get("seed"),
            log_path=data.get("log_path"),
            wrapper_path=data.get("wrapper_path"),
            retries=int(data.get("retries", 0)),
            exit_code=data.get("exit_code"),
            error=data.get("error"),
        )


@dataclass
class TrialMetadata:
    trial_num: int
    num_events: int
    num_subtrials: int
    parameter_values: dict[str, float]
    jobs: list[JobRecord] = field(default_factory=list)

    def __post_init__(self):
        if not self.jobs:
            self.jobs = [
                JobRecord(subtrial=i) for i in range(self.num_subtrials)
            ]
        elif len(self.jobs) != self.num_subtrials:
            raise ValueError("jobs length must match num_subtrials")

    @property
    def num_events_per_subtrial(self) -> int:
        return safer_convert_to_int(self.num_events / self.num_subtrials)

    def job(self, subtrial: int) -> JobRecord:
        return self.jobs[subtrial]

    @classmethod
    def from_dict(cls, data: dict) -> "TrialMetadata":
        jobs = [JobRecord.from_dict(j) for j in data.get("jobs", [])]
        return cls(
            trial_num=int(data["trial_num"]),
            num_events=int(data["num_events"]),
            num_subtrials=int(data["num_subtrials"]),
            parameter_values={
                k: float(v) for k, v in data["parameter_values"].items()
            },
            jobs=jobs,
        )


@dataclass
class RunMetadata:
    split: str
    total_num_events: int
    num_trials: int
    num_subtrials_per_trial: int
    parameter_bounds: dict[str, Interval]
    sampling_type: str
    parameter_grid_counts: dict[str, int] | None = None
    seed: int | None = None
    sim_steer_file: str | None = None
    recon_steer_file: str | None = None
    template_dec_file: str | None = None
    queue: str = "l"
    keep_sim: bool = False
    max_jobs: int | None = None
    decay_template_hash: str | None = None
    sim_steer_hash: str | None = None
    recon_steer_hash: str | None = None
    basf2_release: str | None = None
    globaltag: str | None = None
    background_overlay: str | None = None

    def __post_init__(self):
        self.parameter_bounds = {
            name: Interval.from_value(bounds)
            for name, bounds in self.parameter_bounds.items()
        }
        if self.sampling_type not in ("grid", "random"):
            raise ValueError(
                f"sampling_type must be 'grid' or 'random',"
                f" got {self.sampling_type!r}"
            )
        if self.sampling_type == "grid" and self.parameter_grid_counts is None:
            raise ValueError("grid sampling requires parameter_grid_counts")
        if (
            self.sampling_type != "grid"
            and self.parameter_grid_counts is not None
        ):
            raise ValueError(
                "parameter_grid_counts only valid for grid sampling"
            )
        if (
            self.parameter_grid_counts is not None
            and self.total_num_grid_points != self.num_trials
        ):
            raise ValueError(
                "num_trials must equal product of parameter_grid_counts"
            )

    @property
    def num_events_per_trial(self) -> int:
        return safer_convert_to_int(self.total_num_events / self.num_trials)

    @property
    def num_events_per_subtrial(self) -> int:
        return safer_convert_to_int(
            self.num_events_per_trial / self.num_subtrials_per_trial
        )

    @property
    def total_num_grid_points(self) -> int | None:
        if self.parameter_grid_counts is None:
            return None
        return prod(self.parameter_grid_counts.values())

    @classmethod
    def from_dict(cls, data: dict) -> "RunMetadata":
        bounds = {
            k: Interval.from_value(v)
            for k, v in data["parameter_bounds"].items()
        }
        return cls(
            split=data["split"],
            total_num_events=int(data["total_num_events"]),
            num_trials=int(data["num_trials"]),
            num_subtrials_per_trial=int(data["num_subtrials_per_trial"]),
            parameter_bounds=bounds,
            sampling_type=data["sampling_type"],
            parameter_grid_counts=data.get("parameter_grid_counts"),
            seed=data.get("seed"),
            sim_steer_file=data.get("sim_steer_file"),
            recon_steer_file=data.get("recon_steer_file"),
            template_dec_file=data.get("template_dec_file"),
            queue=data.get("queue", "l"),
            keep_sim=bool(data.get("keep_sim", False)),
            max_jobs=data.get("max_jobs"),
            decay_template_hash=data.get("decay_template_hash"),
            sim_steer_hash=data.get("sim_steer_hash"),
            recon_steer_hash=data.get("recon_steer_hash"),
            basf2_release=data.get("basf2_release"),
            globaltag=data.get("globaltag"),
            background_overlay=data.get("background_overlay"),
        )


@dataclass
class RunStatus:
    state: JobState
    run_dir: str
    trials_total: int = 0
    trials_complete: int = 0
    trials_failed: int = 0
    trials_running: int = 0
    trials_submitted: int = 0
    trials_ready: int = 0
    jobs_total: int = 0
    jobs_complete: int = 0
    jobs_failed: int = 0
    jobs_running: int = 0
    jobs_submitted: int = 0
    jobs_ready: int = 0
    message: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "RunStatus":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def make_trial_metadata_list(
    run_metadata: RunMetadata,
    parameter_values_list: list[dict[str, float]],
    *,
    base_seed: int | None = None,
) -> list[TrialMetadata]:
    if len(parameter_values_list) != run_metadata.num_trials:
        raise ValueError("parameter list length must match num_trials")
    out: list[TrialMetadata] = []
    for trial_num, parameter_values in enumerate(parameter_values_list):
        jobs = []
        for subtrial in range(run_metadata.num_subtrials_per_trial):
            seed = None
            if base_seed is not None:
                seed = (
                    base_seed
                    + trial_num * run_metadata.num_subtrials_per_trial
                    + subtrial
                )
            jobs.append(JobRecord(subtrial=subtrial, seed=seed))
        out.append(
            TrialMetadata(
                trial_num=trial_num,
                num_events=run_metadata.num_events_per_trial,
                num_subtrials=run_metadata.num_subtrials_per_trial,
                parameter_values=parameter_values,
                jobs=jobs,
            )
        )
    return out


def save_metadata_to_dir(
    metadata: TrialMetadata | RunMetadata | RunStatus,
    dir_path: Path | str,
    *,
    overwrite: bool = False,
) -> None:
    dir_path = Path(dir_path)
    if isinstance(metadata, RunStatus):
        path = FilePaths(dir_path).status
    else:
        path = FilePaths(dir_path).metadata
    save_dataclass_to_json_file(metadata, path, overwrite=overwrite)


def load_run_metadata(dir_path: Path | str) -> RunMetadata:
    path = FilePaths(dir_path).metadata
    return RunMetadata.from_dict(load_json(path))


def load_trial_metadata(dir_path: Path | str) -> TrialMetadata:
    path = FilePaths(dir_path).metadata
    return TrialMetadata.from_dict(load_json(path))


def load_run_status(dir_path: Path | str) -> RunStatus:
    path = FilePaths(dir_path).status
    return RunStatus.from_dict(load_json(path))


def load_metadata_from_dir(metadata_cls, dir_path: Path | str):
    """Backward-compatible loader used by older call sites."""
    if metadata_cls is RunMetadata:
        return load_run_metadata(dir_path)
    if metadata_cls is TrialMetadata:
        return load_trial_metadata(dir_path)
    if metadata_cls is RunStatus:
        return load_run_status(dir_path)
    raise TypeError(f"Unsupported metadata class: {metadata_cls}")
