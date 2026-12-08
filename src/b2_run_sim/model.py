from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from typing import Literal

import yaml

from .util import (
    Interval,
    file_sha256,
    load_json,
    safer_convert_to_int,
    save_dataclass_to_json_file,
)

JobState = Literal[
    "ready",
    "submitted",
    "running",
    "failed",
    "complete",
]

PARAM_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

CAMPAIGN_KEYS = {
    "split",
    "parent_dir",
    "sim_steer",
    "recon_steer",
    "template_dec",
    "total_num_events",
    "num_trials",
    "num_subtrials_per_trial",
    "parameter_bounds",
    "sampling_type",
    "parameter_grid_counts",
    "seed",
    "queue",
    "keep_sim",
    "max_jobs",
    "basf2_release",
    "globaltag",
    "background_overlay",
    # Provenance filled at setup time (optional on input YAML).
    "decay_template_hash",
    "sim_steer_hash",
    "recon_steer_hash",
}


@dataclass
class Filenames:
    status: str = "status.json"
    parameters: str = "parameters.csv"
    decay: str = "decay.dec"
    campaign: str = "campaign.yaml"
    trial_metadata: str = "metadata.json"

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
        self.status = self.dir_ / names.status
        self.parameters = self.dir_ / names.parameters
        self.decay = self.dir_ / names.decay
        self.campaign = self.dir_ / names.campaign
        self.metadata = self.dir_ / names.trial_metadata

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
class Trial:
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

    @classmethod
    def from_dict(cls, data: dict) -> "Trial":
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
        return cls(
            **{k: data[k] for k in cls.__dataclass_fields__ if k in data}
        )


@dataclass
class Campaign:
    """Single campaign/run record (YAML in, snapshot in the run dir)."""

    split: str
    parent_dir: str
    sim_steer: str
    recon_steer: str
    template_dec: str
    total_num_events: int
    num_trials: int
    num_subtrials_per_trial: int
    parameter_bounds: dict[str, Interval]
    sampling_type: str
    parameter_grid_counts: dict[str, int] | None = None
    seed: int | None = None
    queue: str = "l"
    keep_sim: bool = False
    max_jobs: int | None = 500
    basf2_release: str | None = None
    globaltag: str | None = None
    background_overlay: str | None = None
    decay_template_hash: str | None = None
    sim_steer_hash: str | None = None
    recon_steer_hash: str | None = None
    source_path: str | None = field(default=None, repr=False)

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
    def parent_dir_path(self) -> Path:
        base = Path(self.source_path).parent if self.source_path else Path(".")
        path = Path(self.parent_dir)
        if path.is_absolute():
            return path
        return (base / path).resolve()

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        base = Path(self.source_path).parent if self.source_path else Path(".")
        return (base / path).resolve()

    @property
    def sim_steer_path(self) -> Path:
        return self.resolve_path(self.sim_steer)

    @property
    def recon_steer_path(self) -> Path:
        return self.resolve_path(self.recon_steer)

    @property
    def template_dec_path(self) -> Path:
        return self.resolve_path(self.template_dec)

    @property
    def run_dir(self) -> Path:
        return self.parent_dir_path / self.split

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

    @property
    def jobs_total(self) -> int:
        return self.num_trials * self.num_subtrials_per_trial

    def identity(self) -> tuple:
        bounds = tuple(
            sorted(
                (k, v.left, v.right) for k, v in self.parameter_bounds.items()
            )
        )
        grid = None
        if self.parameter_grid_counts is not None:
            grid = tuple(sorted(self.parameter_grid_counts.items()))
        return (
            self.split,
            self.total_num_events,
            self.num_trials,
            self.num_subtrials_per_trial,
            self.sampling_type,
            self.seed,
            bounds,
            grid,
        )

    def with_provenance(self) -> "Campaign":
        self.decay_template_hash = file_sha256(self.template_dec_path)
        self.sim_steer_hash = file_sha256(self.sim_steer_path)
        self.recon_steer_hash = file_sha256(self.recon_steer_path)
        return self

    def to_yaml_dict(self, *, absolute_paths: bool = False) -> dict:
        if absolute_paths:
            parent_dir = str(self.parent_dir_path)
            sim_steer = str(self.sim_steer_path)
            recon_steer = str(self.recon_steer_path)
            template_dec = str(self.template_dec_path)
        else:
            parent_dir = self.parent_dir
            sim_steer = self.sim_steer
            recon_steer = self.recon_steer
            template_dec = self.template_dec
        return {
            "split": self.split,
            "parent_dir": parent_dir,
            "sim_steer": sim_steer,
            "recon_steer": recon_steer,
            "template_dec": template_dec,
            "total_num_events": self.total_num_events,
            "num_trials": self.num_trials,
            "num_subtrials_per_trial": self.num_subtrials_per_trial,
            "parameter_bounds": {
                k: {"left": v.left, "right": v.right}
                for k, v in self.parameter_bounds.items()
            },
            "sampling_type": self.sampling_type,
            "parameter_grid_counts": self.parameter_grid_counts,
            "seed": self.seed,
            "queue": self.queue,
            "keep_sim": self.keep_sim,
            "max_jobs": self.max_jobs,
            "basf2_release": self.basf2_release,
            "globaltag": self.globaltag,
            "background_overlay": self.background_overlay,
            "decay_template_hash": self.decay_template_hash,
            "sim_steer_hash": self.sim_steer_hash,
            "recon_steer_hash": self.recon_steer_hash,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
        *,
        source_path: str | None = None,
    ) -> "Campaign":
        unknown = set(data) - CAMPAIGN_KEYS
        if unknown:
            raise ValueError(f"Unknown campaign keys: {sorted(unknown)}")
        required = [
            "split",
            "parent_dir",
            "sim_steer",
            "recon_steer",
            "template_dec",
            "total_num_events",
            "num_trials",
            "num_subtrials_per_trial",
            "parameter_bounds",
            "sampling_type",
        ]
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing campaign keys: {missing}")
        return cls(
            split=data["split"],
            parent_dir=data["parent_dir"],
            sim_steer=data["sim_steer"],
            recon_steer=data["recon_steer"],
            template_dec=data["template_dec"],
            total_num_events=int(data["total_num_events"]),
            num_trials=int(data["num_trials"]),
            num_subtrials_per_trial=int(data["num_subtrials_per_trial"]),
            parameter_bounds=data["parameter_bounds"],
            sampling_type=data["sampling_type"],
            parameter_grid_counts=data.get("parameter_grid_counts"),
            seed=data.get("seed"),
            queue=data.get("queue", "l"),
            keep_sim=bool(data.get("keep_sim", False)),
            max_jobs=data.get("max_jobs", 500),
            basf2_release=data.get("basf2_release"),
            globaltag=data.get("globaltag"),
            background_overlay=data.get("background_overlay"),
            decay_template_hash=data.get("decay_template_hash"),
            sim_steer_hash=data.get("sim_steer_hash"),
            recon_steer_hash=data.get("recon_steer_hash"),
            source_path=source_path,
        )


def load_campaign(path: Path | str) -> Campaign:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Campaign file must contain a mapping")
    return Campaign.from_dict(data, source_path=str(path))


def load_campaign_from_run(run_dir: Path | str) -> Campaign:
    path = FilePaths(run_dir).campaign
    return load_campaign(path)


def decay_template_parameters(text: str) -> set[str]:
    return set(PARAM_PATTERN.findall(text))


def make_trials(
    campaign: Campaign,
    parameter_values_list: list[dict[str, float]],
) -> list[Trial]:
    if len(parameter_values_list) != campaign.num_trials:
        raise ValueError("parameter list length must match num_trials")
    trials: list[Trial] = []
    for trial_num, parameter_values in enumerate(parameter_values_list):
        jobs = []
        for subtrial in range(campaign.num_subtrials_per_trial):
            seed = None
            if campaign.seed is not None:
                seed = (
                    campaign.seed
                    + trial_num * campaign.num_subtrials_per_trial
                    + subtrial
                )
            jobs.append(JobRecord(subtrial=subtrial, seed=seed))
        trials.append(
            Trial(
                trial_num=trial_num,
                num_events=campaign.num_events_per_trial,
                num_subtrials=campaign.num_subtrials_per_trial,
                parameter_values=parameter_values,
                jobs=jobs,
            )
        )
    return trials


def save_trial(trial: Trial, dir_path: Path | str) -> None:
    save_dataclass_to_json_file(
        trial, FilePaths(dir_path).metadata, overwrite=True
    )


def load_trial(dir_path: Path | str) -> Trial:
    return Trial.from_dict(load_json(FilePaths(dir_path).metadata))


def save_status(status: RunStatus, dir_path: Path | str) -> None:
    save_dataclass_to_json_file(
        status, FilePaths(dir_path).status, overwrite=True
    )


def load_status(dir_path: Path | str) -> RunStatus:
    return RunStatus.from_dict(load_json(FilePaths(dir_path).status))
