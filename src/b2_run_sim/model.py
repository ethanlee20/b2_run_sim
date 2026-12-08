from __future__ import annotations

import re
from math import isfinite, prod
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .util import atomic_write_text, file_sha256

JobState = Literal[
    "ready",
    "submitted",
    "running",
    "failed",
    "complete",
]
SamplingType = Literal["grid", "random"]

PARAM_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _divides(total: int, parts: int, label: str) -> int:
    if parts <= 0 or total % parts != 0:
        raise ValueError(f"{label}: {total} not divisible by {parts}")
    return total // parts


class Interval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: float
    right: float

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return {"left": value[0], "right": value[1]}
        return value

    @model_validator(mode="after")
    def _check_bounds(self) -> "Interval":
        if not (isfinite(self.left) and isfinite(self.right)):
            raise ValueError("interval bounds must be finite numbers")
        if self.left > self.right:
            raise ValueError(
                f"interval left ({self.left}) must be <= right ({self.right})"
            )
        return self

    def __iter__(self):
        yield self.left
        yield self.right


class Filenames(BaseModel):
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

    def lsf_log(self, subtrial: int) -> str:
        return f"log_{subtrial}.lsf.out"

    def wrapper(self, subtrial: int) -> str:
        return f"job_{subtrial}.sh"

    def started(self, subtrial: int) -> str:
        return f"started_{subtrial}.txt"

    def exit_code(self, subtrial: int) -> str:
        return f"exit_{subtrial}.txt"


class FilePaths:
    _names = Filenames()

    def __init__(self, dir_: Path | str):
        self.dir_ = Path(dir_)
        names = self._names
        self.status = self.dir_ / names.status
        self.parameters = self.dir_ / names.parameters
        self.decay = self.dir_ / names.decay
        self.campaign = self.dir_ / names.campaign
        self.metadata = self.dir_ / names.trial_metadata

    def recon(self, subtrial: int) -> Path:
        return self.dir_ / self._names.recon(subtrial)

    def sim(self, subtrial: int) -> Path:
        return self.dir_ / self._names.sim(subtrial)

    def log(self, subtrial: int) -> Path:
        return self.dir_ / self._names.log(subtrial)

    def lsf_log(self, subtrial: int) -> Path:
        return self.dir_ / self._names.lsf_log(subtrial)

    def wrapper(self, subtrial: int) -> Path:
        return self.dir_ / self._names.wrapper(subtrial)

    def started(self, subtrial: int) -> Path:
        return self.dir_ / self._names.started(subtrial)

    def exit_code(self, subtrial: int) -> Path:
        return self.dir_ / self._names.exit_code(subtrial)


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtrial: int
    state: JobState = "ready"
    job_id: str | None = None
    seed: int | None = None
    log_path: str | None = None
    wrapper_path: str | None = None
    retries: int = 0
    exit_code: int | None = None
    error: str | None = None


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial_num: int
    num_events: int
    num_subtrials: int
    parameter_values: dict[str, float]
    jobs: list[JobRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _jobs_match_subtrials(self) -> "Trial":
        if not self.jobs:
            self.jobs = [
                JobRecord(subtrial=i) for i in range(self.num_subtrials)
            ]
        elif len(self.jobs) != self.num_subtrials:
            raise ValueError("jobs length must match num_subtrials")
        return self

    @property
    def num_events_per_subtrial(self) -> int:
        return _divides(
            self.num_events, self.num_subtrials, "trial events/subtrials"
        )


class RunStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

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


class Campaign(BaseModel):
    """Single campaign/run record (YAML in, snapshot in the run dir)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    split: str
    parent_dir: str
    sim_steer: str
    recon_steer: str
    template_dec: str
    total_num_events: int
    num_trials: int
    num_subtrials_per_trial: int
    parameter_bounds: dict[str, Interval]
    sampling_type: SamplingType
    parameter_grid_counts: dict[str, int] | None = None
    seed: int | None = None
    queue: str = "l"
    keep_sim: bool = False
    max_jobs: int | None = 500
    max_retries: int | None = None
    basf2_release: str | None = None
    globaltag: str | None = None
    background_overlay: str | None = None
    decay_template_hash: str | None = None
    sim_steer_hash: str | None = None
    recon_steer_hash: str | None = None
    source_path: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _check_sampling(self) -> "Campaign":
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
        return self

    @property
    def parent_dir_path(self) -> Path:
        base = Path(self.source_path).parent if self.source_path else Path(".")
        path = Path(self.parent_dir)
        return path if path.is_absolute() else (base / path).resolve()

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
        return _divides(
            self.total_num_events, self.num_trials, "events/trials"
        )

    @property
    def num_events_per_subtrial(self) -> int:
        return _divides(
            self.num_events_per_trial,
            self.num_subtrials_per_trial,
            "events/subtrials",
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
        grid = (
            tuple(sorted(self.parameter_grid_counts.items()))
            if self.parameter_grid_counts is not None
            else None
        )
        return (
            self.split,
            self.total_num_events,
            self.num_trials,
            self.num_subtrials_per_trial,
            self.sampling_type,
            self.seed,
            bounds,
            grid,
            self.decay_template_hash,
            self.sim_steer_hash,
            self.recon_steer_hash,
        )

    def with_provenance(self) -> "Campaign":
        return self.model_copy(
            update={
                "decay_template_hash": file_sha256(self.template_dec_path),
                "sim_steer_hash": file_sha256(self.sim_steer_path),
                "recon_steer_hash": file_sha256(self.recon_steer_path),
            }
        )

    def to_yaml_dict(self, *, absolute_paths: bool = False) -> dict:
        data = self.model_dump()
        if absolute_paths:
            data["parent_dir"] = str(self.parent_dir_path)
            data["sim_steer"] = str(self.sim_steer_path)
            data["recon_steer"] = str(self.recon_steer_path)
            data["template_dec"] = str(self.template_dec_path)
        return data


def load_campaign(path: Path | str) -> Campaign:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Campaign file must contain a mapping")
    return Campaign.model_validate({**data, "source_path": str(path)})


def load_campaign_from_run(run_dir: Path | str) -> Campaign:
    return load_campaign(FilePaths(run_dir).campaign)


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
    atomic_write_text(
        FilePaths(dir_path).metadata,
        trial.model_dump_json(indent=2) + "\n",
    )


def load_trial(dir_path: Path | str) -> Trial:
    return Trial.model_validate_json(
        FilePaths(dir_path).metadata.read_text(encoding="utf-8")
    )


def save_status(status: RunStatus, dir_path: Path | str) -> None:
    atomic_write_text(
        FilePaths(dir_path).status,
        status.model_dump_json(indent=2) + "\n",
    )


def load_status(dir_path: Path | str) -> RunStatus:
    return RunStatus.model_validate_json(
        FilePaths(dir_path).status.read_text(encoding="utf-8")
    )
