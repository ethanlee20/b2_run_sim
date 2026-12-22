from __future__ import annotations

import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from math import prod
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

JOB_STATES = ("ready", "submitted", "running", "failed", "complete")
JobState = Literal["ready", "submitted", "running", "failed", "complete"]
Backend = Literal["lsf", "local"]
PARQUET_COMPRESSIONS = ("snappy", "zstd", "gzip", "none")
ParquetCompression = Literal["snappy", "zstd", "gzip", "none"]

PARAM_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def file_sha256(path: Path | str) -> str:
    """Return the hex SHA-256 digest of a file."""
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


@contextmanager
def atomic_target(path: Path | str) -> Iterator[Path]:
    """Yield a sibling temp file path and atomically replace ``path`` on exit."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        yield tmp
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write(path: Path | str, text: str) -> None:
    """Write UTF-8 text atomically via a sibling temp file."""
    with atomic_target(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def tail_lines(
    path: Path | str,
    max_lines: int = 20,
    *,
    max_bytes: int = 65536,
) -> list[str]:
    """Return up to the last ``max_lines`` lines of a text file."""
    if max_lines <= 0:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    size = path.stat().st_size
    if size == 0:
        return []
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        data = f.read()
    lines = data.decode("utf-8", errors="replace").splitlines()
    if size > max_bytes and len(lines) > 1:
        lines = lines[1:]
    return lines[-max_lines:]


def format_error(exc: Exception) -> list[str]:
    """Format a Pydantic or standard exception into issue strings."""
    if isinstance(exc, ValidationError):
        issues = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", str(err))
            issues.append(f"{loc}: {msg}" if loc else msg)
        return issues or [str(exc)]
    return [str(exc)]


def decay_template_parameters(text: str) -> set[str]:
    """Return all ``{name}`` placeholder names found in a decay template."""
    return set(PARAM_PATTERN.findall(text))


def render_decay_text(template: str, params: dict[str, float]) -> str:
    """Substitute ``{name}`` placeholders in a decay template, returning text."""
    expected = decay_template_parameters(template)
    extra = set(params) - expected
    missing = expected - set(params)
    if extra:
        raise ValueError(f"Unused decay parameters: {sorted(extra)}")
    if missing:
        raise ValueError(f"Missing decay parameters: {sorted(missing)}")
    return PARAM_PATTERN.sub(lambda m: str(params[m.group(1)]), template)


@dataclass(frozen=True)
class TrialPaths:
    root: Path

    @property
    def decay(self) -> Path:
        return self.root / "decay.dec"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata.json"

    def recon(self, i: int) -> Path:
        return self.root / f"recon_{i}.root"

    def sim(self, i: int) -> Path:
        return self.root / f"sim_{i}.root"

    def log(self, i: int) -> Path:
        return self.root / f"log_{i}.log"

    def lsf_log(self, i: int) -> Path:
        return self.root / f"log_{i}.lsf.out"

    def wrapper(self, i: int) -> Path:
        return self.root / f"job_{i}.sh"

    def started(self, i: int) -> Path:
        return self.root / f"started_{i}.txt"

    def exit_code(self, i: int) -> Path:
        return self.root / f"exit_{i}.txt"


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def campaign(self) -> Path:
        return self.root / "campaign.yaml"

    @property
    def template(self) -> Path:
        return self.root / "template.dec"

    @property
    def parameters(self) -> Path:
        return self.root / "parameters.csv"

    @property
    def status(self) -> Path:
        return self.root / "status.json"

    @property
    def steer_params(self) -> Path:
        return self.root / "steer_params.json"

    def trial(self, num: int) -> TrialPaths:
        return TrialPaths(self.root / str(num))

    def trial_dirs(self) -> list[Path]:
        dirs = [
            path
            for path in self.root.iterdir()
            if path.is_dir() and path.name.isdigit()
        ]
        return sorted(dirs, key=lambda path: int(path.name))

    def iter_jobs(self) -> Iterator[tuple[TrialPaths, Trial, JobRecord]]:
        """Yield ``(trial_paths, trial, job)`` across all trial directories."""
        for trial_dir in self.trial_dirs():
            trial_paths = TrialPaths(trial_dir)
            if not trial_paths.metadata.is_file():
                continue
            trial = Trial.load(trial_dir)
            for job in trial.jobs:
                yield trial_paths, trial, job


class Interval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: FiniteFloat
    right: FiniteFloat

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return {"left": value[0], "right": value[1]}
        return value

    @model_validator(mode="after")
    def _check_order(self) -> Interval:
        if self.left > self.right:
            raise ValueError(
                f"left ({self.left}) must be <= right ({self.right})"
            )
        return self

    def __iter__(self):
        yield self.left
        yield self.right


class GridSampling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["grid"] = "grid"
    counts: dict[str, PositiveInt]


class RandomSampling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["random"] = "random"
    num_trials: PositiveInt


class CCDSampling(BaseModel):
    """Weights for face-centered CCD sampling."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["ccd"] = "ccd"
    corner_weight: PositiveInt = 1
    face_weight: PositiveInt = 4
    center_weight: PositiveInt = 8


SamplingConfig = Annotated[
    GridSampling | RandomSampling | CCDSampling,
    Field(discriminator="type"),
]


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtrial: NonNegativeInt
    state: JobState = "ready"
    job_id: str | None = None
    seed: int | None = None
    log_path: str | None = None
    wrapper_path: str | None = None
    retries: NonNegativeInt = 0
    exit_code: int | None = None
    error: str | None = None


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial_num: NonNegativeInt
    num_events: PositiveInt
    num_subtrials: PositiveInt
    parameter_values: dict[str, float]
    jobs: list[JobRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_trial(self) -> Trial:
        if self.num_events % self.num_subtrials != 0:
            raise ValueError("num_events must be divisible by num_subtrials")
        if not self.jobs:
            self.jobs = [
                JobRecord(subtrial=i) for i in range(self.num_subtrials)
            ]
        elif len(self.jobs) != self.num_subtrials:
            raise ValueError("jobs length must match num_subtrials")
        return self

    @property
    def events_per_subtrial(self) -> int:
        return self.num_events // self.num_subtrials

    @property
    def state(self) -> JobState:
        states = {j.state for j in self.jobs}
        if states == {"complete"}:
            return "complete"
        for s in ("failed", "running", "submitted"):
            if s in states:
                return s  # type: ignore[return-value]
        return "ready"

    def save(self, trial_dir: Path | str) -> None:
        atomic_write(
            TrialPaths(Path(trial_dir)).metadata,
            self.model_dump_json(indent=2) + "\n",
        )

    @classmethod
    def load(cls, trial_dir: Path | str) -> Trial:
        path = TrialPaths(Path(trial_dir)).metadata
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class StateCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: NonNegativeInt = 0
    ready: NonNegativeInt = 0
    submitted: NonNegativeInt = 0
    running: NonNegativeInt = 0
    failed: NonNegativeInt = 0
    complete: NonNegativeInt = 0

    @classmethod
    def from_states(
        cls,
        states: Iterable[JobState],
        *,
        total: int,
    ) -> StateCounts:
        counts = Counter(states)
        return cls(total=total, **{s: counts[s] for s in JOB_STATES})


class RunStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: JobState
    run_dir: str
    trials: StateCounts
    jobs: StateCounts
    message: str | None = None

    def save(self, run_dir: Path | str) -> None:
        atomic_write(
            RunPaths(Path(run_dir)).status,
            self.model_dump_json(indent=2) + "\n",
        )

    @classmethod
    def load(cls, run_dir: Path | str) -> RunStatus:
        path = RunPaths(Path(run_dir)).status
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class Campaign(BaseModel):
    """Single campaign/run record (YAML in, snapshot in the run dir)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    split: str
    parent_dir: str
    sim_steer: str
    recon_steer: str
    template_dec: str
    total_num_events: PositiveInt
    num_subtrials_per_trial: PositiveInt
    parameter_bounds: dict[str, Interval]
    sampling: SamplingConfig
    seed: int | None = None
    queue: str = "l"
    keep_sim: bool = False
    max_jobs: PositiveInt | None = 500
    max_retries: NonNegativeInt | None = None
    decay_template_hash: str | None = None
    sim_steer_hash: str | None = None
    recon_steer_hash: str | None = None
    params_schema_hash: str | None = None
    sim_params: dict[str, Any] = Field(default_factory=dict)
    recon_params: dict[str, Any] = Field(default_factory=dict)
    source_path: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _validate_campaign(self) -> Campaign:
        if (
            not self.split
            or self.split in (".", "..")
            or Path(self.split).name != self.split
        ):
            raise ValueError(
                f"split must be a single directory name: {self.split!r}"
            )
        if not self.queue.strip():
            raise ValueError("queue must be non-empty")
        if not self.parameter_bounds:
            raise ValueError("parameter_bounds must not be empty")

        if isinstance(self.sampling, RandomSampling):
            if self.seed is None:
                raise ValueError("random sampling requires a seed")
        elif isinstance(self.sampling, GridSampling):
            self._validate_grid(self.sampling)
        else:
            self._validate_ccd(self.sampling)

        if self.total_num_events % self.jobs_total != 0:
            raise ValueError(
                f"total_num_events ({self.total_num_events}) must be divisible"
                f" by num_trials * num_subtrials_per_trial ({self.jobs_total})"
            )
        if self.max_jobs is not None and self.jobs_total > self.max_jobs:
            raise ValueError(
                f"campaign requires {self.jobs_total} jobs,"
                f" exceeding max_jobs={self.max_jobs}"
            )
        return self

    def _validate_grid(self, cfg: GridSampling) -> None:
        counts = cfg.counts
        if set(counts) != set(self.parameter_bounds):
            raise ValueError(
                "sampling.counts keys must match parameter_bounds"
            )
        for name, count in counts.items():
            bounds = self.parameter_bounds[name]
            if count == 1 and bounds.left != bounds.right:
                raise ValueError(
                    f"grid parameter {name!r} has count 1 but"
                    f" left ({bounds.left}) != right ({bounds.right})"
                )

    def _validate_ccd(self, cfg: CCDSampling) -> None:
        active_dim = sum(
            1
            for bound in self.parameter_bounds.values()
            if bound.left < bound.right
        )
        if active_dim < 2:
            raise ValueError(
                "ccd sampling requires at least 2 varying parameters"
            )
        max_weight = max(cfg.corner_weight, cfg.face_weight, cfg.center_weight)
        if self.seed is None and max_weight > 1:
            raise ValueError(
                "weighted ccd sampling requires a seed for distinct"
                " per-trial RNG seeds"
            )

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        base = Path(self.source_path).parent if self.source_path else Path(".")
        return (base / path).resolve()

    @property
    def parent_dir_path(self) -> Path:
        return self.resolve_path(self.parent_dir)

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
    def has_steer_params(self) -> bool:
        return bool(self.sim_params or self.recon_params)

    @property
    def run_dir(self) -> Path:
        return self.parent_dir_path / self.split

    @property
    def num_trials(self) -> int:
        if isinstance(self.sampling, RandomSampling):
            return self.sampling.num_trials
        if isinstance(self.sampling, GridSampling):
            return prod(self.sampling.counts.values())
        active_dim = sum(
            1
            for bound in self.parameter_bounds.values()
            if bound.left < bound.right
        )
        return (
            self.sampling.corner_weight * (2**active_dim)
            + self.sampling.face_weight * (2 * active_dim)
            + self.sampling.center_weight
        )

    @property
    def jobs_total(self) -> int:
        return self.num_trials * self.num_subtrials_per_trial

    @property
    def events_per_trial(self) -> int:
        return self.total_num_events // self.num_trials

    @property
    def events_per_subtrial(self) -> int:
        return self.total_num_events // self.jobs_total

    def check_files(self) -> list[str]:
        issues: list[str] = []
        for label, path in (
            ("sim_steer", self.sim_steer_path),
            ("recon_steer", self.recon_steer_path),
            ("template_dec", self.template_dec_path),
        ):
            if not path.is_file():
                issues.append(f"{label} not found: {path}")

        if self.template_dec_path.is_file():
            text = self.template_dec_path.read_text(encoding="utf-8")
            template_params = decay_template_parameters(text)
            bound_params = set(self.parameter_bounds)
            if missing := sorted(template_params - bound_params):
                issues.append(
                    f"decay template parameters missing from bounds: {missing}"
                )
            if extra := sorted(bound_params - template_params):
                issues.append(
                    f"parameter_bounds unused in decay template: {extra}"
                )
        return issues

    def identity(self) -> dict:
        return self.model_dump(
            include={
                "split",
                "total_num_events",
                "num_subtrials_per_trial",
                "sampling",
                "seed",
                "parameter_bounds",
                "sim_params",
                "recon_params",
                "decay_template_hash",
                "sim_steer_hash",
                "recon_steer_hash",
                "params_schema_hash",
            }
        )

    def with_provenance(self) -> Campaign:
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

    @classmethod
    def load(cls, path: Path | str) -> Campaign:
        resolved = Path(path).resolve()
        data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Campaign file must contain a YAML mapping")
        return cls.model_validate({**data, "source_path": str(resolved)})

    @classmethod
    def from_run(cls, run_dir: Path | str) -> Campaign:
        return cls.load(RunPaths(Path(run_dir)).campaign)
