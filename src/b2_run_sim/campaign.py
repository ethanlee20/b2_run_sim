from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import RunMetadata
from .util import Interval, file_sha256


PARAM_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class CampaignConfig:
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
    source_path: str | None = field(default=None, repr=False)

    def __post_init__(self):
        self.parameter_bounds = {
            name: Interval.from_value(bounds)
            for name, bounds in self.parameter_bounds.items()
        }

    @property
    def parent_dir_path(self) -> Path:
        base = Path(self.source_path).parent if self.source_path else Path(".")
        return (base / self.parent_dir).resolve()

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

    def to_run_metadata(self) -> RunMetadata:
        return RunMetadata(
            split=self.split,
            total_num_events=self.total_num_events,
            num_trials=self.num_trials,
            num_subtrials_per_trial=self.num_subtrials_per_trial,
            parameter_bounds=self.parameter_bounds,
            sampling_type=self.sampling_type,
            parameter_grid_counts=self.parameter_grid_counts,
            seed=self.seed,
            sim_steer_file=str(self.sim_steer_path),
            recon_steer_file=str(self.recon_steer_path),
            template_dec_file=str(self.template_dec_path),
            queue=self.queue,
            keep_sim=self.keep_sim,
            max_jobs=self.max_jobs,
            decay_template_hash=file_sha256(self.template_dec_path),
            sim_steer_hash=file_sha256(self.sim_steer_path),
            recon_steer_hash=file_sha256(self.recon_steer_path),
            basf2_release=self.basf2_release,
            globaltag=self.globaltag,
            background_overlay=self.background_overlay,
        )

    @classmethod
    def from_dict(
        cls,
        data: dict,
        *,
        source_path: str | None = None,
    ) -> "CampaignConfig":
        known = {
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
        }
        unknown = set(data) - known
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
            source_path=source_path,
        )


def load_campaign(path: Path | str) -> CampaignConfig:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Campaign file must contain a mapping")
    return CampaignConfig.from_dict(data, source_path=str(path))


def decay_template_parameters(text: str) -> set[str]:
    return set(PARAM_PATTERN.findall(text))


def validate_campaign(campaign: CampaignConfig) -> list[str]:
    """Return a list of validation issues (empty means OK)."""
    issues: list[str] = []
    for label, path in (
        ("sim_steer", campaign.sim_steer_path),
        ("recon_steer", campaign.recon_steer_path),
        ("template_dec", campaign.template_dec_path),
    ):
        if not path.is_file():
            issues.append(f"{label} not found: {path}")

    try:
        campaign.to_run_metadata()
    except Exception as exc:  # noqa: BLE001 - collect for agents
        issues.append(f"invalid run metadata: {exc}")

    if campaign.template_dec_path.is_file():
        text = campaign.template_dec_path.read_text(encoding="utf-8")
        template_params = decay_template_parameters(text)
        bound_params = set(campaign.parameter_bounds)
        missing = template_params - bound_params
        extra = bound_params - template_params
        if missing:
            issues.append(
                "decay template parameters missing from"
                f" parameter_bounds: {sorted(missing)}"
            )
        if extra:
            issues.append(
                "parameter_bounds not used in decay template:"
                f" {sorted(extra)}"
            )

    if campaign.total_num_events <= 0:
        issues.append("total_num_events must be positive")
    if campaign.num_trials <= 0:
        issues.append("num_trials must be positive")
    if campaign.num_subtrials_per_trial <= 0:
        issues.append("num_subtrials_per_trial must be positive")
    if campaign.max_jobs is not None and campaign.max_jobs <= 0:
        issues.append("max_jobs must be positive when set")

    expected_jobs = campaign.num_trials * campaign.num_subtrials_per_trial
    if (
        campaign.max_jobs is not None
        and expected_jobs > campaign.max_jobs
    ):
        issues.append(
            f"campaign would create {expected_jobs} jobs but"
            f" max_jobs={campaign.max_jobs}"
        )

    issues.append(
        "steering contract: sim_steer <decay> <out> <n_events>;"
        " recon_steer <sim> <out>"
    )
    # The steering contract note is informational, not a failure.
    # Filter it out of hard failures by returning warnings separately?
    # For validate, informational messages should not fail. Move note out.
    issues.pop()
    return issues


def campaign_plan(campaign: CampaignConfig) -> dict:
    run_metadata = campaign.to_run_metadata()
    return {
        "split": campaign.split,
        "run_dir": str(campaign.run_dir),
        "num_trials": campaign.num_trials,
        "num_subtrials_per_trial": campaign.num_subtrials_per_trial,
        "jobs_total": (
            campaign.num_trials * campaign.num_subtrials_per_trial
        ),
        "total_num_events": campaign.total_num_events,
        "events_per_trial": run_metadata.num_events_per_trial,
        "events_per_subtrial": run_metadata.num_events_per_subtrial,
        "sampling_type": campaign.sampling_type,
        "seed": campaign.seed,
        "queue": campaign.queue,
        "keep_sim": campaign.keep_sim,
        "max_jobs": campaign.max_jobs,
        "parameter_names": sorted(campaign.parameter_bounds),
        "sim_steer": str(campaign.sim_steer_path),
        "recon_steer": str(campaign.recon_steer_path),
        "template_dec": str(campaign.template_dec_path),
        "steering_contract": {
            "sim": "basf2 sim_steer decay out n_events",
            "recon": "basf2 recon_steer sim out",
        },
    }
