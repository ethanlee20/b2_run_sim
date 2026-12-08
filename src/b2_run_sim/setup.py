from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from random import Random

import yaml

from .campaign import CampaignConfig
from .config import (
    FilePaths,
    RunMetadata,
    RunStatus,
    TrialMetadata,
    make_trial_metadata_list,
    save_metadata_to_dir,
)
from .util import Interval, linspace, load_json, product_combine


@dataclass
class RandomSampler:
    parameter_bounds: dict[str, Interval]
    rng: Random

    def sample(self, n: int) -> list[dict[str, float]]:
        return [self._sample_once() for _ in range(n)]

    def _sample_once(self) -> dict[str, float]:
        return {
            name: self.rng.uniform(*bounds)
            for name, bounds in self.parameter_bounds.items()
        }


@dataclass
class GridSampler:
    parameter_bounds: dict[str, Interval]

    def sample(
        self, parameter_counts: dict[str, int]
    ) -> list[dict[str, float]]:
        samples_per_param = self._samples_per_param(parameter_counts)
        return product_combine(samples_per_param)

    def _samples_per_param(
        self,
        parameter_counts: dict[str, int],
    ) -> dict[str, list[float]]:
        if parameter_counts.keys() != self.parameter_bounds.keys():
            raise ValueError(
                "parameter_grid_counts keys must match parameter_bounds"
            )
        return {
            name: linspace(*self.parameter_bounds[name], count)
            for name, count in parameter_counts.items()
        }


def sample(run_metadata: RunMetadata) -> list[dict[str, float]]:
    if run_metadata.sampling_type == "grid":
        sampler = GridSampler(run_metadata.parameter_bounds)
        return sampler.sample(run_metadata.parameter_grid_counts)
    if run_metadata.seed is None:
        raise ValueError(
            "random sampling requires a seed in RunMetadata/campaign"
        )
    rng = Random(run_metadata.seed)
    sampler = RandomSampler(run_metadata.parameter_bounds, rng)
    return sampler.sample(run_metadata.num_trials)


def run_dir_path(split: str, parent_dir_path: Path | str) -> Path:
    return Path(parent_dir_path) / split


def trial_dir_path(trial_num: int, parent_dir_path: Path | str) -> Path:
    return Path(parent_dir_path) / str(trial_num)


def write_parameters_csv(
    path: Path | str,
    trial_metadatas: list[TrialMetadata],
) -> None:
    path = Path(path)
    if not trial_metadatas:
        path.write_text("", encoding="utf-8")
        return
    param_names = sorted(trial_metadatas[0].parameter_values)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["trial_num", "num_events", *param_names],
        )
        writer.writeheader()
        for trial in trial_metadatas:
            row = {
                "trial_num": trial.trial_num,
                "num_events": trial.num_events,
                **trial.parameter_values,
            }
            writer.writerow(row)


def setup_trial_dir(
    trial_metadata: TrialMetadata,
    parent_dir_path: Path | str,
) -> Path:
    dir_ = trial_dir_path(trial_metadata.trial_num, parent_dir_path)
    dir_.mkdir(exist_ok=True)
    save_metadata_to_dir(trial_metadata, dir_, overwrite=True)
    return dir_


def _campaign_snapshot(campaign: CampaignConfig) -> dict:
    data = {
        "split": campaign.split,
        "parent_dir": campaign.parent_dir,
        "sim_steer": campaign.sim_steer,
        "recon_steer": campaign.recon_steer,
        "template_dec": campaign.template_dec,
        "total_num_events": campaign.total_num_events,
        "num_trials": campaign.num_trials,
        "num_subtrials_per_trial": campaign.num_subtrials_per_trial,
        "parameter_bounds": {
            k: {"left": v.left, "right": v.right}
            for k, v in campaign.parameter_bounds.items()
        },
        "sampling_type": campaign.sampling_type,
        "parameter_grid_counts": campaign.parameter_grid_counts,
        "seed": campaign.seed,
        "queue": campaign.queue,
        "keep_sim": campaign.keep_sim,
        "max_jobs": campaign.max_jobs,
        "basf2_release": campaign.basf2_release,
        "globaltag": campaign.globaltag,
        "background_overlay": campaign.background_overlay,
    }
    return data


def setup_run_dir(
    run_metadata: RunMetadata,
    parent_dir: Path | str,
    *,
    campaign: CampaignConfig | None = None,
    exist_ok: bool = False,
) -> Path:
    """
    Create run/trial directories and metadata.

    If the run directory already exists and exist_ok is True, return it
    unchanged when metadata matches; otherwise raise.
    """
    dir_ = run_dir_path(run_metadata.split, parent_dir)
    paths = FilePaths(dir_)

    if dir_.exists():
        if not exist_ok:
            raise FileExistsError(
                f"Run directory already exists: {dir_}."
                " Pass exist_ok=True to reuse an identical layout."
            )
        if not paths.metadata.is_file():
            raise FileExistsError(
                f"Run directory exists without metadata: {dir_}"
            )
        existing = RunMetadata.from_dict(load_json(paths.metadata))
        # Compare core sampling identity fields.
        same = (
            existing.split == run_metadata.split
            and existing.total_num_events == run_metadata.total_num_events
            and existing.num_trials == run_metadata.num_trials
            and existing.num_subtrials_per_trial
            == run_metadata.num_subtrials_per_trial
            and existing.sampling_type == run_metadata.sampling_type
            and existing.seed == run_metadata.seed
            and existing.parameter_grid_counts
            == run_metadata.parameter_grid_counts
        )
        if not same:
            raise FileExistsError(
                f"Run directory exists with different metadata: {dir_}"
            )
        return dir_

    dir_.mkdir(parents=True, exist_ok=False)
    save_metadata_to_dir(run_metadata, dir_, overwrite=False)
    parameter_values = sample(run_metadata)
    trial_metadatas = make_trial_metadata_list(
        run_metadata,
        parameter_values,
        base_seed=run_metadata.seed,
    )
    for trial_metadata in trial_metadatas:
        setup_trial_dir(trial_metadata, dir_)
    write_parameters_csv(paths.parameters, trial_metadatas)
    save_metadata_to_dir(
        RunStatus(
            state="ready",
            run_dir=str(dir_),
            trials_total=run_metadata.num_trials,
            trials_ready=run_metadata.num_trials,
            jobs_total=(
                run_metadata.num_trials
                * run_metadata.num_subtrials_per_trial
            ),
            jobs_ready=(
                run_metadata.num_trials
                * run_metadata.num_subtrials_per_trial
            ),
            message="run directory created",
        ),
        dir_,
        overwrite=True,
    )
    if campaign is not None:
        with open(paths.campaign, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                _campaign_snapshot(campaign),
                f,
                sort_keys=False,
            )
        # Keep a copy of the decay template for provenance.
        shutil.copy2(campaign.template_dec_path, dir_ / "template.dec")
    return dir_


def setup_from_campaign(
    campaign: CampaignConfig,
    *,
    exist_ok: bool = False,
) -> Path:
    run_metadata = campaign.to_run_metadata()
    return setup_run_dir(
        run_metadata,
        campaign.parent_dir_path,
        campaign=campaign,
        exist_ok=exist_ok,
    )
