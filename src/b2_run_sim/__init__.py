"""Deterministic Belle II campaign executor for humans and LLM agents."""

from .api import (
    derive_job_seed,
    derive_param_seed,
    export,
    plan,
    resolve_run_dir,
    setup,
    status,
    submit,
    validate,
)
from .client import GateClient, GateError
from .gate import (
    GateConfig,
    gate_add_profile,
    gate_dispatch,
    gate_init,
)
from .gate_admin import (
    gate_doctor,
    gate_ssh_config,
    gate_update_profile,
)
from .params import ParamSpec, ProfileParamsSchema
from .model import (
    Campaign,
    CCDSampling,
    GridSampling,
    Interval,
    JobRecord,
    RandomSampling,
    RunPaths,
    RunStatus,
    SamplingConfig,
    StateCounts,
    Trial,
    TrialPaths,
)

__all__ = [
    "Campaign",
    "CCDSampling",
    "GateClient",
    "GateConfig",
    "GateError",
    "GridSampling",
    "Interval",
    "JobRecord",
    "ParamSpec",
    "ProfileParamsSchema",
    "RandomSampling",
    "RunPaths",
    "RunStatus",
    "SamplingConfig",
    "StateCounts",
    "Trial",
    "TrialPaths",
    "derive_job_seed",
    "derive_param_seed",
    "validate",
    "plan",
    "setup",
    "submit",
    "status",
    "export",
    "resolve_run_dir",
    "gate_init",
    "gate_add_profile",
    "gate_update_profile",
    "gate_dispatch",
    "gate_doctor",
    "gate_ssh_config",
]
