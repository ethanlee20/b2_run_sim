"""Deterministic Belle II campaign executor for humans and LLM agents."""

from .api import (
    derive_job_seed,
    derive_param_seed,
    export,
    plan,
    poll,
    report,
    resolve_run_dir,
    retry_failed,
    setup,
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
    gate_diff_profile,
    gate_doctor,
    gate_ssh_config,
    gate_update_profile,
)
from .params import ParamSpec, ProfileParamsSchema
from .model import (
    Campaign,
    CCDConfig,
    Interval,
    JobRecord,
    RunPaths,
    RunStatus,
    StateCounts,
    Trial,
    TrialPaths,
)

__all__ = [
    "Campaign",
    "CCDConfig",
    "GateClient",
    "GateConfig",
    "GateError",
    "Interval",
    "JobRecord",
    "ParamSpec",
    "ProfileParamsSchema",
    "RunPaths",
    "RunStatus",
    "StateCounts",
    "Trial",
    "TrialPaths",
    "derive_job_seed",
    "derive_param_seed",
    "validate",
    "plan",
    "setup",
    "submit",
    "poll",
    "report",
    "export",
    "retry_failed",
    "resolve_run_dir",
    "gate_init",
    "gate_add_profile",
    "gate_diff_profile",
    "gate_update_profile",
    "gate_dispatch",
    "gate_doctor",
    "gate_ssh_config",
]
