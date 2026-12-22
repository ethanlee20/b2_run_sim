"""Simple, auditable SSH forced-command gate for autonomous MC campaigns.

Read top-to-bottom to verify all four security guarantees:
1. No shell: SSH_ORIGINAL_COMMAND is split with shlex and matched against an
   explicit verb allowlist.
2. Confinement: every AI read/write is confined to ``work_dir`` via
   ``safe_subpath`` (strict identifier regex, ``is_relative_to``, and symlink
   rejection).
3. No AI-supplied code: steering files live read-only under
   ``gate_dir/profiles/<name>/`` (never writable through the gate).
4. Guardrails & audit: caps jobs, events, retries, queues, and disk usage;
   ``cancel`` kills only job IDs recorded in that split; every call is logged.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from subprocess import run
from typing import Any, BinaryIO, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from . import api
from .model import (
    Campaign,
    atomic_write,
    file_sha256,
    format_error,
)
from .params import ProfileParamsSchema
from .runner import (
    LSF_LIVE_STATES,
    LSF_TIMEOUT_SEC,
    active_job_ids,
    query_lsf,
    refresh_run_status,
)

DEFAULT_GATE_DIR = Path("~/b2_ai_gate")
DEFAULT_WORK_DIR = Path("~/ai_work")
DEFAULT_B2_TOOLS = Path("/cvmfs/belle.cern.ch/tools/b2setup")
DEFAULT_LSF_PROFILES = (
    Path("/opt/lsf/conf/profile.lsf"),
    Path("/etc/profile.d/lsf.sh"),
)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
RELEASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MAX_COMMAND_LEN = 4096
FETCH_EXTS = frozenset({".parquet", ".json"})
READ_ONLY_VERBS = frozenset({"info", "show-profile", "status", "fetch"})
DEC_INCLUDE_RE = re.compile(r"^\s*include\b", re.IGNORECASE)
DEC_BAD_CHARS_RE = re.compile(r"[~$\\/]|\.\.")
ALLOWED_YAML_KEYS = frozenset(
    {
        "total_num_events",
        "num_subtrials_per_trial",
        "sampling",
        "seed",
        "parameter_bounds",
        "sim_params",
        "recon_params",
        "queue",
        "max_jobs",
        "max_retries",
    }
)
FORBIDDEN_DEC_RE = re.compile(
    r"(^|[\s/\\])\.\.([\s/\\]|$)|(^|[\s\"'])/[A-Za-z0-9_.-]+/|\.ssh",
    re.IGNORECASE,
)


AUTHORIZED_KEYS_OPTS = (
    "no-port-forwarding",
    "no-X11-forwarding",
    "no-agent-forwarding",
    "no-pty",
    "no-user-rc",
)


def authorized_keys_prefix(dispatch_path: Path | str) -> str:
    """Build the locked-down ``authorized_keys`` forced-command option prefix."""
    opts = ",".join(AUTHORIZED_KEYS_OPTS)
    return f'command="{dispatch_path}",{opts}'


@dataclass(frozen=True)
class ProfilePaths:
    root: Path

    @property
    def sim(self) -> Path:
        return self.root / "steer_sim.py"

    @property
    def recon(self) -> Path:
        return self.root / "steer_recon.py"

    @property
    def params_schema(self) -> Path:
        return self.root / "params_schema.yaml"

    @property
    def description(self) -> Path:
        return self.root / "description.txt"


def install_readonly(src: Path | str, dst: Path) -> Path:
    """Copy a human-reviewed file into ``gate_dir`` and mark it read-only."""
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"File not found: {src_path}")
    try:
        if dst.exists():
            os.chmod(dst, 0o600)
        shutil.copy2(src_path, dst)
        os.chmod(dst, 0o444)
    except OSError:
        shutil.copy2(src_path, dst)
    return dst


def _iter_campaigns(work_dir: Path) -> list[Path]:
    """Return sorted, non-symlink campaign directories inside ``work_dir``."""
    if not work_dir.is_dir():
        return []
    return [
        path
        for path in sorted(work_dir.iterdir())
        if path.is_dir() and not path.is_symlink() and NAME_RE.match(path.name)
    ]


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate_dir: str
    work_dir: str
    b2_release: str | None = None
    b2_tools: str | None = None
    lsf_profile: str | None = None
    max_jobs_per_split: PositiveInt = 500
    max_active_jobs_total: PositiveInt = 500
    max_events_per_split: PositiveInt = 3_000_000
    max_campaigns: PositiveInt = 20
    max_splits_per_campaign: PositiveInt = 20
    max_disk_pct: float = Field(default=80.0, gt=0.0, le=99.0)
    max_retries: int = Field(default=2, ge=0)
    allowed_queues: list[str] = Field(default_factory=lambda: ["s", "l"])

    @property
    def gate_dir_path(self) -> Path:
        return Path(self.gate_dir).expanduser().resolve()

    @property
    def work_dir_path(self) -> Path:
        return Path(self.work_dir).expanduser().resolve()

    @model_validator(mode="after")
    def _check_config(self) -> GateConfig:
        gate_path = self.gate_dir_path
        work_path = self.work_dir_path
        for protected in (gate_path, (Path.home() / ".ssh").resolve()):
            if (
                work_path == protected
                or work_path.is_relative_to(protected)
                or protected.is_relative_to(work_path)
            ):
                raise ValueError(
                    f"work_dir ({work_path}) must not overlap {protected}"
                )
        if self.b2_release and not RELEASE_RE.match(self.b2_release):
            raise ValueError(f"Invalid b2_release: {self.b2_release!r}")
        if self.b2_tools and not self.b2_release:
            raise ValueError("b2_tools requires b2_release")
        return self

    @classmethod
    def load(cls, gate_dir: Path | str) -> GateConfig:
        path = Path(gate_dir).expanduser().resolve() / "gate.yaml"
        return cls.model_validate(yaml.safe_load(path.read_text("utf-8")))


# --- Core security checks & shared gate primitives --------------------------

def validate_name(value: str, label: str = "name") -> str:
    """Validate that an identifier matches the strict lowercase safe regex."""
    if not NAME_RE.match(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def safe_subpath(root: Path, *parts: str) -> Path:
    """Resolve ``parts`` strictly inside ``root``, rejecting traversal/symlinks."""
    base = root.resolve()
    current = base
    for raw in parts:
        rel_path = Path(raw)
        if rel_path.is_absolute():
            raise ValueError(f"Absolute path forbidden: {raw!r}")
        for part in rel_path.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError(f"Path escapes root: {raw!r}")
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Symlink forbidden: {current}")
    target = current.resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Path escapes root: {target}")
    return target


def _validate_dec_text(text: str) -> None:
    """Reject EvtGen ``Include`` directives and path/shell syntax in ``dec.dec``."""
    if FORBIDDEN_DEC_RE.search(text):
        raise ValueError("Forbidden path pattern in dec.dec")
    for raw_line in text.splitlines():
        code = raw_line.split("#", 1)[0]
        if DEC_INCLUDE_RE.search(code):
            raise ValueError("EvtGen Include directive is forbidden in dec.dec")
        if DEC_BAD_CHARS_RE.search(code):
            raise ValueError("Forbidden path/variable syntax in dec.dec")


def _iter_profile_names(gate_dir: Path) -> list[str]:
    """Return sorted names of valid profiles installed under ``gate_dir``."""
    profiles_root = gate_dir / "profiles"
    if not profiles_root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in profiles_root.iterdir()
        if entry.is_dir()
        and not entry.is_symlink()
        and NAME_RE.match(entry.name)
        and (entry / "steer_sim.py").is_file()
        and (entry / "steer_recon.py").is_file()
    )


def profile_files(gate_dir: Path, name: str) -> tuple[Path, Path]:
    """Return validated ``(steer_sim, steer_recon)`` paths for a profile."""
    profile_paths = ProfilePaths(
        safe_subpath(gate_dir / "profiles", validate_name(name, "profile"))
    )
    sim_path = safe_subpath(profile_paths.root, profile_paths.sim.name)
    recon_path = safe_subpath(profile_paths.root, profile_paths.recon.name)
    if not (sim_path.is_file() and recon_path.is_file()):
        raise FileNotFoundError(f"Profile {name!r} missing steer_sim/recon.py")
    return sim_path, recon_path


def profile_description(profile_dir: Path) -> str:
    """Return the optional human description stored for a profile."""
    desc_path = ProfilePaths(profile_dir).description
    if not desc_path.is_file() or desc_path.is_symlink():
        return ""
    return desc_path.read_text("utf-8").strip()


def profile_schema(
    profile_dir: Path,
) -> tuple[Path | None, ProfileParamsSchema | None]:
    """Load a profile's optional ``params_schema.yaml`` with symlink checks."""
    schema_path = ProfilePaths(profile_dir).params_schema
    if schema_path.is_symlink():
        raise ValueError(f"Symlink forbidden: {schema_path}")
    if not schema_path.is_file():
        return None, None
    checked = safe_subpath(profile_dir, schema_path.name)
    return checked, ProfileParamsSchema.load(checked)


def _profile_summary(gate_dir: Path, name: str) -> dict[str, Any]:
    """Build the public metadata summary (hashes, description, schema) for a profile."""
    sim_path, recon_path = profile_files(gate_dir, name)
    schema_path, schema = profile_schema(sim_path.parent)
    summary: dict[str, Any] = {
        "description": profile_description(sim_path.parent),
        "sim_sha256": file_sha256(sim_path),
        "recon_sha256": file_sha256(recon_path),
        "params_schema": None if schema is None else schema.to_public_dict(),
    }
    if schema_path is not None:
        summary["params_schema_sha256"] = file_sha256(schema_path)
    return summary


def _validate_profile_params(
    profile_dir: Path,
    sim_params: Any,
    recon_params: Any,
    *,
    expected_schema_hash: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Validate ``sim_params``/``recon_params`` against a profile's schema."""
    schema_path, schema = profile_schema(profile_dir)
    if schema is None:
        if sim_params or recon_params or expected_schema_hash is not None:
            raise ValueError(
                f"Profile {profile_dir.name!r} does not declare"
                " params_schema.yaml"
            )
        return {}, {}, None

    assert schema_path is not None
    actual_hash = file_sha256(schema_path)
    if (
        expected_schema_hash is not None
        and actual_hash != expected_schema_hash
    ):
        raise RuntimeError(
            f"params_schema.yaml hash changed since setup: {schema_path}"
        )
    valid_sim, valid_recon = schema.validate_params(sim_params, recon_params)
    return valid_sim, valid_recon, actual_hash


def _verify_campaign(
    cfg: GateConfig, yaml_path: Path, campaign_name: str, split: str
) -> Campaign:
    """Verify a campaign YAML satisfies all gate caps, confinement, and hashes."""
    gate_path, work_path = cfg.gate_dir_path, cfg.work_dir_path
    campaign = Campaign.load(yaml_path)
    campaign_root = safe_subpath(work_path, campaign_name)
    if campaign.split != split or campaign.run_dir != (
        campaign_root / "data" / split
    ):
        raise ValueError("Campaign split or run_dir mismatch")
    if campaign.template_dec_path != (campaign_root / "dec.dec") or (
        campaign.keep_sim
    ):
        raise ValueError("Invalid template_dec or keep_sim=True")
    if campaign.queue not in cfg.allowed_queues:
        raise ValueError(
            f"Queue {campaign.queue!r} not in {cfg.allowed_queues}"
        )
    if campaign.total_num_events > cfg.max_events_per_split:
        raise ValueError(f"Events exceed limit ({cfg.max_events_per_split})")
    if campaign.jobs_total > cfg.max_jobs_per_split:
        raise ValueError(f"Jobs exceed limit ({cfg.max_jobs_per_split})")
    if campaign.max_retries is None or campaign.max_retries > cfg.max_retries:
        raise ValueError(f"max_retries exceeds limit ({cfg.max_retries})")

    profiles_root = (gate_path / "profiles").resolve()
    for steer_path, expected_hash in (
        (campaign.sim_steer_path, campaign.sim_steer_hash),
        (campaign.recon_steer_path, campaign.recon_steer_hash),
    ):
        if not steer_path.is_relative_to(profiles_root):
            raise RuntimeError(
                f"Steering file outside approved profiles: {steer_path}"
            )
        rel_parts = steer_path.relative_to(profiles_root).parts
        checked = safe_subpath(profiles_root, *rel_parts)
        if not checked.is_file():
            raise RuntimeError(f"Approved steering file missing: {steer_path}")
        if expected_hash is not None and file_sha256(checked) != expected_hash:
            raise RuntimeError(
                f"Steering file hash changed since setup: {steer_path}"
            )
    if campaign.sim_steer_path.parent != campaign.recon_steer_path.parent:
        raise RuntimeError(
            "sim_steer and recon_steer must belong to the same profile"
        )

    valid_sim, valid_recon, _ = _validate_profile_params(
        campaign.sim_steer_path.parent,
        campaign.sim_params,
        campaign.recon_params,
        expected_schema_hash=campaign.params_schema_hash,
    )
    if valid_sim != campaign.sim_params or (
        valid_recon != campaign.recon_params
    ):
        raise ValueError(
            "Campaign sim_params/recon_params do not match canonical"
            " schema validation"
        )
    return campaign


def disk_used_pct(path: Path) -> float:
    """Return filesystem disk usage percentage (0..100) for ``path``."""
    usage = shutil.disk_usage(path)
    return round(100.0 * usage.used / max(usage.total, 1), 2)


def _has_live_jobs(run_dir: Path) -> bool:
    """Return True if ``run_dir`` has any active LSF jobs (fail-closed)."""
    job_ids = active_job_ids(run_dir)
    if not job_ids:
        return False
    live_states = query_lsf(job_ids)
    return live_states is None or any(
        state in LSF_LIVE_STATES for state in live_states.values()
    )


def _live_active_job_count(work_dir: Path) -> int:
    """Count live submitted/running LSF jobs across all campaigns in ``work_dir``."""
    job_ids: set[str] = set()
    for campaign_dir in _iter_campaigns(work_dir):
        data_dir = campaign_dir / "data"
        if not data_dir.is_dir() or data_dir.is_symlink():
            continue
        for split_dir in data_dir.iterdir():
            if split_dir.is_dir() and not split_dir.is_symlink():
                job_ids.update(active_job_ids(split_dir))
    if not job_ids:
        return 0
    live_states = query_lsf(sorted(job_ids))
    if live_states is None:
        return len(job_ids)
    return sum(
        1 for state in live_states.values() if state in LSF_LIVE_STATES
    )


# --- Human setup (never reachable over the restricted SSH key) --------------

def _detect_lsf_profile() -> str | None:
    """Return the first standard LSF profile script present on disk."""
    for candidate in DEFAULT_LSF_PROFILES:
        if candidate.is_file():
            return str(candidate)
    return None


def _resolve_opt_path(path: Path | str | None) -> str | None:
    """Resolve an optional path to an absolute string, or return None."""
    if path is None or str(path) == "":
        return None
    return str(Path(path).expanduser().resolve())


def _render_dispatch(
    *,
    python_exe: str,
    gate_dir: Path,
    lsf_profile: str | None,
    b2_release: str | None,
    b2_tools: str | None,
) -> str:
    """Render the SSH forced-command ``dispatch.sh`` bash script."""
    quote = shlex.quote
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"LSF_PROFILE={quote(lsf_profile) if lsf_profile else ''}",
            f"B2_RELEASE={quote(b2_release) if b2_release else ''}",
            f"B2_TOOLS={quote(b2_tools) if b2_tools else ''}",
            'CMD="${SSH_ORIGINAL_COMMAND:-}"',
            'CMD="${CMD#"${CMD%%[![:space:]]*}"}"',
            "",
            "load_lsf() {",
            '  [ -n "$LSF_PROFILE" ] && [ -f "$LSF_PROFILE" ]'
            ' && source "$LSF_PROFILE" </dev/null >/dev/null 2>&1',
            "}",
            "",
            "load_b2() {",
            '  [ -n "$B2_RELEASE" ] && [ -f "$B2_TOOLS" ]'
            ' && source "$B2_TOOLS" "$B2_RELEASE" </dev/null >/dev/null 2>&1',
            "}",
            "",
            'case "$CMD" in',
            '  ""|info|show-profile[[:space:]]*|put-dec[[:space:]]*'
            "|put-campaign[[:space:]]*|setup[[:space:]]*|fetch[[:space:]]*)",
            "    ;;",
            "  status[[:space:]]*|cancel[[:space:]]*"
            "|export[[:space:]]*|clean[[:space:]]*)",
            "    load_lsf",
            "    ;;",
            "  submit[[:space:]]*)",
            "    load_lsf",
            '    case " $CMD " in',
            "      *[[:space:]]--dry-run[[:space:]]*) ;;",
            "      *) load_b2 ;;",
            "    esac",
            "    ;;",
            "  *)",
            "    ;;",
            "esac",
            "",
            f"exec {quote(python_exe)} -m b2_run_sim.cli gate dispatch"
            f" --gate-dir {quote(str(gate_dir))}",
            "",
        ]
    )


def gate_init(
    *,
    gate_dir: Path | str = DEFAULT_GATE_DIR,
    work_dir: Path | str = DEFAULT_WORK_DIR,
    b2_release: str | None = None,
    b2_tools: Path | str | None = None,
    lsf_profile: Path | str | None = None,
    auto_lsf_profile: bool = True,
    max_jobs_per_split: int = 500,
    max_active_jobs_total: int = 500,
    max_events_per_split: int = 3_000_000,
    max_campaigns: int = 20,
    max_splits_per_campaign: int = 20,
    max_disk_pct: float = 80.0,
    max_retries: int = 2,
    allowed_queues: list[str] | None = None,
    overwrite: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Create ``gate.yaml``, ``work_dir``, and SSH forced-command wrapper."""
    gate_path = Path(gate_dir).expanduser().resolve()
    work_path = Path(work_dir).expanduser().resolve()
    if (gate_path / "gate.yaml").exists() and not overwrite:
        raise FileExistsError(
            f"Gate already exists: {gate_path / 'gate.yaml'}"
        )

    raw_b2_tools = (
        b2_tools
        if b2_tools is not None
        else (DEFAULT_B2_TOOLS if b2_release is not None else None)
    )
    b2_tools_str = _resolve_opt_path(raw_b2_tools)

    lsf_profile_str = _resolve_opt_path(lsf_profile)
    if lsf_profile is None and auto_lsf_profile:
        lsf_profile_str = _detect_lsf_profile()

    cfg = GateConfig(
        gate_dir=str(gate_path),
        work_dir=str(work_path),
        b2_release=b2_release,
        b2_tools=b2_tools_str,
        lsf_profile=lsf_profile_str,
        max_jobs_per_split=max_jobs_per_split,
        max_active_jobs_total=max_active_jobs_total,
        max_events_per_split=max_events_per_split,
        max_campaigns=max_campaigns,
        max_splits_per_campaign=max_splits_per_campaign,
        max_disk_pct=max_disk_pct,
        max_retries=max_retries,
        allowed_queues=allowed_queues or ["s", "l"],
    )
    for label, path_str in (
        ("b2setup", cfg.b2_tools),
        ("lsf_profile", cfg.lsf_profile),
    ):
        if path_str and not Path(path_str).is_file():
            raise FileNotFoundError(f"{label} not found: {path_str}")
    (gate_path / "profiles").mkdir(parents=True, exist_ok=True)
    work_path.mkdir(parents=True, exist_ok=True)
    atomic_write(
        gate_path / "gate.yaml",
        yaml.safe_dump(cfg.model_dump(), sort_keys=False),
    )

    # Preserve the venv symlink basename so Python still discovers pyvenv.cfg!
    py_path = Path(sys.executable)
    python_exe = str(py_path.parent.resolve() / py_path.name)
    dispatch = gate_path / "dispatch.sh"
    atomic_write(
        dispatch,
        _render_dispatch(
            python_exe=python_exe,
            gate_dir=gate_path,
            lsf_profile=lsf_profile_str,
            b2_release=b2_release,
            b2_tools=b2_tools_str,
        ),
    )
    for path, mode in (
        (gate_path, 0o700),
        (gate_path / "gate.yaml", 0o600),
        (dispatch, 0o700),
    ):
        try:
            os.chmod(path, mode)
        except OSError:
            pass
    verification: list[dict[str, str]] = []
    if verify:
        from .gate_admin import verify_gate_core

        verification = verify_gate_core(gate_path)
    return {
        "ok": True,
        "gate_dir": str(gate_path),
        "work_dir": str(work_path),
        "dispatch_script": str(dispatch),
        "lsf_profile": lsf_profile_str,
        "b2_release": b2_release,
        "verification": verification,
        "authorized_keys_prefix": authorized_keys_prefix(dispatch),
    }


def gate_add_profile(
    gate_dir: Path | str,
    name: str,
    sim_steer: Path | str,
    recon_steer: Path | str,
    *,
    params_schema: Path | str | None = None,
    description: str = "",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Install a human-reviewed steering pair read-only under ``profiles/``."""
    gate_path = GateConfig.load(gate_dir).gate_dir_path
    profile_paths = ProfilePaths(
        safe_subpath(gate_path / "profiles", validate_name(name, "profile"))
    )
    if profile_paths.root.exists() and not overwrite:
        raise FileExistsError(f"Profile {name!r} already exists")
    if params_schema is not None:
        schema_src = Path(params_schema).expanduser().resolve()
        if not schema_src.is_file():
            raise FileNotFoundError(f"params_schema not found: {schema_src}")
        ProfileParamsSchema.load(schema_src)
    profile_paths.root.mkdir(parents=True, exist_ok=True)
    install_readonly(sim_steer, profile_paths.sim)
    install_readonly(recon_steer, profile_paths.recon)
    if params_schema is not None:
        install_readonly(params_schema, profile_paths.params_schema)
    elif overwrite and profile_paths.params_schema.exists():
        try:
            os.chmod(profile_paths.params_schema, 0o600)
        except OSError:
            pass
        profile_paths.params_schema.unlink()
    if description:
        atomic_write(profile_paths.description, description.strip() + "\n")
    result: dict[str, Any] = {
        "ok": True,
        "profile": name,
        "sim_sha256": file_sha256(profile_paths.sim),
        "recon_sha256": file_sha256(profile_paths.recon),
    }
    if params_schema is not None:
        result["params_schema_sha256"] = file_sha256(
            profile_paths.params_schema
        )
    return result


# --- Restricted SSH command dispatcher --------------------------------------

@dataclass(frozen=True)
class _VerbCtx:
    cfg: GateConfig
    gate_dir: Path
    work_dir: Path
    stdin: BinaryIO
    stdout: BinaryIO
    backend: Literal["lsf", "local"]


def _require_args(
    verb: str, args: list[str], min_args: int, max_args: int | None = None
) -> None:
    """Validate that a gate verb received between ``min_args`` and ``max_args``."""
    upper = min_args if max_args is None else max_args
    if not (min_args <= len(args) <= upper):
        raise ValueError(f"Unknown verb or arguments: {verb!r}")


def _verb_info(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``info``: list profiles, schemas, limits, disk %, and campaigns."""
    _require_args("info", args, 0)
    profiles = _iter_profile_names(ctx.gate_dir)
    profile_details = {
        name: _profile_summary(ctx.gate_dir, name) for name in profiles
    }
    campaigns: dict[str, Any] = {}
    for campaign_dir in _iter_campaigns(ctx.work_dir):
        data_dir, exports_dir = campaign_dir / "data", campaign_dir / "exports"
        campaigns[campaign_dir.name] = {
            "splits": sorted(
                path.name for path in data_dir.iterdir() if path.is_dir()
            )
            if data_dir.is_dir()
            else [],
            "exports": [
                {
                    "path": path.relative_to(exports_dir).as_posix(),
                    "bytes": path.stat().st_size,
                }
                for path in sorted(exports_dir.rglob("*"))
                if path.is_file()
                and not path.is_symlink()
                and path.suffix.lower() in FETCH_EXTS
            ]
            if exports_dir.is_dir()
            else [],
        }
    return {
        "ok": True,
        "b2_release": ctx.cfg.b2_release,
        "profiles": profiles,
        "profile_details": profile_details,
        "limits": {
            "allowed_queues": ctx.cfg.allowed_queues,
            "max_jobs_per_split": ctx.cfg.max_jobs_per_split,
            "max_active_jobs_total": ctx.cfg.max_active_jobs_total,
            "max_events_per_split": ctx.cfg.max_events_per_split,
            "max_campaigns": ctx.cfg.max_campaigns,
            "max_splits_per_campaign": ctx.cfg.max_splits_per_campaign,
            "max_disk_pct": ctx.cfg.max_disk_pct,
            "max_retries": ctx.cfg.max_retries,
        },
        "disk_used_pct": disk_used_pct(ctx.work_dir),
        "campaigns": campaigns,
    }


def _verb_show_profile(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``show-profile <profile>``: return read-only scripts & schema."""
    _require_args("show-profile", args, 1)
    profile_name = validate_name(args[0], "profile")
    sim_path, recon_path = profile_files(ctx.gate_dir, profile_name)
    return {
        "ok": True,
        "profile": profile_name,
        **_profile_summary(ctx.gate_dir, profile_name),
        "steer_sim": sim_path.read_text("utf-8"),
        "steer_recon": recon_path.read_text("utf-8"),
    }


def _verb_put_dec(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``put-dec <campaign>``: validate and write ``dec.dec`` from stdin."""
    _require_args("put-dec", args, 1)
    campaign = validate_name(args[0], "campaign")
    raw = ctx.stdin.read(16_385)
    if not raw or len(raw) > 16_384 or b"\x00" in raw:
        raise ValueError("dec.dec must be 1..16384 bytes without NULs")
    text = raw.decode("utf-8")
    _validate_dec_text(text)
    campaign_dir = safe_subpath(ctx.work_dir, campaign)
    if (
        not campaign_dir.exists()
        and len(_iter_campaigns(ctx.work_dir)) >= ctx.cfg.max_campaigns
    ):
        raise RuntimeError(
            f"Campaign limit reached ({ctx.cfg.max_campaigns})"
        )
    data_dir = campaign_dir / "data"
    if data_dir.is_dir() and not data_dir.is_symlink():
        for split_dir in data_dir.iterdir():
            if split_dir.is_dir() and _has_live_jobs(split_dir):
                raise RuntimeError(
                    "Active jobs remain in campaign; "
                    "cancel before replacing dec.dec"
                )
    campaign_dir.mkdir(parents=True, exist_ok=True)
    dec_path = safe_subpath(campaign_dir, "dec.dec")
    atomic_write(dec_path, text)
    return {
        "ok": True,
        "campaign": campaign,
        "sha256": file_sha256(dec_path),
    }


def _build_pinned_campaign(
    cfg: GateConfig,
    parsed: dict[str, Any],
    *,
    split: str,
    sim_path: Path,
    recon_path: Path,
    sim_params: dict[str, Any],
    recon_params: dict[str, Any],
    schema_hash: str | None,
) -> dict[str, Any]:
    """Merge AI-supplied physics YAML with server-pinned paths and limits."""
    req_jobs = parsed.get("max_jobs")
    req_retries = parsed.get("max_retries")
    return {
        **parsed,
        "split": split,
        "parent_dir": "data",
        "sim_steer": str(sim_path),
        "recon_steer": str(recon_path),
        "template_dec": "dec.dec",
        "keep_sim": False,
        "sim_params": sim_params,
        "recon_params": recon_params,
        "params_schema_hash": schema_hash,
        "queue": str(parsed.get("queue", cfg.allowed_queues[0])),
        "max_jobs": (
            cfg.max_jobs_per_split
            if req_jobs is None
            else min(int(req_jobs), cfg.max_jobs_per_split)
        ),
        "max_retries": (
            cfg.max_retries
            if req_retries is None
            else min(int(req_retries), cfg.max_retries)
        ),
    }


def _verb_put_campaign(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``put-campaign <camp> <split> <profile>``: pin & validate YAML."""
    _require_args("put-campaign", args, 3)
    campaign = validate_name(args[0])
    split = validate_name(args[1])
    profile_name = validate_name(args[2])
    sim_path, recon_path = profile_files(ctx.gate_dir, profile_name)
    raw = ctx.stdin.read(16_385)
    if not raw or len(raw) > 16_384:
        raise ValueError("campaign YAML must be 1..16384 bytes")
    parsed = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("campaign YAML must be a mapping")
    extra = sorted(set(parsed) - ALLOWED_YAML_KEYS)
    if extra:
        raise ValueError(f"Disallowed YAML keys: {extra}")

    campaign_dir = safe_subpath(ctx.work_dir, campaign)
    if not safe_subpath(campaign_dir, "dec.dec").is_file():
        raise FileNotFoundError(f"Upload dec.dec first: put-dec {campaign}")
    campaign_yaml = safe_subpath(campaign_dir, f"campaign_{split}.yaml")
    if not campaign_yaml.exists():
        existing_splits = sum(
            1 for path in campaign_dir.glob("campaign_*.yaml") if path.is_file()
        )
        if existing_splits >= ctx.cfg.max_splits_per_campaign:
            raise RuntimeError(
                f"Split limit reached ({ctx.cfg.max_splits_per_campaign})"
            )
    split_dir = safe_subpath(campaign_dir, "data", split)
    if split_dir.is_dir() and _has_live_jobs(split_dir):
        raise RuntimeError(
            "Active jobs remain in split; cancel before replacing campaign"
        )

    valid_sim, valid_recon, schema_hash = _validate_profile_params(
        sim_path.parent,
        parsed.get("sim_params"),
        parsed.get("recon_params"),
    )
    pinned = _build_pinned_campaign(
        ctx.cfg,
        parsed,
        split=split,
        sim_path=sim_path,
        recon_path=recon_path,
        sim_params=valid_sim,
        recon_params=valid_recon,
        schema_hash=schema_hash,
    )
    tmp_yaml = safe_subpath(campaign_dir, f".campaign_{split}.tmp.yaml")
    try:
        atomic_write(tmp_yaml, yaml.safe_dump(pinned, sort_keys=False))
        _verify_campaign(ctx.cfg, tmp_yaml, campaign, split)
        plan_res = api.plan(tmp_yaml)
        if not plan_res.get("ok"):
            raise ValueError("; ".join(plan_res.get("issues", ["invalid"])))
        os.replace(tmp_yaml, campaign_yaml)
    finally:
        tmp_yaml.unlink(missing_ok=True)
    return {
        "ok": True,
        "campaign": campaign,
        "split": split,
        "plan": plan_res,
    }


def _verb_setup(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``setup <camp> <split> [--exist-ok]``: build trial directories."""
    _require_args("setup", args, 2, 3)
    if len(args) == 3 and args[2] != "--exist-ok":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    campaign, split = validate_name(args[0]), validate_name(args[1])
    campaign_yaml = safe_subpath(
        ctx.work_dir, campaign, f"campaign_{split}.yaml"
    )
    _verify_campaign(ctx.cfg, campaign_yaml, campaign, split)
    return api.setup(campaign_yaml, exist_ok=(len(args) == 3))


def _verb_submit(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``submit <camp> <split> [--dry-run] [--failed] [--verbose]``."""
    if len(args) < 2:
        raise ValueError("Unknown verb or arguments: 'submit'")
    campaign, split = validate_name(args[0]), validate_name(args[1])
    flags = set(args[2:])
    if not flags <= {"--dry-run", "--failed", "--verbose"}:
        raise ValueError(f"Unknown flags: {sorted(flags)}")
    dry_run = "--dry-run" in flags
    verbose_out = "--verbose" in flags
    campaign_yaml = safe_subpath(
        ctx.work_dir, campaign, f"campaign_{split}.yaml"
    )
    _verify_campaign(ctx.cfg, campaign_yaml, campaign, split)
    frozen_yaml = safe_subpath(
        ctx.work_dir, campaign, "data", split, "campaign.yaml"
    )
    if frozen_yaml.is_file():
        _verify_campaign(ctx.cfg, frozen_yaml, campaign, split)
    if not dry_run:
        if disk_used_pct(ctx.work_dir) > ctx.cfg.max_disk_pct:
            raise RuntimeError(
                f"Disk exceeds limit ({ctx.cfg.max_disk_pct}%)"
            )
        plan_dry = api.submit(
            campaign_yaml,
            dry_run=True,
            yes=False,
            only_failed="--failed" in flags,
            backend=ctx.backend,
            verbose=False,
        )
        planned_count = int(plan_dry.get("planned_jobs", 0))
        active_count = _live_active_job_count(ctx.work_dir)
        if active_count + planned_count > ctx.cfg.max_active_jobs_total:
            raise RuntimeError(
                f"Active jobs ({active_count}) + planned ({planned_count}) "
                f"exceeds max_active_jobs_total "
                f"({ctx.cfg.max_active_jobs_total})"
            )
    result = api.submit(
        campaign_yaml,
        dry_run=dry_run,
        yes=not dry_run,
        only_failed="--failed" in flags,
        backend=ctx.backend,
        verbose=False,
    )
    if not verbose_out:
        result = {k: v for k, v in result.items() if k != "jobs"}
    return result


def _verb_status(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``status <camp> <split> [--no-bjobs]``: report job & disk state."""
    _require_args("status", args, 2, 3)
    if len(args) == 3 and args[2] != "--no-bjobs":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    run_dir = safe_subpath(
        ctx.work_dir, validate_name(args[0]), "data", validate_name(args[1])
    )
    result = api.status(
        run_dir, log_tail_lines=20, query_lsf=(len(args) == 2)
    )
    result["disk_used_pct"] = disk_used_pct(ctx.work_dir)
    return result


def _verb_cancel(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``cancel <camp> <split>``: ``bkill`` only jobs recorded in split."""
    _require_args("cancel", args, 2)
    run_dir = safe_subpath(
        ctx.work_dir, validate_name(args[0]), "data", validate_name(args[1])
    )
    refresh_run_status(run_dir, query_lsf_queue=True)
    job_ids = active_job_ids(run_dir)
    if not job_ids:
        return {"ok": True, "killed_job_ids": []}
    proc = run(
        ["bkill", *job_ids],
        capture_output=True,
        text=True,
        timeout=LSF_TIMEOUT_SEC,
        check=False,
    )
    return {"ok": proc.returncode == 0, "killed_job_ids": job_ids}


def _verb_export(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``export <camp> <split> [...]``: convert ROOT trees to Parquet."""
    if len(args) < 2:
        raise ValueError("Unknown verb or arguments: 'export'")
    campaign, split = validate_name(args[0]), validate_name(args[1])
    flags = set(args[2:])
    if not flags <= {"--float32", "--merge", "--allow-incomplete", "--no-bjobs"}:
        raise ValueError(f"Unknown flags: {sorted(flags)}")
    if disk_used_pct(ctx.work_dir) > ctx.cfg.max_disk_pct:
        raise RuntimeError(f"Disk exceeds limit ({ctx.cfg.max_disk_pct}%)")
    return api.export(
        safe_subpath(ctx.work_dir, campaign, "data", split),
        out_dir=safe_subpath(ctx.work_dir, campaign, "exports", split),
        float32=("--float32" in flags),
        compression="zstd",
        merge=("--merge" in flags),
        allow_incomplete=("--allow-incomplete" in flags),
        overwrite=True,
        query_lsf=("--no-bjobs" not in flags),
    )


def _verb_fetch(ctx: _VerbCtx, args: list[str]) -> None:
    """Handle ``fetch <camp> <relpath>``: stream exported Parquet/JSON to stdout."""
    _require_args("fetch", args, 2)
    campaign, rel_path = validate_name(args[0]), args[1]
    if rel_path.startswith(("/", "\\")) or ".." in Path(rel_path).parts:
        raise ValueError(f"Invalid path: {rel_path!r}")
    target = safe_subpath(ctx.work_dir, campaign, "exports", rel_path)
    if not target.is_file() or target.suffix.lower() not in FETCH_EXTS:
        raise ValueError(f"Fetch allowed only for {sorted(FETCH_EXTS)}")
    with open(target, "rb") as f:
        shutil.copyfileobj(f, ctx.stdout, length=1024 * 1024)
    ctx.stdout.flush()
    return None


def _verb_clean(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    """Handle ``clean <camp> <split> [--exports]``: remove inactive split files."""
    _require_args("clean", args, 2, 3)
    if len(args) == 3 and args[2] != "--exports":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    campaign, split = validate_name(args[0]), validate_name(args[1])
    kind = "exports" if len(args) == 3 else "data"
    target = safe_subpath(ctx.work_dir, campaign, kind, split)
    if kind == "data" and _has_live_jobs(target):
        raise RuntimeError("Active jobs remain; cancel before clean")
    if target.exists():
        shutil.rmtree(target)
    return {"ok": True, "removed": f"{campaign}/{kind}/{split}"}


_VERB_HANDLERS: dict[
    str, Callable[[_VerbCtx, list[str]], dict[str, Any] | None]
] = {
    "info": _verb_info,
    "show-profile": _verb_show_profile,
    "put-dec": _verb_put_dec,
    "put-campaign": _verb_put_campaign,
    "setup": _verb_setup,
    "submit": _verb_submit,
    "status": _verb_status,
    "cancel": _verb_cancel,
    "export": _verb_export,
    "fetch": _verb_fetch,
    "clean": _verb_clean,
}
ALLOWED_VERBS = frozenset(_VERB_HANDLERS)


def _run_verb(
    cfg: GateConfig,
    verb: str,
    args: list[str],
    stdin: BinaryIO,
    stdout: BinaryIO,
    backend: Literal["lsf", "local"],
) -> dict[str, Any] | None:
    """Dispatch one allowlisted verb with a populated ``_VerbCtx``."""
    handler = _VERB_HANDLERS.get(verb)
    if handler is None:
        raise ValueError(f"Unknown verb or arguments: {verb!r}")
    ctx = _VerbCtx(
        cfg=cfg,
        gate_dir=cfg.gate_dir_path,
        work_dir=cfg.work_dir_path,
        stdin=stdin,
        stdout=stdout,
        backend=backend,
    )
    return handler(ctx, args)


def _append_audit(log_path: Path, entry: dict[str, Any]) -> None:
    """Append one JSON-encoded audit line to ``audit.log``."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def gate_dispatch(
    gate_dir: Path | str,
    raw_command: str | None = None,
    *,
    stdin_stream: BinaryIO | None = None,
    stdout_stream: BinaryIO | None = None,
    backend: Literal["lsf", "local"] = "lsf",
) -> tuple[int, dict[str, Any] | None]:
    """Execute one forced SSH command and append an audit log line."""
    cfg = GateConfig.load(gate_dir)
    log_path = cfg.gate_dir_path / "audit.log"
    raw = (
        os.environ.get("SSH_ORIGINAL_COMMAND", "")
        if raw_command is None
        else raw_command
    ).strip()
    stdin = stdin_stream if stdin_stream is not None else sys.stdin.buffer
    stdout = stdout_stream if stdout_stream is not None else sys.stdout.buffer
    verb = ""
    try:
        if len(raw) > MAX_COMMAND_LEN:
            raise ValueError(f"Command exceeds {MAX_COMMAND_LEN} characters")
        tokens = shlex.split(raw) if raw else ["info"]
        verb = tokens[0]
        if verb not in ALLOWED_VERBS:
            raise ValueError(
                f"Disallowed verb {verb!r}; allowed: {sorted(ALLOWED_VERBS)}"
            )
        if verb not in READ_ONLY_VERBS:
            # Fail closed before any state mutation if audit.log is unwritable
            with open(log_path, "a", encoding="utf-8"):
                pass
        result = _run_verb(cfg, verb, tokens[1:], stdin, stdout, backend)
        ok = True if result is None else bool(result.get("ok", True))
        error = ""
    except Exception as exc:
        issues = format_error(exc)
        result, ok, error = (
            {"ok": False, "issues": issues},
            False,
            "; ".join(issues),
        )

    entry = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verb": verb or "<invalid>",
        "raw": raw[:300],
        "ok": ok,
        "error": error or None,
    }
    try:
        _append_audit(log_path, entry)
    except OSError as exc:
        if ok:
            return 1, {
                "ok": False,
                "issues": [f"Failed to write audit log: {exc}"],
            }
    return (0 if ok else 1), result
