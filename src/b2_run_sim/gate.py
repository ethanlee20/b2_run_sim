"""Simple, auditable SSH forced-command gate for autonomous MC campaigns.

Read top-to-bottom to verify all four security guarantees:
1. No shell: SSH_ORIGINAL_COMMAND is split with shlex and matched against an
   explicit verb allowlist.
2. Confinement: every AI read/write is confined to ``work_dir`` via ``_safe``
   (strict identifier regex, ``is_relative_to``, and symlink rejection).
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
    RunPaths,
    Trial,
    atomic_write,
    file_sha256,
    format_error,
)
from .params import ProfileParamsSchema
from .runner import LSF_TIMEOUT_SEC, query_lsf, refresh_run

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
        "num_trials",
        "num_subtrials_per_trial",
        "sampling_type",
        "seed",
        "parameter_bounds",
        "parameter_grid_counts",
        "ccd",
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


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate_dir: str
    work_dir: str
    setup_script: str | None = None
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

    @model_validator(mode="after")
    def _check_config(self) -> GateConfig:
        gd = Path(self.gate_dir).expanduser().resolve()
        wd = Path(self.work_dir).expanduser().resolve()
        for protected in (gd, (Path.home() / ".ssh").resolve()):
            if (
                wd == protected
                or wd.is_relative_to(protected)
                or protected.is_relative_to(wd)
            ):
                raise ValueError(f"work_dir ({wd}) must not overlap {protected}")
        if self.setup_script and self.b2_release:
            raise ValueError("Specify at most one of setup_script or b2_release")
        if self.b2_release and not RELEASE_RE.match(self.b2_release):
            raise ValueError(f"Invalid b2_release: {self.b2_release!r}")
        if self.b2_tools and not self.b2_release:
            raise ValueError("b2_tools requires b2_release")
        return self

    @classmethod
    def load(cls, gate_dir: Path | str) -> GateConfig:
        path = Path(gate_dir).expanduser().resolve() / "gate.yaml"
        return cls.model_validate(yaml.safe_load(path.read_text("utf-8")))


# --- Core security checks ---------------------------------------------------

def _name(val: str, label: str = "name") -> str:
    if not NAME_RE.match(val):
        raise ValueError(f"Invalid {label}: {val!r}")
    return val


def _safe(root: Path, *parts: str) -> Path:
    base = root.resolve()
    cur = base
    for raw in parts:
        p = Path(raw)
        if p.is_absolute():
            raise ValueError(f"Absolute path forbidden: {raw!r}")
        for part in p.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError(f"Path escapes root: {raw!r}")
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Symlink forbidden: {cur}")
    target = cur.resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Path escapes root: {target}")
    return target


def _validate_dec_text(text: str) -> None:
    if FORBIDDEN_DEC_RE.search(text):
        raise ValueError("Forbidden path pattern in dec.dec")
    for raw_line in text.splitlines():
        code = raw_line.split("#", 1)[0]
        if DEC_INCLUDE_RE.search(code):
            raise ValueError("EvtGen Include directive is forbidden in dec.dec")
        if DEC_BAD_CHARS_RE.search(code):
            raise ValueError("Forbidden path/variable syntax in dec.dec")


def _iter_profile_names(gate_dir: Path) -> list[str]:
    prof_root = gate_dir / "profiles"
    if not prof_root.is_dir():
        return []
    return sorted(
        p.name
        for p in prof_root.iterdir()
        if p.is_dir()
        and not p.is_symlink()
        and NAME_RE.match(p.name)
        and (p / "steer_sim.py").is_file()
        and (p / "steer_recon.py").is_file()
    )


def _profile_files(gate_dir: Path, name: str) -> tuple[Path, Path]:
    pdir = _safe(gate_dir / "profiles", _name(name, "profile"))
    sim = _safe(pdir, "steer_sim.py")
    rec = _safe(pdir, "steer_recon.py")
    if not (sim.is_file() and rec.is_file()):
        raise FileNotFoundError(f"Profile {name!r} missing steer_sim/recon.py")
    return sim, rec


def _profile_description(pdir: Path) -> str:
    desc_p = pdir / "description.txt"
    if not desc_p.is_file() or desc_p.is_symlink():
        return ""
    return desc_p.read_text("utf-8").strip()


def _profile_schema(
    pdir: Path,
) -> tuple[Path | None, ProfileParamsSchema | None]:
    schema_p = pdir / "params_schema.yaml"
    if schema_p.is_symlink():
        raise ValueError(f"Symlink forbidden: {schema_p}")
    if not schema_p.is_file():
        return None, None
    checked = _safe(pdir, "params_schema.yaml")
    return checked, ProfileParamsSchema.load(checked)


def _profile_summary(gate_dir: Path, name: str) -> dict[str, Any]:
    sim, rec = _profile_files(gate_dir, name)
    schema_p, schema = _profile_schema(sim.parent)
    out: dict[str, Any] = {
        "description": _profile_description(sim.parent),
        "sim_sha256": file_sha256(sim),
        "recon_sha256": file_sha256(rec),
        "params_schema": None if schema is None else schema.to_public_dict(),
    }
    if schema_p is not None:
        out["params_schema_sha256"] = file_sha256(schema_p)
    return out


def _verify_campaign(
    cfg: GateConfig, yaml_path: Path, camp_name: str, split: str
) -> Campaign:
    gd = Path(cfg.gate_dir).expanduser().resolve()
    wd = Path(cfg.work_dir).expanduser().resolve()
    camp = Campaign.load(yaml_path)
    root = _safe(wd, camp_name)
    if camp.split != split or camp.run_dir != (root / "data" / split):
        raise ValueError("Campaign split or run_dir mismatch")
    if camp.template_dec_path != (root / "dec.dec") or camp.keep_sim:
        raise ValueError("Invalid template_dec or keep_sim=True")
    if camp.queue not in cfg.allowed_queues:
        raise ValueError(f"Queue {camp.queue!r} not in {cfg.allowed_queues}")
    if camp.total_num_events > cfg.max_events_per_split:
        raise ValueError(f"Events exceed limit ({cfg.max_events_per_split})")
    if camp.jobs_total > cfg.max_jobs_per_split:
        raise ValueError(f"Jobs exceed limit ({cfg.max_jobs_per_split})")
    if camp.max_retries is None or camp.max_retries > cfg.max_retries:
        raise ValueError(f"max_retries exceeds limit ({cfg.max_retries})")
    prof_root = (gd / "profiles").resolve()
    for p, expected_hash in (
        (camp.sim_steer_path, camp.sim_steer_hash),
        (camp.recon_steer_path, camp.recon_steer_hash),
    ):
        if not p.is_relative_to(prof_root):
            raise RuntimeError(f"Steering file outside approved profiles: {p}")
        rel = p.relative_to(prof_root)
        checked = _safe(prof_root, *rel.parts)
        if not checked.is_file():
            raise RuntimeError(f"Approved steering file missing: {p}")
        if expected_hash is not None and file_sha256(checked) != expected_hash:
            raise RuntimeError(f"Steering file hash changed since setup: {p}")
    if camp.sim_steer_path.parent != camp.recon_steer_path.parent:
        raise RuntimeError(
            "sim_steer and recon_steer must belong to the same profile"
        )
    schema_p, schema = _profile_schema(camp.sim_steer_path.parent)
    if schema is None:
        if (
            camp.sim_params
            or camp.recon_params
            or camp.params_schema_hash is not None
        ):
            raise ValueError(
                f"Profile {camp.sim_steer_path.parent.name!r} does not"
                " declare params_schema.yaml"
            )
    else:
        assert schema_p is not None
        if (
            camp.params_schema_hash is not None
            and file_sha256(schema_p) != camp.params_schema_hash
        ):
            raise RuntimeError(
                f"params_schema.yaml hash changed since setup: {schema_p}"
            )
        val_sim, val_rec = schema.validate_params(
            camp.sim_params, camp.recon_params
        )
        if val_sim != camp.sim_params or val_rec != camp.recon_params:
            raise ValueError(
                "Campaign sim_params/recon_params do not match canonical"
                " schema validation"
            )
    return camp


def _disk_pct(path: Path) -> float:
    du = shutil.disk_usage(path)
    return round(100.0 * du.used / max(du.total, 1), 2)


def _active_jids(run_dir: Path) -> list[str]:
    if not run_dir.is_dir():
        return []
    jids: set[str] = set()
    for tdir in RunPaths(run_dir).trial_dirs():
        if (tdir / "metadata.json").is_file():
            for job in Trial.load(tdir).jobs:
                jid = job.job_id or ""
                if job.state in ("submitted", "running") and jid.isdigit():
                    jids.add(jid)
    return sorted(jids)


def _has_live_jobs(run_dir: Path) -> bool:
    jids = _active_jids(run_dir)
    if not jids:
        return False
    live = query_lsf(jids)
    return live is None or any(
        s in ("PEND", "RUN", "PSUSP", "USUSP", "SSUSP", "WAIT")
        for s in live.values()
    )


def _live_active_job_count(work_dir: Path) -> int:
    if not work_dir.is_dir():
        return 0
    jids: set[str] = set()
    for cdir in work_dir.iterdir():
        if not cdir.is_dir() or cdir.is_symlink() or not NAME_RE.match(cdir.name):
            continue
        ddir = cdir / "data"
        if not ddir.is_dir() or ddir.is_symlink():
            continue
        for sdir in ddir.iterdir():
            if sdir.is_dir() and not sdir.is_symlink():
                jids.update(_active_jids(sdir))
    if not jids:
        return 0
    live = query_lsf(sorted(jids))
    if live is None:
        return len(jids)
    return sum(
        1
        for s in live.values()
        if s in ("PEND", "RUN", "PSUSP", "USUSP", "SSUSP", "WAIT")
    )


# --- Human setup (never reachable over the restricted SSH key) --------------

def _detect_lsf_profile() -> str | None:
    for candidate in DEFAULT_LSF_PROFILES:
        if candidate.is_file():
            return str(candidate)
    return None


def _render_dispatch(
    *,
    python_exe: str,
    gate_dir: Path,
    lsf_profile: str | None,
    setup_script: str | None,
    b2_release: str | None,
    b2_tools: str | None,
) -> str:
    q = shlex.quote
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"LSF_PROFILE={q(lsf_profile) if lsf_profile else ''}",
            f"B2_SETUP={q(setup_script) if setup_script else ''}",
            f"B2_RELEASE={q(b2_release) if b2_release else ''}",
            f"B2_TOOLS={q(b2_tools) if b2_tools else ''}",
            'CMD="${SSH_ORIGINAL_COMMAND:-}"',
            'CMD="${CMD#"${CMD%%[![:space:]]*}"}"',
            "",
            "load_lsf() {",
            '  [ -n "$LSF_PROFILE" ] && [ -f "$LSF_PROFILE" ]'
            ' && source "$LSF_PROFILE" </dev/null >/dev/null 2>&1',
            "}",
            "",
            "load_b2() {",
            '  if [ -n "$B2_SETUP" ] && [ -f "$B2_SETUP" ]; then',
            '    source "$B2_SETUP" </dev/null >/dev/null 2>&1',
            '  elif [ -n "$B2_RELEASE" ] && [ -f "$B2_TOOLS" ]; then',
            '    source "$B2_TOOLS" "$B2_RELEASE" </dev/null >/dev/null 2>&1',
            "  fi",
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
            f"exec {q(python_exe)} -m b2_run_sim.cli gate dispatch"
            f" --gate-dir {q(str(gate_dir))}",
            "",
        ]
    )


def gate_init(
    *,
    gate_dir: Path | str = DEFAULT_GATE_DIR,
    work_dir: Path | str = DEFAULT_WORK_DIR,
    setup_script: Path | str | None = None,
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
    gd = Path(gate_dir).expanduser().resolve()
    wd = Path(work_dir).expanduser().resolve()
    if (gd / "gate.yaml").exists() and not overwrite:
        raise FileExistsError(f"Gate already exists: {gd / 'gate.yaml'}")
    if setup_script and b2_release:
        raise ValueError("Specify at most one of setup_script or b2_release")
    if b2_tools and not b2_release:
        raise ValueError("b2_tools requires b2_release")

    setup_s = str(Path(setup_script).expanduser().resolve()) if setup_script else None
    if setup_s and not Path(setup_s).is_file():
        raise FileNotFoundError(f"setup_script not found: {setup_s}")

    b2_tools_s: str | None = None
    if b2_release is not None:
        if not RELEASE_RE.match(b2_release):
            raise ValueError(f"Invalid b2_release: {b2_release!r}")
        tools_p = Path(
            b2_tools if b2_tools is not None else DEFAULT_B2_TOOLS
        ).expanduser().resolve()
        if not tools_p.is_file():
            raise FileNotFoundError(f"b2setup not found: {tools_p}")
        b2_tools_s = str(tools_p)

    lsf_s: str | None
    if lsf_profile is not None and str(lsf_profile) != "":
        lsf_p = Path(lsf_profile).expanduser().resolve()
        if not lsf_p.is_file():
            raise FileNotFoundError(f"lsf_profile not found: {lsf_p}")
        lsf_s = str(lsf_p)
    elif lsf_profile is None and auto_lsf_profile:
        lsf_s = _detect_lsf_profile()
    else:
        lsf_s = None

    cfg = GateConfig(
        gate_dir=str(gd),
        work_dir=str(wd),
        setup_script=setup_s,
        b2_release=b2_release,
        b2_tools=b2_tools_s,
        lsf_profile=lsf_s,
        max_jobs_per_split=max_jobs_per_split,
        max_active_jobs_total=max_active_jobs_total,
        max_events_per_split=max_events_per_split,
        max_campaigns=max_campaigns,
        max_splits_per_campaign=max_splits_per_campaign,
        max_disk_pct=max_disk_pct,
        max_retries=max_retries,
        allowed_queues=allowed_queues or ["s", "l"],
    )
    (gd / "profiles").mkdir(parents=True, exist_ok=True)
    wd.mkdir(parents=True, exist_ok=True)
    atomic_write(gd / "gate.yaml", yaml.safe_dump(cfg.model_dump(), sort_keys=False))

    # Preserve the venv symlink basename so Python still discovers pyvenv.cfg!
    py_path = Path(sys.executable)
    py = str(py_path.parent.resolve() / py_path.name)
    dispatch = gd / "dispatch.sh"
    atomic_write(
        dispatch,
        _render_dispatch(
            python_exe=py,
            gate_dir=gd,
            lsf_profile=lsf_s,
            setup_script=setup_s,
            b2_release=b2_release,
            b2_tools=b2_tools_s,
        ),
    )
    for p, mode in ((gd, 0o700), (gd / "gate.yaml", 0o600), (dispatch, 0o700)):
        try:
            os.chmod(p, mode)
        except OSError:
            pass
    verification: list[dict[str, str]] = []
    if verify:
        from .gate_admin import verify_gate_core

        verification = verify_gate_core(gd)
    return {
        "ok": True,
        "gate_dir": str(gd),
        "work_dir": str(wd),
        "dispatch_script": str(dispatch),
        "lsf_profile": lsf_s,
        "b2_release": b2_release,
        "setup_script": setup_s,
        "verification": verification,
        "authorized_keys_prefix": (
            f'command="{dispatch}",no-port-forwarding,'
            "no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc"
        ),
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
    gd = Path(GateConfig.load(gate_dir).gate_dir).expanduser().resolve()
    pdir = _safe(gd / "profiles", _name(name, "profile"))
    if pdir.exists() and not overwrite:
        raise FileExistsError(f"Profile {name!r} already exists")
    schema_src: Path | None = None
    if params_schema is not None:
        schema_src = Path(params_schema).expanduser().resolve()
        if not schema_src.is_file():
            raise FileNotFoundError(f"params_schema not found: {schema_src}")
        ProfileParamsSchema.load(schema_src)
    pdir.mkdir(parents=True, exist_ok=True)
    sim_dst, rec_dst = pdir / "steer_sim.py", pdir / "steer_recon.py"
    copies: list[tuple[Path | str, Path]] = [
        (sim_steer, sim_dst),
        (recon_steer, rec_dst),
    ]
    schema_dst = pdir / "params_schema.yaml"
    if schema_src is not None:
        copies.append((schema_src, schema_dst))
    elif overwrite and schema_dst.exists():
        try:
            os.chmod(schema_dst, 0o600)
        except OSError:
            pass
        schema_dst.unlink()
    for src, dst in copies:
        sp = Path(src).expanduser().resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"Steering file not found: {sp}")
        try:
            if dst.exists():
                os.chmod(dst, 0o600)
            shutil.copy2(sp, dst)
            os.chmod(dst, 0o444)
        except OSError:
            shutil.copy2(sp, dst)
    if description:
        atomic_write(pdir / "description.txt", description.strip() + "\n")
    res: dict[str, Any] = {
        "ok": True,
        "profile": name,
        "sim_sha256": file_sha256(sim_dst),
        "recon_sha256": file_sha256(rec_dst),
    }
    if schema_src is not None:
        res["params_schema_sha256"] = file_sha256(schema_dst)
    return res


# --- Restricted SSH command dispatcher --------------------------------------

@dataclass(frozen=True)
class _VerbCtx:
    cfg: GateConfig
    gd: Path
    wd: Path
    in_s: BinaryIO
    out_s: BinaryIO
    backend: Literal["lsf", "local"]


def _require_args(verb: str, args: list[str], lo: int, hi: int | None = None) -> None:
    upper = lo if hi is None else hi
    if not (lo <= len(args) <= upper):
        raise ValueError(f"Unknown verb or arguments: {verb!r}")


def _verb_info(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("info", args, 0)
    profs = _iter_profile_names(ctx.gd)
    prof_details = {name: _profile_summary(ctx.gd, name) for name in profs}
    camps: dict[str, Any] = {}
    for cdir in sorted(ctx.wd.iterdir()) if ctx.wd.is_dir() else []:
        if not cdir.is_dir() or cdir.is_symlink() or not NAME_RE.match(cdir.name):
            continue
        ddir, edir = cdir / "data", cdir / "exports"
        camps[cdir.name] = {
            "splits": sorted(p.name for p in ddir.iterdir() if p.is_dir())
            if ddir.is_dir()
            else [],
            "exports": [
                {
                    "path": p.relative_to(edir).as_posix(),
                    "bytes": p.stat().st_size,
                }
                for p in sorted(edir.rglob("*"))
                if p.is_file()
                and not p.is_symlink()
                and p.suffix.lower() in FETCH_EXTS
            ]
            if edir.is_dir()
            else [],
        }
    return {
        "ok": True,
        "b2_release": ctx.cfg.b2_release,
        "profiles": profs,
        "profile_details": prof_details,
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
        "disk_used_pct": _disk_pct(ctx.wd),
        "campaigns": camps,
    }


def _verb_show_profile(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("show-profile", args, 1)
    pname = _name(args[0], "profile")
    sim_p, rec_p = _profile_files(ctx.gd, pname)
    schema_p, schema = _profile_schema(sim_p.parent)
    out: dict[str, Any] = {
        "ok": True,
        "profile": pname,
        "description": _profile_description(sim_p.parent),
        "sim_sha256": file_sha256(sim_p),
        "recon_sha256": file_sha256(rec_p),
        "params_schema": None if schema is None else schema.to_public_dict(),
        "steer_sim": sim_p.read_text("utf-8"),
        "steer_recon": rec_p.read_text("utf-8"),
    }
    if schema_p is not None:
        out["params_schema_sha256"] = file_sha256(schema_p)
    return out


def _verb_put_dec(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("put-dec", args, 1)
    camp = _name(args[0], "campaign")
    raw = ctx.in_s.read(16_385)
    if not raw or len(raw) > 16_384 or b"\x00" in raw:
        raise ValueError("dec.dec must be 1..16384 bytes without NULs")
    text = raw.decode("utf-8")
    _validate_dec_text(text)
    cdir = _safe(ctx.wd, camp)
    if not cdir.exists() and ctx.wd.is_dir():
        existing_camps = sum(
            1
            for p in ctx.wd.iterdir()
            if p.is_dir() and not p.is_symlink() and NAME_RE.match(p.name)
        )
        if existing_camps >= ctx.cfg.max_campaigns:
            raise RuntimeError(
                f"Campaign limit reached ({ctx.cfg.max_campaigns})"
            )
    ddir = cdir / "data"
    if ddir.is_dir() and not ddir.is_symlink():
        for sdir in ddir.iterdir():
            if sdir.is_dir() and _has_live_jobs(sdir):
                raise RuntimeError(
                    "Active jobs remain in campaign; "
                    "cancel before replacing dec.dec"
                )
    cdir.mkdir(parents=True, exist_ok=True)
    dec = _safe(cdir, "dec.dec")
    atomic_write(dec, text)
    return {"ok": True, "campaign": camp, "sha256": file_sha256(dec)}


def _verb_put_campaign(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("put-campaign", args, 3)
    camp, split, pname = _name(args[0]), _name(args[1]), _name(args[2])
    sim_p, rec_p = _profile_files(ctx.gd, pname)
    raw = ctx.in_s.read(16_385)
    if not raw or len(raw) > 16_384:
        raise ValueError("campaign YAML must be 1..16384 bytes")
    parsed = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("campaign YAML must be a mapping")
    extra = sorted(set(parsed) - ALLOWED_YAML_KEYS)
    if extra:
        raise ValueError(f"Disallowed YAML keys: {extra}")
    cdir = _safe(ctx.wd, camp)
    if not _safe(cdir, "dec.dec").is_file():
        raise FileNotFoundError(f"Upload dec.dec first: put-dec {camp}")
    cyaml = _safe(cdir, f"campaign_{split}.yaml")
    if not cyaml.exists():
        existing_splits = sum(
            1 for p in cdir.glob("campaign_*.yaml") if p.is_file()
        )
        if existing_splits >= ctx.cfg.max_splits_per_campaign:
            raise RuntimeError(
                f"Split limit reached ({ctx.cfg.max_splits_per_campaign})"
            )
    sdir = _safe(cdir, "data", split)
    if sdir.is_dir() and _has_live_jobs(sdir):
        raise RuntimeError(
            "Active jobs remain in split; cancel before replacing campaign"
        )
    schema_p, schema = _profile_schema(sim_p.parent)
    raw_sim_params = parsed.get("sim_params")
    raw_recon_params = parsed.get("recon_params")
    if schema is None:
        if raw_sim_params or raw_recon_params:
            raise ValueError(
                f"Profile {pname!r} does not accept sim_params/recon_params"
            )
        val_sim_params: dict[str, Any] = {}
        val_recon_params: dict[str, Any] = {}
        schema_hash: str | None = None
    else:
        assert schema_p is not None
        val_sim_params, val_recon_params = schema.validate_params(
            raw_sim_params, raw_recon_params
        )
        schema_hash = file_sha256(schema_p)

    req_jobs = parsed.get("max_jobs")
    req_retries = parsed.get("max_retries")
    pinned = {
        **parsed,
        "split": split,
        "parent_dir": "data",
        "sim_steer": str(sim_p),
        "recon_steer": str(rec_p),
        "template_dec": "dec.dec",
        "keep_sim": False,
        "sim_params": val_sim_params,
        "recon_params": val_recon_params,
        "params_schema_hash": schema_hash,
        "queue": str(parsed.get("queue", ctx.cfg.allowed_queues[0])),
        "max_jobs": (
            ctx.cfg.max_jobs_per_split
            if req_jobs is None
            else min(int(req_jobs), ctx.cfg.max_jobs_per_split)
        ),
        "max_retries": (
            ctx.cfg.max_retries
            if req_retries is None
            else min(int(req_retries), ctx.cfg.max_retries)
        ),
    }
    tmp = _safe(cdir, f".campaign_{split}.tmp.yaml")
    try:
        atomic_write(tmp, yaml.safe_dump(pinned, sort_keys=False))
        _verify_campaign(ctx.cfg, tmp, camp, split)
        plan_res = api.plan(tmp)
        if not plan_res.get("ok"):
            raise ValueError("; ".join(plan_res.get("issues", ["invalid"])))
        os.replace(tmp, cyaml)
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": True, "campaign": camp, "split": split, "plan": plan_res}


def _verb_setup(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("setup", args, 2, 3)
    if len(args) == 3 and args[2] != "--exist-ok":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    camp, split = _name(args[0]), _name(args[1])
    cyaml = _safe(ctx.wd, camp, f"campaign_{split}.yaml")
    _verify_campaign(ctx.cfg, cyaml, camp, split)
    return api.setup(cyaml, exist_ok=(len(args) == 3))


def _verb_submit(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    if len(args) < 2:
        raise ValueError("Unknown verb or arguments: 'submit'")
    camp, split, flags = _name(args[0]), _name(args[1]), set(args[2:])
    if not flags <= {"--dry-run", "--failed", "--verbose"}:
        raise ValueError(f"Unknown flags: {sorted(flags)}")
    dry_run = "--dry-run" in flags
    verbose_out = "--verbose" in flags
    cyaml = _safe(ctx.wd, camp, f"campaign_{split}.yaml")
    _verify_campaign(ctx.cfg, cyaml, camp, split)
    frozen = _safe(ctx.wd, camp, "data", split, "campaign.yaml")
    if frozen.is_file():
        _verify_campaign(ctx.cfg, frozen, camp, split)
    if not dry_run:
        if _disk_pct(ctx.wd) > ctx.cfg.max_disk_pct:
            raise RuntimeError(
                f"Disk exceeds limit ({ctx.cfg.max_disk_pct}%)"
            )
        plan_dry = api.submit(
            cyaml,
            dry_run=True,
            yes=False,
            only_failed="--failed" in flags,
            backend=ctx.backend,
            verbose=False,
        )
        planned_n = int(plan_dry.get("planned_jobs", 0))
        active_n = _live_active_job_count(ctx.wd)
        if active_n + planned_n > ctx.cfg.max_active_jobs_total:
            raise RuntimeError(
                f"Active jobs ({active_n}) + planned ({planned_n}) "
                f"exceeds max_active_jobs_total "
                f"({ctx.cfg.max_active_jobs_total})"
            )
    res = api.submit(
        cyaml,
        dry_run=dry_run,
        yes=not dry_run,
        only_failed="--failed" in flags,
        backend=ctx.backend,
        verbose=False,
    )
    if not verbose_out:
        res = {k: v for k, v in res.items() if k != "jobs"}
    return res


def _verb_status(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("status", args, 2, 3)
    if len(args) == 3 and args[2] != "--no-bjobs":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    rdir = _safe(ctx.wd, _name(args[0]), "data", _name(args[1]))
    res = api.report(rdir, log_tail_lines=20, query_lsf=(len(args) == 2))
    res["disk_used_pct"] = _disk_pct(ctx.wd)
    return res


def _verb_cancel(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("cancel", args, 2)
    rdir = _safe(ctx.wd, _name(args[0]), "data", _name(args[1]))
    refresh_run(rdir, query_lsf_queue=True)
    jids = _active_jids(rdir)
    if not jids:
        return {"ok": True, "killed_job_ids": []}
    proc = run(
        ["bkill", *jids],
        capture_output=True,
        text=True,
        timeout=LSF_TIMEOUT_SEC,
        check=False,
    )
    return {"ok": proc.returncode == 0, "killed_job_ids": jids}


def _verb_export(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    if len(args) < 2:
        raise ValueError("Unknown verb or arguments: 'export'")
    camp, split, flags = _name(args[0]), _name(args[1]), set(args[2:])
    if not flags <= {"--float32", "--merge", "--allow-incomplete", "--no-bjobs"}:
        raise ValueError(f"Unknown flags: {sorted(flags)}")
    if _disk_pct(ctx.wd) > ctx.cfg.max_disk_pct:
        raise RuntimeError(f"Disk exceeds limit ({ctx.cfg.max_disk_pct}%)")
    return api.export(
        _safe(ctx.wd, camp, "data", split),
        out_dir=_safe(ctx.wd, camp, "exports", split),
        float32=("--float32" in flags),
        compression="zstd",
        merge=("--merge" in flags),
        allow_incomplete=("--allow-incomplete" in flags),
        overwrite=True,
        query_lsf=("--no-bjobs" not in flags),
    )


def _verb_fetch(ctx: _VerbCtx, args: list[str]) -> None:
    _require_args("fetch", args, 2)
    camp, rel = _name(args[0]), args[1]
    if rel.startswith(("/", "\\")) or ".." in Path(rel).parts:
        raise ValueError(f"Invalid path: {rel!r}")
    target = _safe(ctx.wd, camp, "exports", rel)
    if not target.is_file() or target.suffix.lower() not in FETCH_EXTS:
        raise ValueError(f"Fetch allowed only for {sorted(FETCH_EXTS)}")
    with open(target, "rb") as f:
        shutil.copyfileobj(f, ctx.out_s, length=1024 * 1024)
    ctx.out_s.flush()
    return None


def _verb_clean(ctx: _VerbCtx, args: list[str]) -> dict[str, Any]:
    _require_args("clean", args, 2, 3)
    if len(args) == 3 and args[2] != "--exports":
        raise ValueError(f"Unknown flag: {args[2]!r}")
    camp, split = _name(args[0]), _name(args[1])
    kind = "exports" if len(args) == 3 else "data"
    target = _safe(ctx.wd, camp, kind, split)
    if kind == "data" and _has_live_jobs(target):
        raise RuntimeError("Active jobs remain; cancel before clean")
    if target.exists():
        shutil.rmtree(target)
    return {"ok": True, "removed": f"{camp}/{kind}/{split}"}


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
    in_s: BinaryIO,
    out_s: BinaryIO,
    backend: Literal["lsf", "local"],
) -> dict[str, Any] | None:
    handler = _VERB_HANDLERS.get(verb)
    if handler is None:
        raise ValueError(f"Unknown verb or arguments: {verb!r}")
    ctx = _VerbCtx(
        cfg=cfg,
        gd=Path(cfg.gate_dir).expanduser().resolve(),
        wd=Path(cfg.work_dir).expanduser().resolve(),
        in_s=in_s,
        out_s=out_s,
        backend=backend,
    )
    return handler(ctx, args)


def _append_audit(log: Path, entry: dict[str, Any]) -> None:
    with open(log, "a", encoding="utf-8") as f:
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
    log = Path(cfg.gate_dir).expanduser().resolve() / "audit.log"
    raw = (
        os.environ.get("SSH_ORIGINAL_COMMAND", "")
        if raw_command is None
        else raw_command
    ).strip()
    in_s = stdin_stream if stdin_stream is not None else sys.stdin.buffer
    out_s = stdout_stream if stdout_stream is not None else sys.stdout.buffer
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
            with open(log, "a", encoding="utf-8"):
                pass
        res = _run_verb(cfg, verb, tokens[1:], in_s, out_s, backend)
        ok = True if res is None else bool(res.get("ok", True))
        err = ""
    except Exception as exc:
        issues = format_error(exc)
        res, ok, err = {"ok": False, "issues": issues}, False, "; ".join(issues)

    entry = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verb": verb or "<invalid>",
        "raw": raw[:300],
        "ok": ok,
        "error": err or None,
    }
    try:
        _append_audit(log, entry)
    except OSError as exc:
        if ok:
            return 1, {
                "ok": False,
                "issues": [f"Failed to write audit log: {exc}"],
            }
    return (0 if ok else 1), res
