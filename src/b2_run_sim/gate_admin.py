"""Human-only admin tools, diagnostics, and diff-review helpers for the gate.

Never imported by the SSH verb dispatcher so ``gate.py`` stays minimal and
auditable. Diagnostic helpers (``gate_doctor``, ``gate_ssh_config``,
``gate_diff_profile``) are read-only; ``gate_update_profile`` mutates only
when ``apply=True`` is explicitly passed.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from .gate import (
    DEFAULT_GATE_DIR,
    NAME_RE,
    GateConfig,
    _disk_pct,
    _name,
    _profile_description,
    _profile_files,
    _profile_schema,
    _safe,
)
from .model import atomic_write, file_sha256
from .params import ProfileParamsSchema

CheckStatus = Literal["pass", "warn", "fail", "skip"]

REQUIRED_AUTH_OPTS = (
    "no-port-forwarding",
    "no-X11-forwarding",
    "no-agent-forwarding",
    "no-pty",
    "no-user-rc",
)
UNSAFE_RESTRICT_OVERRIDES = frozenset(
    {"port-forwarding", "X11-forwarding", "agent-forwarding", "pty", "user-rc"}
)
KEY_TYPE_RE = re.compile(
    r"\s+(ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-\S+|sk-\S+)\s+"
)
SSH_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:@/-]+$")


def _check(name: str, status: CheckStatus, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _extract_dispatch_python(dispatch_sh: Path) -> str:
    if dispatch_sh.is_file():
        for line in dispatch_sh.read_text("utf-8").splitlines():
            if line.startswith("exec "):
                parts = shlex.split(line)
                if len(parts) >= 2:
                    return parts[1]
    return sys.executable


def _check_permissions(gd: Path) -> dict[str, str]:
    if os.name == "nt":
        return _check(
            "permissions", "skip", "POSIX permission checks skipped on Windows"
        )
    gate_yaml = gd / "gate.yaml"
    dispatch = gd / "dispatch.sh"
    missing = [p.name for p in (gd, gate_yaml, dispatch) if not p.exists()]
    if missing:
        return _check(
            "permissions", "fail", f"Missing required files: {missing}"
        )

    modes = {
        "gate_dir": stat.S_IMODE(gd.stat().st_mode),
        "gate.yaml": stat.S_IMODE(gate_yaml.stat().st_mode),
        "dispatch.sh": stat.S_IMODE(dispatch.stat().st_mode),
    }
    if not (modes["dispatch.sh"] & 0o100):
        return _check(
            "permissions", "fail", "dispatch.sh is not executable (chmod 700)"
        )
    writable = [k for k, m in modes.items() if m & 0o022]
    if writable:
        return _check(
            "permissions",
            "fail",
            f"Group/world writable (security risk): {', '.join(writable)}",
        )
    broad = [k for k, m in modes.items() if m & 0o077]
    summary = " ".join(f"{k}=0{m:03o}" for k, m in modes.items())
    if broad:
        return _check(
            "permissions",
            "warn",
            f"Overly broad permissions ({summary}); recommend 0700/0600/0700",
        )
    return _check("permissions", "pass", summary)


def _check_disk(cfg: GateConfig) -> dict[str, str]:
    wd = Path(cfg.work_dir).expanduser().resolve()
    if not wd.is_dir():
        return _check("disk", "fail", f"work_dir does not exist: {wd}")
    pct = _disk_pct(wd)
    if pct >= cfg.max_disk_pct:
        return _check(
            "disk",
            "fail",
            f"{pct}% used >= max_disk_pct ({cfg.max_disk_pct}%)",
        )
    if pct >= cfg.max_disk_pct - 5.0:
        return _check(
            "disk",
            "warn",
            f"{pct}% used (within 5% of max_disk_pct {cfg.max_disk_pct}%)",
        )
    return _check(
        "disk", "pass", f"{pct}% used (limit {cfg.max_disk_pct}%)"
    )


def _check_profiles(gd: Path) -> dict[str, str]:
    prof_root = gd / "profiles"
    if not prof_root.is_dir():
        return _check("profiles", "fail", f"profiles dir missing: {prof_root}")
    entries = sorted(prof_root.iterdir())
    if not entries:
        return _check(
            "profiles",
            "warn",
            "No profiles registered yet; run `b2-run-sim gate add-profile`",
        )

    names: list[str] = []
    writable: list[str] = []
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir() or not NAME_RE.match(entry.name):
            return _check(
                "profiles", "fail", f"Invalid profile entry: {entry.name!r}"
            )
        try:
            sim, rec = _profile_files(gd, entry.name)
            schema_p, _ = _profile_schema(sim.parent)
        except Exception as exc:
            return _check("profiles", "fail", f"{entry.name}: {exc}")
        names.append(entry.name)
        if os.name != "nt":
            check_files = [sim, rec]
            if schema_p is not None:
                check_files.append(schema_p)
            for p in check_files:
                if stat.S_IMODE(p.stat().st_mode) & 0o222:
                    writable.append(f"{entry.name}/{p.name}")

    if writable:
        return _check(
            "profiles",
            "warn",
            f"Steering scripts writable (recommend chmod 444): {writable}",
        )
    return _check(
        "profiles",
        "pass",
        f"{len(names)} profile(s) ({', '.join(names)}), all read-only",
    )


def _check_parquet_deps(dispatch_sh: Path) -> dict[str, str]:
    py = _extract_dispatch_python(dispatch_sh)
    try:
        proc = subprocess.run(
            [py, "-c", "import uproot, pyarrow"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return _check("parquet_deps", "warn", f"Could not run {py}: {exc}")
    if proc.returncode == 0:
        return _check(
            "parquet_deps", "pass", "uproot and pyarrow importable"
        )
    return _check(
        "parquet_deps",
        "warn",
        "uproot/pyarrow not installed (needed for export; "
        "install with `pip install -e '.[parquet]'`)",
    )


def _posix_bash_available() -> bool:
    return os.name != "nt" and shutil.which("bash") is not None


def _run_bash(
    args: list[str],
    *,
    timeout: int,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ if extra_env is None else {**os.environ, **extra_env}
    return subprocess.run(
        ["bash", *args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _check_dispatch_cmd(
    dispatch_sh: Path,
    *,
    name: str,
    command: str,
    expect_ok: bool,
) -> dict[str, str]:
    if not _posix_bash_available():
        return _check(name, "skip", "POSIX bash check skipped on Windows")
    if not dispatch_sh.is_file():
        return _check(name, "fail", f"Missing {dispatch_sh}")
    try:
        proc = _run_bash(
            [str(dispatch_sh)],
            timeout=30,
            extra_env={"SSH_ORIGINAL_COMMAND": command},
        )
    except subprocess.TimeoutExpired:
        return _check(name, "fail", f"dispatch.sh `{command}` timed out (30s)")

    if expect_ok and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()[:200]
        return _check(
            name, "fail", f"dispatch.sh `{command}` exited {proc.returncode}: {msg}"
        )
    if not expect_ok and proc.returncode == 0:
        return _check(
            name, "fail", f"SECURITY ERROR: dispatch.sh allowed `{command}`!"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        msg = (proc.stderr or proc.stdout).strip()[:160]
        return _check(name, "fail", f"Invalid JSON ({exc}): {msg}")

    if bool(data.get("ok")) is expect_ok:
        detail = (
            f"{command} returned ok=true ({len(data.get('profiles', []))} profiles)"
            if expect_ok
            else f"{command} rejected cleanly"
        )
        return _check(name, "pass", detail)
    return _check(name, "fail", f"Unexpected response: {data}")


def _check_dispatch_allow(dispatch_sh: Path) -> dict[str, str]:
    return _check_dispatch_cmd(
        dispatch_sh, name="dispatch_allow", command="info", expect_ok=True
    )


def _check_dispatch_deny(dispatch_sh: Path) -> dict[str, str]:
    return _check_dispatch_cmd(
        dispatch_sh, name="dispatch_deny", command="bash -c id", expect_ok=False
    )


def _check_lsf_env(cfg: GateConfig) -> dict[str, str]:
    if not _posix_bash_available():
        return _check("lsf_env", "skip", "POSIX LSF check skipped on Windows")
    if not cfg.lsf_profile:
        found = [c for c in ("bsub", "bjobs", "bkill") if shutil.which(c)]
        if len(found) == 3:
            return _check(
                "lsf_env",
                "pass",
                "no lsf_profile configured; bsub/bjobs/bkill already on PATH",
            )
        return _check("lsf_env", "skip", "no lsf_profile configured")
    if not Path(cfg.lsf_profile).is_file():
        return _check(
            "lsf_env", "fail", f"lsf_profile not found: {cfg.lsf_profile}"
        )
    probe = (
        'source "$1" </dev/null >/dev/null 2>&1; '
        'printf "%s|%s|%s|%s\\n" '
        '"${LSF_ENVDIR:-}" "$(command -v bsub || true)" '
        '"$(command -v bjobs || true)" "$(command -v bkill || true)"'
    )
    try:
        proc = _run_bash(["-c", probe, "_", cfg.lsf_profile], timeout=15)
    except subprocess.TimeoutExpired:
        return _check("lsf_env", "fail", "Sourcing lsf_profile timed out (15s)")
    parts = (proc.stdout.strip().splitlines() or [""])[-1].split("|")
    if len(parts) != 4:
        return _check("lsf_env", "fail", f"Unexpected LSF probe output: {parts}")
    envdir, bsub, bjobs, bkill = parts
    missing = [
        k
        for k, v in (
            ("LSF_ENVDIR", envdir),
            ("bsub", bsub),
            ("bjobs", bjobs),
            ("bkill", bkill),
        )
        if not v
    ]
    if missing:
        return _check(
            "lsf_env",
            "fail",
            f"Missing after sourcing {cfg.lsf_profile}: {', '.join(missing)}",
        )
    return _check(
        "lsf_env", "pass", f"LSF_ENVDIR={envdir}; bsub/bjobs/bkill found"
    )


def _check_basf2_env(cfg: GateConfig, *, check_b2: bool = True) -> dict[str, str]:
    if not _posix_bash_available():
        return _check(
            "basf2_env", "skip", "POSIX basf2 check skipped on Windows"
        )
    if not check_b2:
        return _check("basf2_env", "skip", "skipped (--no-check-b2)")
    if cfg.setup_script:
        if not Path(cfg.setup_script).is_file():
            return _check(
                "basf2_env", "fail", f"setup_script not found: {cfg.setup_script}"
            )
        bash_args = [
            "-c",
            'source "$1" </dev/null >/dev/null 2>&1; command -v basf2 || true',
            "_",
            cfg.setup_script,
        ]
        label = cfg.setup_script
    elif cfg.b2_release:
        if not cfg.b2_tools or not Path(cfg.b2_tools).is_file():
            return _check(
                "basf2_env", "fail", f"b2setup not found: {cfg.b2_tools}"
            )
        bash_args = [
            "-c",
            'source "$1" "$2" </dev/null >/dev/null 2>&1; '
            "command -v basf2 || true",
            "_",
            cfg.b2_tools,
            cfg.b2_release,
        ]
        label = cfg.b2_release
    else:
        return _check(
            "basf2_env", "skip", "no b2_release or setup_script configured"
        )

    try:
        proc = _run_bash(bash_args, timeout=90)
    except subprocess.TimeoutExpired:
        return _check(
            "basf2_env",
            "fail",
            f"Sourcing {label} timed out after 90s "
            "(check for interactive prompts or CVMFS stall)",
        )
    basf2_path = (proc.stdout.strip().splitlines() or [""])[-1]
    if not basf2_path:
        return _check(
            "basf2_env", "fail", f"basf2 not found after sourcing {label}"
        )
    return _check("basf2_env", "pass", f"{label} -> {basf2_path}")


def _check_authorized_keys(
    dispatch_sh: Path, auth_keys_path: Path | None = None
) -> dict[str, str]:
    ak = (
        Path(auth_keys_path).expanduser()
        if auth_keys_path is not None
        else Path.home() / ".ssh" / "authorized_keys"
    )
    if not ak.is_file():
        return _check(
            "authorized_keys",
            "warn",
            f"{ak} not found; add the authorized_keys_prefix from gate init",
        )
    needle = f'command="{dispatch_sh}"'
    matched_opts: str | None = None
    for raw in ak.read_text("utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = KEY_TYPE_RE.search(line)
        if not m:
            continue
        opts = line[: m.start()].strip()
        if needle in opts:
            matched_opts = opts
            break

    if matched_opts is None:
        return _check(
            "authorized_keys",
            "warn",
            f"No entry with {needle} found in {ak}",
        )
    bare = re.sub(r'"(?:\\.|[^"\\])*"', "", matched_opts)
    tokens = {tok.strip() for tok in bare.split(",") if tok.strip()}
    if "restrict" in tokens:
        re_enabled = sorted(tokens & UNSAFE_RESTRICT_OVERRIDES)
        if re_enabled:
            return _check(
                "authorized_keys",
                "warn",
                f"Unsafe option(s) re-enabled on restrict line: "
                f"{', '.join(re_enabled)}",
            )
        return _check(
            "authorized_keys", "pass", f"Found restricted {needle} entry"
        )
    missing = [opt for opt in REQUIRED_AUTH_OPTS if opt not in tokens]
    if missing:
        return _check(
            "authorized_keys",
            "warn",
            f"Found {needle} but missing option(s): {', '.join(missing)}",
        )
    return _check(
        "authorized_keys",
        "pass",
        f"Found {needle} with all recommended restrictions",
    )


def verify_gate_core(gate_dir: Path | str) -> list[dict[str, str]]:
    """Fast self-checks run automatically by ``gate_init(..., verify=True)``."""
    cfg = GateConfig.load(gate_dir)
    dispatch_sh = Path(cfg.gate_dir).expanduser().resolve() / "dispatch.sh"
    checks = [
        _check_dispatch_allow(dispatch_sh),
        _check_dispatch_deny(dispatch_sh),
        _check_lsf_env(cfg),
    ]
    failed = [c for c in checks if c["status"] == "fail"]
    if failed:
        msgs = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        raise RuntimeError(f"Gate verification failed: {msgs}")
    return checks


def gate_doctor(
    gate_dir: Path | str = DEFAULT_GATE_DIR,
    *,
    check_b2: bool = True,
    authorized_keys: Path | str | None = None,
) -> dict[str, Any]:
    """Run all human-side diagnostics on an initialized gate directory."""
    gd = Path(gate_dir).expanduser().resolve()
    checks: list[dict[str, str]] = []
    try:
        cfg = GateConfig.load(gd)
    except Exception as exc:
        checks.append(_check("config", "fail", str(exc)))
        return {
            "ok": False,
            "gate_dir": str(gd),
            "summary": {"pass": 0, "warn": 0, "fail": 1, "skip": 0},
            "checks": checks,
        }

    checks.append(
        _check("config", "pass", f"gate.yaml loaded (work_dir={cfg.work_dir})")
    )
    dispatch_sh = Path(cfg.gate_dir).expanduser().resolve() / "dispatch.sh"
    ak_path = Path(authorized_keys) if authorized_keys is not None else None
    checks.extend(
        [
            _check_permissions(gd),
            _check_disk(cfg),
            _check_profiles(gd),
            _check_parquet_deps(dispatch_sh),
            _check_dispatch_allow(dispatch_sh),
            _check_dispatch_deny(dispatch_sh),
            _check_lsf_env(cfg),
            _check_basf2_env(cfg, check_b2=check_b2),
            _check_authorized_keys(dispatch_sh, ak_path),
        ]
    )
    summary = {
        k: sum(1 for c in checks if c["status"] == k)
        for k in ("pass", "warn", "fail", "skip")
    }
    return {
        "ok": summary["fail"] == 0,
        "gate_dir": str(gd),
        "summary": summary,
        "checks": checks,
    }


def _ssh_tok(val: str, label: str) -> str:
    if not val or not SSH_TOKEN_RE.match(val):
        raise ValueError(f"Invalid {label}: {val!r}")
    return val


def _ssh_path(val: str, label: str) -> str:
    if not val or "\n" in val or "\r" in val or '"' in val:
        raise ValueError(f"Invalid {label}: {val!r}")
    return val


def gate_ssh_config(
    *,
    user: str,
    host: str,
    alias: str = "b2-ai",
    jump_host: str | None = None,
    jump_user: str | None = None,
    jump_alias: str | None = None,
    key_path: str | None = None,
    agent_sock: str = "~/.ssh/b2_ai_agent.sock",
    dispatch_path: str | None = None,
    gate_dir: Path | str = DEFAULT_GATE_DIR,
    connect_timeout: int = 10,
    agent_lifetime: str = "8h",
) -> dict[str, Any]:
    """Render ready-to-paste SSH config, authorized_keys, and agent snippets.

    Strictly read-only: never writes to ``~/.ssh/``.
    """
    u = _ssh_tok(user, "user")
    h = _ssh_tok(host, "host")
    al = _ssh_tok(alias, "alias")
    kp = _ssh_path(
        key_path if key_path is not None else f"~/.ssh/id_{al.replace('-', '_')}",
        "key_path",
    )
    sock = _ssh_path(agent_sock, "agent_sock")
    life = _ssh_tok(agent_lifetime, "agent_lifetime")
    if connect_timeout < 1:
        raise ValueError("connect_timeout must be >= 1")

    if dispatch_path is not None:
        disp = _ssh_path(dispatch_path, "dispatch_path")
    else:
        gd = Path(gate_dir).expanduser().resolve()
        if (gd / "gate.yaml").is_file():
            cfg = GateConfig.load(gd)
            disp = str(
                Path(cfg.gate_dir).expanduser().resolve() / "dispatch.sh"
            )
        else:
            disp = "/path/to/b2_ai_gate/dispatch.sh"

    common = [
        f"    IdentityFile {kp}",
        "    IdentitiesOnly yes",
        f"    IdentityAgent {sock}",
        "    ControlMaster no",
        "    ControlPath none",
        f"    ConnectTimeout {connect_timeout}",
        "    ServerAliveInterval 15",
        "    ServerAliveCountMax 3",
        "    GSSAPIAuthentication no",
    ]
    blocks: list[str] = []
    j_prefix: str | None = None
    j_alias_out: str | None = None
    if jump_host:
        jh = _ssh_tok(jump_host, "jump_host")
        ju = _ssh_tok(jump_user or u, "jump_user")
        ja = _ssh_tok(jump_alias or f"{al}-jump", "jump_alias")
        j_alias_out = ja
        blocks.append(
            "\n".join([f"Host {ja}", f"    HostName {jh}", f"    User {ju}", *common])
        )
        blocks.append(
            "\n".join(
                [
                    f"Host {al}",
                    f"    HostName {h}",
                    f"    User {u}",
                    f"    ProxyJump {ja}",
                    *common,
                ]
            )
        )
        j_prefix = (
            f'restrict,port-forwarding,permitopen="{h}:22",command="/bin/false"'
        )
    else:
        blocks.append(
            "\n".join([f"Host {al}", f"    HostName {h}", f"    User {u}", *common])
        )

    t_prefix = (
        f'command="{disp}",no-port-forwarding,'
        "no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc"
    )
    return {
        "ok": True,
        "alias": al,
        "jump_alias": j_alias_out,
        "ssh_config": "\n\n".join(blocks) + "\n",
        "jump_authorized_keys_prefix": j_prefix,
        "target_authorized_keys_prefix": t_prefix,
        "commands": {
            "keygen": f'ssh-keygen -t ed25519 -f {kp} -C "{al}"',
            "unlock": (
                f"chmod 700 ~/.ssh && rm -f {sock} && "
                f"ssh-agent -a {sock} >/dev/null && "
                f"SSH_AUTH_SOCK={sock} ssh-add -t {life} {kp}"
            ),
            "revoke": f"SSH_AUTH_SOCK={sock} ssh-add -D",
            "test": f"ssh -o BatchMode=yes {al} info",
        },
    }


def format_ssh_config_raw(payload: dict[str, Any]) -> str:
    """Format ``gate_ssh_config`` output as a copy-pasteable text guide."""
    cmds = payload["commands"]
    step = 1
    lines = [
        f"# {step}. Create dedicated SSH key locally (skip if it exists):",
        cmds["keygen"],
        "",
    ]
    step += 1
    lines.extend(
        [
            f"# {step}. Append to local ~/.ssh/config (chmod 600 ~/.ssh/config):",
            payload["ssh_config"].rstrip("\n"),
            "",
        ]
    )
    if payload.get("jump_authorized_keys_prefix"):
        step += 1
        lines.extend(
            [
                f"# {step}. Prepend to your .pub key on jump host "
                "(~/.ssh/authorized_keys):",
                payload["jump_authorized_keys_prefix"],
                "",
            ]
        )
    step += 1
    lines.extend(
        [
            f"# {step}. Prepend to your .pub key on compute server "
            "(~/.ssh/authorized_keys):",
            payload["target_authorized_keys_prefix"],
            "",
        ]
    )
    step += 1
    lines.extend(
        [
            f"# {step}. Unlock agent for bounded window / test / revoke anytime:",
            cmds["unlock"],
            cmds["test"],
            f"# Revoke: {cmds['revoke']}",
            "",
        ]
    )
    return "\n".join(lines)


def _diff_text(
    old_text: str,
    new_text: str,
    *,
    label: str,
    old_sha: str | None,
    new_sha: str | None,
) -> dict[str, Any]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"installed/{label}",
            tofile=f"proposed/{label}",
            n=3,
        )
    )
    added = sum(
        1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")
    )
    removed = sum(
        1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")
    )
    return {
        "changed": old_text != new_text,
        "old_sha256": old_sha,
        "new_sha256": new_sha,
        "lines_added": added,
        "lines_removed": removed,
        "diff": "".join(diff_lines),
    }


def gate_diff_profile(
    gate_dir: Path | str,
    name: str,
    *,
    sim: Path | str | None = None,
    recon: Path | str | None = None,
    params_schema: Path | str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Compare proposed steering/schema edits against an installed profile."""
    if all(x is None for x in (sim, recon, params_schema, description)):
        raise ValueError(
            "Provide at least one of sim, recon, params_schema, or description"
        )
    gd = Path(GateConfig.load(gate_dir).gate_dir).expanduser().resolve()
    pname = _name(name, "profile")
    sim_cur, rec_cur = _profile_files(gd, pname)
    pdir = sim_cur.parent
    schema_cur, _ = _profile_schema(pdir)

    files: dict[str, dict[str, Any]] = {}
    for key, fname, cur_p, prop in (
        ("sim", "steer_sim.py", sim_cur, sim),
        ("recon", "steer_recon.py", rec_cur, recon),
        ("params_schema", "params_schema.yaml", schema_cur, params_schema),
    ):
        if prop is None:
            continue
        sp = Path(prop).expanduser().resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"Proposed {key} file not found: {sp}")
        if key == "params_schema":
            ProfileParamsSchema.load(sp)
        old_text = (
            "" if cur_p is None or not cur_p.is_file() else cur_p.read_text("utf-8")
        )
        old_sha = None if cur_p is None or not cur_p.is_file() else file_sha256(cur_p)
        new_text = sp.read_text("utf-8")
        files[key] = _diff_text(
            old_text,
            new_text,
            label=fname,
            old_sha=old_sha,
            new_sha=file_sha256(sp),
        )

    if description is not None:
        old_desc = _profile_description(pdir)
        new_desc = description.strip()
        old_d = (old_desc + "\n") if old_desc else ""
        new_d = (new_desc + "\n") if new_desc else ""
        files["description"] = _diff_text(
            old_d,
            new_d,
            label="description.txt",
            old_sha=None,
            new_sha=None,
        )

    return {
        "ok": True,
        "profile": pname,
        "changed": any(entry["changed"] for entry in files.values()),
        "files": files,
    }


def format_profile_diff_raw(payload: dict[str, Any]) -> str:
    """Format ``gate_diff_profile`` / ``gate_update_profile`` for human review."""
    status = (
        "APPLIED"
        if payload.get("applied")
        else ("CHANGED (dry-run)" if payload.get("changed") else "NO CHANGES")
    )
    lines = [f"=== Profile {payload['profile']!r}: {status} ==="]
    for key, info in payload["files"].items():
        if not info["changed"]:
            lines.append(f"[{key}] unchanged")
            continue
        old_s = (info["old_sha256"] or "<none>")[:12]
        new_s = (info["new_sha256"] or "<none>")[:12]
        lines.append(
            f"[{key}] +{info['lines_added']}/-{info['lines_removed']} lines"
            f" ({old_s} -> {new_s})"
        )
        if info["diff"]:
            lines.append(info["diff"].rstrip("\n"))
    return "\n".join(lines) + "\n"


def gate_update_profile(
    gate_dir: Path | str,
    name: str,
    *,
    sim: Path | str | None = None,
    recon: Path | str | None = None,
    params_schema: Path | str | None = None,
    description: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Review (dry-run) or apply partial updates to an installed profile."""
    diff_res = gate_diff_profile(
        gate_dir,
        name,
        sim=sim,
        recon=recon,
        params_schema=params_schema,
        description=description,
    )
    if not apply:
        return {**diff_res, "applied": False}

    gd = Path(GateConfig.load(gate_dir).gate_dir).expanduser().resolve()
    pdir = _safe(gd / "profiles", _name(name, "profile"))
    for src, dst in (
        (sim, pdir / "steer_sim.py"),
        (recon, pdir / "steer_recon.py"),
        (params_schema, pdir / "params_schema.yaml"),
    ):
        if src is None:
            continue
        sp = Path(src).expanduser().resolve()
        try:
            if dst.exists():
                os.chmod(dst, 0o600)
            shutil.copy2(sp, dst)
            os.chmod(dst, 0o444)
        except OSError:
            shutil.copy2(sp, dst)
    if description is not None:
        atomic_write(pdir / "description.txt", description.strip() + "\n")

    return {**diff_res, "applied": True}
