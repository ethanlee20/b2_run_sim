"""Human-only admin tools, diagnostics, and diff-review helpers for the gate.

Never imported by the SSH verb dispatcher so ``gate.py`` stays minimal and
auditable. Diagnostic helpers (``gate_doctor``, ``gate_ssh_config``) are
read-only; ``gate_update_profile`` previews a unified diff by default and
mutates only when ``apply=True`` is explicitly passed.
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
    AUTHORIZED_KEYS_OPTS,
    DEFAULT_GATE_DIR,
    NAME_RE,
    GateConfig,
    ProfilePaths,
    authorized_keys_prefix,
    disk_used_pct,
    install_readonly,
    profile_description,
    profile_files,
    profile_schema,
    safe_subpath,
    validate_name,
)
from .model import atomic_write, file_sha256
from .params import ProfileParamsSchema

CheckStatus = Literal["pass", "warn", "fail", "skip"]

REQUIRED_AUTH_OPTS = AUTHORIZED_KEYS_OPTS
UNSAFE_RESTRICT_OVERRIDES = frozenset(
    {"port-forwarding", "X11-forwarding", "agent-forwarding", "pty", "user-rc"}
)
KEY_TYPE_RE = re.compile(
    r"\s+(ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-\S+|sk-\S+)\s+"
)
SSH_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:@/-]+$")


def _check(name: str, status: CheckStatus, detail: str) -> dict[str, str]:
    """Build one structured diagnostic check result dict."""
    return {"name": name, "status": status, "detail": detail}


def _extract_dispatch_python(dispatch_sh: Path) -> str:
    """Parse the Python executable path from ``dispatch.sh``'s ``exec`` line."""
    if dispatch_sh.is_file():
        for line in dispatch_sh.read_text("utf-8").splitlines():
            if line.startswith("exec "):
                parts = shlex.split(line)
                if len(parts) >= 2:
                    return parts[1]
    return sys.executable


def _check_permissions(gate_path: Path) -> dict[str, str]:
    """Verify POSIX permissions on ``gate_dir``, ``gate.yaml``, and ``dispatch.sh``."""
    if os.name == "nt":
        return _check(
            "permissions", "skip", "POSIX permission checks skipped on Windows"
        )
    gate_yaml = gate_path / "gate.yaml"
    dispatch = gate_path / "dispatch.sh"
    missing = [
        path.name for path in (gate_path, gate_yaml, dispatch) if not path.exists()
    ]
    if missing:
        return _check(
            "permissions", "fail", f"Missing required files: {missing}"
        )

    modes = {
        "gate_dir": stat.S_IMODE(gate_path.stat().st_mode),
        "gate.yaml": stat.S_IMODE(gate_yaml.stat().st_mode),
        "dispatch.sh": stat.S_IMODE(dispatch.stat().st_mode),
    }
    if not (modes["dispatch.sh"] & 0o100):
        return _check(
            "permissions", "fail", "dispatch.sh is not executable (chmod 700)"
        )
    writable = [k for k, mode in modes.items() if mode & 0o022]
    if writable:
        return _check(
            "permissions",
            "fail",
            f"Group/world writable (security risk): {', '.join(writable)}",
        )
    broad = [k for k, mode in modes.items() if mode & 0o077]
    summary = " ".join(f"{k}=0{mode:03o}" for k, mode in modes.items())
    if broad:
        return _check(
            "permissions",
            "warn",
            f"Overly broad permissions ({summary}); recommend 0700/0600/0700",
        )
    return _check("permissions", "pass", summary)


def _check_disk(cfg: GateConfig) -> dict[str, str]:
    """Check that ``work_dir`` exists and disk usage is below ``max_disk_pct``."""
    work_path = cfg.work_dir_path
    if not work_path.is_dir():
        return _check("disk", "fail", f"work_dir does not exist: {work_path}")
    pct = disk_used_pct(work_path)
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


def _check_profiles(gate_path: Path) -> dict[str, str]:
    """Validate installed profiles, schemas, and read-only file permissions."""
    profiles_root = gate_path / "profiles"
    if not profiles_root.is_dir():
        return _check(
            "profiles", "fail", f"profiles dir missing: {profiles_root}"
        )
    entries = sorted(profiles_root.iterdir())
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
            sim_path, recon_path = profile_files(gate_path, entry.name)
            schema_path, _ = profile_schema(sim_path.parent)
        except Exception as exc:
            return _check("profiles", "fail", f"{entry.name}: {exc}")
        names.append(entry.name)
        if os.name != "nt":
            check_files = [sim_path, recon_path]
            if schema_path is not None:
                check_files.append(schema_path)
            for path in check_files:
                if stat.S_IMODE(path.stat().st_mode) & 0o222:
                    writable.append(f"{entry.name}/{path.name}")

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
    """Check whether ``uproot`` and ``pyarrow`` are importable by the gate venv."""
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
    """Return True on POSIX systems where ``bash`` is on ``PATH``."""
    return os.name != "nt" and shutil.which("bash") is not None


def _run_bash(
    args: list[str],
    *,
    timeout: int,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``bash`` non-interactively with ``stdin=DEVNULL`` and timeout."""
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
    """Execute ``dispatch.sh`` with ``SSH_ORIGINAL_COMMAND`` and verify JSON."""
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
    """Verify ``dispatch.sh`` accepts the read-only ``info`` verb."""
    return _check_dispatch_cmd(
        dispatch_sh, name="dispatch_allow", command="info", expect_ok=True
    )


def _check_dispatch_deny(dispatch_sh: Path) -> dict[str, str]:
    """Verify ``dispatch.sh`` rejects arbitrary shell commands."""
    return _check_dispatch_cmd(
        dispatch_sh, name="dispatch_deny", command="bash -c id", expect_ok=False
    )


def _check_lsf_env(cfg: GateConfig) -> dict[str, str]:
    """Verify LSF environment loading exposes ``LSF_ENVDIR`` and LSF CLIs."""
    if not _posix_bash_available():
        return _check("lsf_env", "skip", "POSIX LSF check skipped on Windows")
    if not cfg.lsf_profile:
        found = [cmd for cmd in ("bsub", "bjobs", "bkill") if shutil.which(cmd)]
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
        key
        for key, val in (
            ("LSF_ENVDIR", envdir),
            ("bsub", bsub),
            ("bjobs", bjobs),
            ("bkill", bkill),
        )
        if not val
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


def _check_basf2_env(
    cfg: GateConfig, *, check_b2: bool = True
) -> dict[str, str]:
    """Verify non-interactive ``b2setup`` loads ``basf2`` cleanly."""
    if not _posix_bash_available():
        return _check(
            "basf2_env", "skip", "POSIX basf2 check skipped on Windows"
        )
    if not check_b2:
        return _check("basf2_env", "skip", "skipped (--no-check-b2)")
    if not cfg.b2_release:
        return _check("basf2_env", "skip", "no b2_release configured")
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
    """Inspect ``authorized_keys`` for a locked-down ``dispatch.sh`` entry."""
    auth_keys = (
        Path(auth_keys_path).expanduser()
        if auth_keys_path is not None
        else Path.home() / ".ssh" / "authorized_keys"
    )
    if not auth_keys.is_file():
        return _check(
            "authorized_keys",
            "warn",
            f"{auth_keys} not found;"
            " add the authorized_keys_prefix from gate init",
        )
    needle = f'command="{dispatch_sh}"'
    matched_opts: str | None = None
    for raw in auth_keys.read_text("utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = KEY_TYPE_RE.search(line)
        if not match:
            continue
        opts = line[: match.start()].strip()
        if needle in opts:
            matched_opts = opts
            break

    if matched_opts is None:
        return _check(
            "authorized_keys",
            "warn",
            f"No entry with {needle} found in {auth_keys}",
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
    dispatch_sh = cfg.gate_dir_path / "dispatch.sh"
    checks = [
        _check_dispatch_allow(dispatch_sh),
        _check_dispatch_deny(dispatch_sh),
        _check_lsf_env(cfg),
    ]
    failed = [check for check in checks if check["status"] == "fail"]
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
    gate_path = Path(gate_dir).expanduser().resolve()
    checks: list[dict[str, str]] = []
    try:
        cfg = GateConfig.load(gate_path)
    except Exception as exc:
        checks.append(_check("config", "fail", str(exc)))
        return {
            "ok": False,
            "gate_dir": str(gate_path),
            "summary": {"pass": 0, "warn": 0, "fail": 1, "skip": 0},
            "checks": checks,
        }

    checks.append(
        _check("config", "pass", f"gate.yaml loaded (work_dir={cfg.work_dir})")
    )
    dispatch_sh = cfg.gate_dir_path / "dispatch.sh"
    auth_keys_path = (
        Path(authorized_keys) if authorized_keys is not None else None
    )
    checks.extend(
        [
            _check_permissions(gate_path),
            _check_disk(cfg),
            _check_profiles(gate_path),
            _check_parquet_deps(dispatch_sh),
            _check_dispatch_allow(dispatch_sh),
            _check_dispatch_deny(dispatch_sh),
            _check_lsf_env(cfg),
            _check_basf2_env(cfg, check_b2=check_b2),
            _check_authorized_keys(dispatch_sh, auth_keys_path),
        ]
    )
    summary = {
        status_key: sum(1 for check in checks if check["status"] == status_key)
        for status_key in ("pass", "warn", "fail", "skip")
    }
    return {
        "ok": summary["fail"] == 0,
        "gate_dir": str(gate_path),
        "summary": summary,
        "checks": checks,
    }


def _ssh_token(value: str, label: str) -> str:
    """Validate that an SSH config token has no whitespace or metacharacters."""
    if not value or not SSH_TOKEN_RE.match(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _ssh_path(value: str, label: str) -> str:
    """Validate that an SSH path string contains no newlines or quotes."""
    if not value or "\n" in value or "\r" in value or '"' in value:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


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
    safe_user = _ssh_token(user, "user")
    safe_host = _ssh_token(host, "host")
    safe_alias = _ssh_token(alias, "alias")
    default_key = f"~/.ssh/id_{safe_alias.replace('-', '_')}"
    safe_key_path = _ssh_path(
        key_path if key_path is not None else default_key, "key_path"
    )
    safe_sock = _ssh_path(agent_sock, "agent_sock")
    safe_lifetime = _ssh_token(agent_lifetime, "agent_lifetime")
    if connect_timeout < 1:
        raise ValueError("connect_timeout must be >= 1")

    if dispatch_path is not None:
        resolved_dispatch = _ssh_path(dispatch_path, "dispatch_path")
    else:
        gate_path = Path(gate_dir).expanduser().resolve()
        if (gate_path / "gate.yaml").is_file():
            resolved_dispatch = str(
                GateConfig.load(gate_path).gate_dir_path / "dispatch.sh"
            )
        else:
            resolved_dispatch = "/path/to/b2_ai_gate/dispatch.sh"

    common = [
        f"    IdentityFile {safe_key_path}",
        "    IdentitiesOnly yes",
        f"    IdentityAgent {safe_sock}",
        "    ControlMaster no",
        "    ControlPath none",
        f"    ConnectTimeout {connect_timeout}",
        "    ServerAliveInterval 15",
        "    ServerAliveCountMax 3",
        "    GSSAPIAuthentication no",
    ]
    blocks: list[str] = []
    jump_prefix: str | None = None
    jump_alias_out: str | None = None
    if jump_host:
        safe_jump_host = _ssh_token(jump_host, "jump_host")
        safe_jump_user = _ssh_token(jump_user or safe_user, "jump_user")
        safe_jump_alias = _ssh_token(
            jump_alias or f"{safe_alias}-jump", "jump_alias"
        )
        jump_alias_out = safe_jump_alias
        blocks.append(
            "\n".join(
                [
                    f"Host {safe_jump_alias}",
                    f"    HostName {safe_jump_host}",
                    f"    User {safe_jump_user}",
                    *common,
                ]
            )
        )
        blocks.append(
            "\n".join(
                [
                    f"Host {safe_alias}",
                    f"    HostName {safe_host}",
                    f"    User {safe_user}",
                    f"    ProxyJump {safe_jump_alias}",
                    *common,
                ]
            )
        )
        jump_prefix = (
            f'restrict,port-forwarding,permitopen="{safe_host}:22",'
            'command="/bin/false"'
        )
    else:
        blocks.append(
            "\n".join(
                [
                    f"Host {safe_alias}",
                    f"    HostName {safe_host}",
                    f"    User {safe_user}",
                    *common,
                ]
            )
        )

    target_prefix = authorized_keys_prefix(resolved_dispatch)
    return {
        "ok": True,
        "alias": safe_alias,
        "jump_alias": jump_alias_out,
        "ssh_config": "\n\n".join(blocks) + "\n",
        "jump_authorized_keys_prefix": jump_prefix,
        "target_authorized_keys_prefix": target_prefix,
        "commands": {
            "keygen": (
                f'ssh-keygen -t ed25519 -f {safe_key_path} -C "{safe_alias}"'
            ),
            "unlock": (
                f"chmod 700 ~/.ssh && rm -f {safe_sock} && "
                f"ssh-agent -a {safe_sock} >/dev/null && "
                f"SSH_AUTH_SOCK={safe_sock} ssh-add -t {safe_lifetime}"
                f" {safe_key_path}"
            ),
            "revoke": f"SSH_AUTH_SOCK={safe_sock} ssh-add -D",
            "test": f"ssh -o BatchMode=yes {safe_alias} info",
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
    """Compute a unified diff and added/removed line counts between two texts."""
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


def format_profile_diff_raw(payload: dict[str, Any]) -> str:
    """Format ``gate_update_profile`` output as a human-readable diff."""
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
        old_sha_short = (info["old_sha256"] or "<none>")[:12]
        new_sha_short = (info["new_sha256"] or "<none>")[:12]
        lines.append(
            f"[{key}] +{info['lines_added']}/-{info['lines_removed']} lines"
            f" ({old_sha_short} -> {new_sha_short})"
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
    """Preview unified diff (default dry-run) or apply partial profile edits."""
    if all(x is None for x in (sim, recon, params_schema, description)):
        raise ValueError(
            "Provide at least one of sim, recon, params_schema, or description"
        )
    gate_path = GateConfig.load(gate_dir).gate_dir_path
    profile_name = validate_name(name, "profile")
    sim_cur, recon_cur = profile_files(gate_path, profile_name)
    profile_paths = ProfilePaths(
        safe_subpath(gate_path / "profiles", profile_name)
    )
    schema_cur, _ = profile_schema(profile_paths.root)

    files: dict[str, dict[str, Any]] = {}
    for key, filename, current_path, proposed in (
        ("sim", profile_paths.sim.name, sim_cur, sim),
        ("recon", profile_paths.recon.name, recon_cur, recon),
        (
            "params_schema",
            profile_paths.params_schema.name,
            schema_cur,
            params_schema,
        ),
    ):
        if proposed is None:
            continue
        proposed_path = Path(proposed).expanduser().resolve()
        if not proposed_path.is_file():
            raise FileNotFoundError(
                f"Proposed {key} file not found: {proposed_path}"
            )
        if key == "params_schema":
            ProfileParamsSchema.load(proposed_path)
        has_current = current_path is not None and current_path.is_file()
        old_text = current_path.read_text("utf-8") if has_current else ""
        old_sha = file_sha256(current_path) if has_current else None
        files[key] = _diff_text(
            old_text,
            proposed_path.read_text("utf-8"),
            label=filename,
            old_sha=old_sha,
            new_sha=file_sha256(proposed_path),
        )

    if description is not None:
        old_desc = profile_description(profile_paths.root)
        new_desc = description.strip()
        files["description"] = _diff_text(
            (old_desc + "\n") if old_desc else "",
            (new_desc + "\n") if new_desc else "",
            label=profile_paths.description.name,
            old_sha=None,
            new_sha=None,
        )

    result: dict[str, Any] = {
        "ok": True,
        "profile": profile_name,
        "changed": any(entry["changed"] for entry in files.values()),
        "applied": False,
        "files": files,
    }
    if not apply:
        return result

    for src, dst in (
        (sim, profile_paths.sim),
        (recon, profile_paths.recon),
        (params_schema, profile_paths.params_schema),
    ):
        if src is not None:
            install_readonly(src, dst)
    if description is not None:
        atomic_write(profile_paths.description, description.strip() + "\n")
    result["applied"] = True
    return result
