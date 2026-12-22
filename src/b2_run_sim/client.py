"""Retry-safe local client for the restricted ``b2-run-sim gate`` SSH server."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml

from .model import atomic_target

Transport = Literal["ssh", "wsl"]
CommandRunner = Callable[
    [list[str], bytes | None],
    tuple[int, bytes, bytes],
]


class GateError(RuntimeError):
    """Structured error raised when a gate SSH call fails."""

    def __init__(
        self,
        command: str,
        returncode: int = 1,
        issues: list[str] | None = None,
        stderr: str = "",
        stdout: str = "",
    ) -> None:
        super().__init__(command, returncode, issues, stderr, stdout)
        self.command = command
        self.returncode = returncode
        self.issues = list(issues or [])
        self.stderr = stderr
        self.stdout = stdout

    def __str__(self) -> str:
        detail = (
            "; ".join(self.issues)
            if self.issues
            else (
                self.stderr.strip()
                or self.stdout.strip()
                or f"exit {self.returncode}"
            )
        )
        return (
            f"Gate command failed (rc={self.returncode}):"
            f" {self.command} — {detail}"
        )


def _default_runner(
    argv: list[str],
    stdin_bytes: bytes | None,
) -> tuple[int, bytes, bytes]:
    """Run an external SSH command and return ``(returncode, stdout, stderr)``."""
    proc = subprocess.run(
        argv,
        input=stdin_bytes,
        stdin=subprocess.DEVNULL if stdin_bytes is None else None,
        capture_output=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


class GateClient:
    """Ergonomic, retry-safe client for ``b2-run-sim gate`` over SSH.

    Automatically retries transient SSH transport failures (exit code 255)
    with exponential backoff, streams binary exports atomically to disk, and
    returns compact parsed JSON payloads.
    """

    def __init__(
        self,
        host: str | None = None,
        *,
        transport: Transport | None = None,
        connect_timeout: int = 15,
        retries: int = 5,
        retry_backoff: float = 2.0,
        extra_ssh_args: list[str] | None = None,
        runner: CommandRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_host = host or os.environ.get("B2_RUN_SIM_GATE_HOST")
        if not resolved_host:
            raise ValueError(
                "host is required (or set B2_RUN_SIM_GATE_HOST)"
            )
        if transport is None:
            env_t = os.environ.get("B2_RUN_SIM_SSH_TRANSPORT", "ssh").lower()
            if env_t not in ("ssh", "wsl"):
                raise ValueError(
                    f"Invalid B2_RUN_SIM_SSH_TRANSPORT: {env_t!r}"
                )
            transport = env_t  # type: ignore[assignment]
        if retries < 1:
            raise ValueError("retries must be >= 1")
        if connect_timeout < 1:
            raise ValueError("connect_timeout must be >= 1")

        self.host = resolved_host
        self.transport: Transport = transport
        self.connect_timeout = connect_timeout
        self.retries = retries
        self.retry_backoff = retry_backoff
        self.extra_ssh_args = list(extra_ssh_args or [])
        self._runner = runner or _default_runner
        self._sleep = sleep_fn

    def _build_argv(self, remote_cmd: str, *, has_stdin: bool) -> list[str]:
        prefix = ["wsl", "ssh"] if self.transport == "wsl" else ["ssh"]
        args = [
            *prefix,
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            *self.extra_ssh_args,
        ]
        if not has_stdin:
            args.append("-n")
        args.extend([self.host, remote_cmd])
        return args

    def call_raw(
        self,
        remote_cmd: str,
        *,
        stdin_bytes: bytes | None = None,
    ) -> tuple[int, bytes, str]:
        """Run one gate verb over SSH, retrying only on SSH exit code 255."""
        argv = self._build_argv(remote_cmd, has_stdin=stdin_bytes is not None)
        last: tuple[int, bytes, str] = (255, b"", "")
        for attempt in range(self.retries):
            rc, out, err_b = self._runner(argv, stdin_bytes)
            err = err_b.decode("utf-8", errors="replace")
            last = (rc, out, err)
            if rc != 255:
                return last
            if attempt + 1 < self.retries:
                delay = self.retry_backoff * (2**attempt)
                self._sleep(min(delay, 30.0))
        return last

    def call_json(
        self,
        remote_cmd: str,
        *,
        stdin_text: str | None = None,
    ) -> dict[str, Any]:
        """Execute a JSON-returning gate verb and raise ``GateError`` if bad."""
        stdin_bytes = (
            None if stdin_text is None else stdin_text.encode("utf-8")
        )
        rc, out_b, err = self.call_raw(remote_cmd, stdin_bytes=stdin_bytes)
        text = out_b.decode("utf-8", errors="replace").strip()
        payload: dict[str, Any] | None = None
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = None
        if rc != 0 or payload is None or not payload.get("ok", True):
            issues = (
                list(payload.get("issues", []))
                if payload and isinstance(payload.get("issues"), list)
                else []
            )
            raise GateError(
                remote_cmd,
                rc,
                issues,
                err,
                text,
            )
        return payload

    # --- High-level verb helpers --------------------------------------------

    def info(self) -> dict[str, Any]:
        return self.call_json("info")

    def show_profile(self, profile: str) -> dict[str, Any]:
        return self.call_json(f"show-profile {shlex.quote(profile)}")

    def put_dec(self, campaign: str, dec_text: str | Path) -> dict[str, Any]:
        text = (
            dec_text.read_text(encoding="utf-8")
            if isinstance(dec_text, Path)
            else dec_text
        )
        return self.call_json(
            f"put-dec {shlex.quote(campaign)}", stdin_text=text
        )

    def put_campaign(
        self,
        campaign: str,
        split: str,
        profile: str,
        config: dict[str, Any] | str | Path,
    ) -> dict[str, Any]:
        if isinstance(config, Path):
            text = config.read_text(encoding="utf-8")
        elif isinstance(config, dict):
            text = yaml.safe_dump(config, sort_keys=False)
        else:
            text = config
        cmd = (
            f"put-campaign {shlex.quote(campaign)}"
            f" {shlex.quote(split)} {shlex.quote(profile)}"
        )
        return self.call_json(cmd, stdin_text=text)

    def setup(
        self,
        campaign: str,
        split: str,
        *,
        exist_ok: bool = False,
    ) -> dict[str, Any]:
        flag = " --exist-ok" if exist_ok else ""
        return self.call_json(
            f"setup {shlex.quote(campaign)} {shlex.quote(split)}{flag}"
        )

    def submit(
        self,
        campaign: str,
        split: str,
        *,
        dry_run: bool = False,
        only_failed: bool = False,
        verbose: bool = False,
    ) -> dict[str, Any]:
        parts = ["submit", shlex.quote(campaign), shlex.quote(split)]
        if dry_run:
            parts.append("--dry-run")
        if only_failed:
            parts.append("--failed")
        if verbose:
            parts.append("--verbose")
        return self.call_json(" ".join(parts))

    def status(
        self,
        campaign: str,
        split: str,
        *,
        query_lsf: bool = True,
    ) -> dict[str, Any]:
        flag = "" if query_lsf else " --no-bjobs"
        return self.call_json(
            f"status {shlex.quote(campaign)} {shlex.quote(split)}{flag}"
        )

    def wait(
        self,
        campaign: str,
        split: str,
        *,
        poll_sec: float = 30.0,
        timeout_sec: float | None = None,
        on_poll: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll ``status`` until no jobs remain submitted or running."""
        start = time.monotonic()
        while True:
            res = self.status(campaign, split, query_lsf=True)
            if on_poll is not None:
                on_poll(res)
            state = res.get("status", {}).get("state")
            jobs = res.get("status", {}).get("jobs", {})
            active = int(jobs.get("submitted", 0)) + int(
                jobs.get("running", 0)
            )
            if state == "complete" or active == 0:
                return res
            if timeout_sec is not None and (
                time.monotonic() - start >= timeout_sec
            ):
                raise TimeoutError(
                    f"Timed out waiting for {campaign}/{split}"
                    f" (state={state}, jobs={jobs})"
                )
            self._sleep(poll_sec)

    def cancel(self, campaign: str, split: str) -> dict[str, Any]:
        return self.call_json(
            f"cancel {shlex.quote(campaign)} {shlex.quote(split)}"
        )

    def export(
        self,
        campaign: str,
        split: str,
        *,
        float32: bool = False,
        merge: bool = False,
        allow_incomplete: bool = False,
        query_lsf: bool = True,
    ) -> dict[str, Any]:
        parts = ["export", shlex.quote(campaign), shlex.quote(split)]
        if float32:
            parts.append("--float32")
        if merge:
            parts.append("--merge")
        if allow_incomplete:
            parts.append("--allow-incomplete")
        if not query_lsf:
            parts.append("--no-bjobs")
        return self.call_json(" ".join(parts))

    def fetch(
        self,
        campaign: str,
        remote_rel: str,
        dest: Path | str,
    ) -> Path:
        """Stream an exported ``.parquet`` or ``.json`` atomically to disk."""
        cmd = f"fetch {shlex.quote(campaign)} {shlex.quote(remote_rel)}"
        rc, data, err = self.call_raw(cmd)
        if rc != 0:
            raise GateError(cmd, rc, None, err)
        if not data:
            raise GateError(
                cmd,
                1,
                ["Remote fetch returned empty stream"],
                err,
            )
        dst = Path(dest)
        with atomic_target(dst) as tmp:
            tmp.write_bytes(data)
        return dst

    def clean(
        self,
        campaign: str,
        split: str,
        *,
        exports: bool = False,
    ) -> dict[str, Any]:
        flag = " --exports" if exports else ""
        return self.call_json(
            f"clean {shlex.quote(campaign)} {shlex.quote(split)}{flag}"
        )
