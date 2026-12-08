from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from subprocess import run


BSUB_JOB_RE = re.compile(r"Job <(\d+)> is submitted")


@dataclass
class SubmitResult:
    job_id: str | None
    command: str
    dry_run: bool = False
    stdout: str = ""
    stderr: str = ""


class Submitter(ABC):
    @abstractmethod
    def submit(
        self,
        wrapper_path: Path | str,
        *,
        queue: str,
        log_path: Path | str | None = None,
        dry_run: bool = False,
    ) -> SubmitResult:
        raise NotImplementedError


class LSFSubmitter(Submitter):
    """Submit wrapper scripts with IBM Spectrum LSF ``bsub``."""

    def submit(
        self,
        wrapper_path: Path | str,
        *,
        queue: str,
        log_path: Path | str | None = None,
        dry_run: bool = False,
    ) -> SubmitResult:
        wrapper_path = Path(wrapper_path)
        parts = ["bsub", "-q", queue]
        if log_path is not None:
            # LSF also captures job stdout/stderr separately from basf2 logs.
            parts.extend(["-o", str(log_path)])
        parts.append(str(wrapper_path))
        command = " ".join(parts)
        if dry_run:
            return SubmitResult(
                job_id=None,
                command=command,
                dry_run=True,
            )
        completed = run(
            parts,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        match = BSUB_JOB_RE.search(stdout) or BSUB_JOB_RE.search(stderr)
        if completed.returncode != 0 or match is None:
            raise RuntimeError(
                "bsub failed"
                f" (exit {completed.returncode}):"
                f" stdout={stdout!r} stderr={stderr!r}"
            )
        return SubmitResult(
            job_id=match.group(1),
            command=command,
            dry_run=False,
            stdout=stdout,
            stderr=stderr,
        )


class LocalSubmitter(Submitter):
    """Run the wrapper locally (useful for tiny smoke tests)."""

    def submit(
        self,
        wrapper_path: Path | str,
        *,
        queue: str,
        log_path: Path | str | None = None,
        dry_run: bool = False,
    ) -> SubmitResult:
        wrapper_path = Path(wrapper_path)
        command = f"bash {wrapper_path}"
        if dry_run:
            return SubmitResult(
                job_id=None,
                command=command,
                dry_run=True,
            )
        completed = run(
            ["bash", str(wrapper_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "local job failed"
                f" (exit {completed.returncode}):"
                f" stderr={completed.stderr!r}"
            )
        return SubmitResult(
            job_id=f"local-{wrapper_path.stem}",
            command=command,
            dry_run=False,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )


def get_submitter(name: str = "lsf") -> Submitter:
    name = name.lower()
    if name == "lsf":
        return LSFSubmitter()
    if name == "local":
        return LocalSubmitter()
    raise ValueError(f"Unknown submitter: {name!r}")
