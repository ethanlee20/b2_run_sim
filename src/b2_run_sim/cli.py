from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version

import click
import yaml
from pydantic import ValidationError

from . import api

try:
    __version__ = version("b2_run_sim")
except PackageNotFoundError:
    __version__ = "0.2.1"

_CLI_ERRORS = (
    ValidationError,
    ValueError,
    FileExistsError,
    FileNotFoundError,
    RuntimeError,
    OSError,
    yaml.YAMLError,
)


def _emit(payload: dict, *, exit_code: int = 0) -> None:
    click.echo(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(exit_code)


def _fail_if_needed(payload: dict) -> None:
    if payload.get("ok") is False:
        _emit(payload, exit_code=1)
    _emit(payload, exit_code=0)


def _call(fn, *args, **kwargs) -> dict:
    try:
        return fn(*args, **kwargs)
    except _CLI_ERRORS as exc:
        _emit({"ok": False, "issues": api.format_error(exc)}, exit_code=1)
        raise AssertionError("unreachable")  # pragma: no cover


@click.group()
@click.version_option(version=__version__)
def main() -> None:
    """Deterministic Belle II campaign executor for humans and agents."""


@main.command("validate")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
def validate_cmd(campaign: str) -> None:
    """Validate a campaign YAML file."""
    _fail_if_needed(_call(api.validate, campaign))


@main.command("plan")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
def plan_cmd(campaign: str) -> None:
    """Show what a campaign would create (no side effects)."""
    _fail_if_needed(_call(api.plan, campaign))


@main.command("setup")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--exist-ok/--no-exist-ok",
    default=False,
    help="Reuse an existing identical run directory.",
)
def setup_cmd(campaign: str, exist_ok: bool) -> None:
    """Create run/trial directories, metadata, and parameter manifest."""
    _fail_if_needed(_call(api.setup, campaign, exist_ok=exist_ok))


@main.command("submit")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--dry-run/--no-dry-run",
    default=True,
    show_default=True,
    help="Print planned bsub commands without submitting.",
)
@click.option(
    "--yes",
    is_flag=True,
    help="Required together with --no-dry-run to submit.",
)
@click.option(
    "--failed",
    "only_failed",
    is_flag=True,
    help="Only re-queue failed jobs.",
)
@click.option(
    "--backend",
    type=click.Choice(["lsf", "local"]),
    default="lsf",
    show_default=True,
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="Submit at most N actionable jobs (e.g. --limit 1 for a smoke test).",
)
@click.option("--quiet", is_flag=True, help="Suppress per-job stderr lines.")
def submit_cmd(
    campaign: str,
    dry_run: bool,
    yes: bool,
    only_failed: bool,
    backend: str,
    limit: int | None,
    quiet: bool,
) -> None:
    """Submit ready/failed jobs (dry-run by default)."""
    payload = _call(
        api.submit,
        campaign,
        dry_run=dry_run,
        yes=yes,
        only_failed=only_failed,
        backend=backend,
        limit=limit,
        verbose=not quiet,
    )
    _fail_if_needed(payload)


@main.command("poll")
@click.option("--run-dir", type=click.Path(file_okay=False))
@click.option(
    "--campaign",
    type=click.Path(exists=True, dir_okay=False),
    help="Use the campaign's run directory.",
)
@click.option(
    "--bjobs/--no-bjobs",
    default=True,
    show_default=True,
    help="Query LSF bjobs for active numeric job IDs.",
)
def poll_cmd(
    run_dir: str | None,
    campaign: str | None,
    bjobs: bool,
) -> None:
    """Refresh job ledger and print aggregate status."""
    resolved = _call(api.resolve_run_dir, run_dir, campaign)
    _fail_if_needed(_call(api.poll, resolved, query_lsf=bjobs))


@main.command("report")
@click.option("--run-dir", type=click.Path(file_okay=False))
@click.option(
    "--campaign",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--tail",
    type=click.IntRange(min=0),
    default=20,
    show_default=True,
    help="Number of trailing log lines to include per failed job.",
)
@click.option(
    "--bjobs/--no-bjobs",
    default=True,
    show_default=True,
    help="Query LSF bjobs for active numeric job IDs.",
)
def report_cmd(
    run_dir: str | None,
    campaign: str | None,
    tail: int,
    bjobs: bool,
) -> None:
    """Print status plus failed-job details."""
    resolved = _call(api.resolve_run_dir, run_dir, campaign)
    _fail_if_needed(
        _call(
            api.report,
            resolved,
            log_tail_lines=tail,
            query_lsf=bjobs,
        )
    )


if __name__ == "__main__":
    main(prog_name="b2-run-sim")
