from __future__ import annotations

import json

import click

from . import workflow

__version__ = "0.1.0"


def _emit(payload: dict, *, exit_code: int = 0) -> None:
    click.echo(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(exit_code)


def _fail_if_needed(payload: dict) -> None:
    if payload.get("ok") is False:
        _emit(payload, exit_code=1)
    _emit(payload, exit_code=0)


@click.group()
@click.version_option(version=__version__)
def main() -> None:
    """Deterministic Belle II campaign executor for humans and agents."""


@main.command("validate")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
def validate_cmd(campaign: str) -> None:
    """Validate a campaign YAML file."""
    _fail_if_needed(workflow.validate(campaign))


@main.command("plan")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
def plan_cmd(campaign: str) -> None:
    """Show what a campaign would create (no side effects)."""
    payload = workflow.plan(campaign)
    _emit(payload, exit_code=0 if payload.get("ok") else 1)


@main.command("setup")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--exist-ok/--no-exist-ok",
    default=False,
    help="Reuse an existing identical run directory.",
)
def setup_cmd(campaign: str, exist_ok: bool) -> None:
    """Create run/trial directories, metadata, and parameter manifest."""
    try:
        payload = workflow.setup(campaign, exist_ok=exist_ok)
    except FileExistsError as exc:
        _emit({"ok": False, "issues": [str(exc)]}, exit_code=1)
    _fail_if_needed(payload)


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
    "--submitter",
    type=click.Choice(["lsf", "local"]),
    default="lsf",
    show_default=True,
)
@click.option("--quiet", is_flag=True, help="Suppress per-job lines.")
def submit_cmd(
    campaign: str,
    dry_run: bool,
    yes: bool,
    submitter: str,
    quiet: bool,
) -> None:
    """Submit ready/failed jobs (dry-run by default)."""
    try:
        payload = workflow.submit(
            campaign,
            dry_run=dry_run,
            yes=yes,
            submitter=submitter,
            verbose=not quiet,
        )
    except RuntimeError as exc:
        _emit({"ok": False, "issues": [str(exc)]}, exit_code=1)
    _fail_if_needed(payload)


@main.command("poll")
@click.option("--run-dir", type=click.Path(file_okay=False))
@click.option(
    "--campaign",
    type=click.Path(exists=True, dir_okay=False),
    help="Use the campaign's run directory.",
)
def poll_cmd(run_dir: str | None, campaign: str | None) -> None:
    """Refresh job ledger and print aggregate status."""
    try:
        resolved = workflow.resolve_run_dir(run_dir, campaign)
    except ValueError as exc:
        _emit({"ok": False, "issues": [str(exc)]}, exit_code=1)
    _fail_if_needed(workflow.poll(resolved))


@main.command("report")
@click.option("--run-dir", type=click.Path(file_okay=False))
@click.option(
    "--campaign",
    type=click.Path(exists=True, dir_okay=False),
)
def report_cmd(run_dir: str | None, campaign: str | None) -> None:
    """Print status plus failed-job details."""
    try:
        resolved = workflow.resolve_run_dir(run_dir, campaign)
    except ValueError as exc:
        _emit({"ok": False, "issues": [str(exc)]}, exit_code=1)
    _fail_if_needed(workflow.report(resolved))


@main.command("retry-failed")
@click.argument("campaign", type=click.Path(exists=True, dir_okay=False))
@click.option("--dry-run/--no-dry-run", default=True, show_default=True)
@click.option("--yes", is_flag=True)
@click.option(
    "--submitter",
    type=click.Choice(["lsf", "local"]),
    default="lsf",
    show_default=True,
)
@click.option("--quiet", is_flag=True)
def retry_failed_cmd(
    campaign: str,
    dry_run: bool,
    yes: bool,
    submitter: str,
    quiet: bool,
) -> None:
    """Re-queue only failed jobs."""
    try:
        payload = workflow.retry_failed(
            campaign,
            dry_run=dry_run,
            yes=yes,
            submitter=submitter,
            verbose=not quiet,
        )
    except RuntimeError as exc:
        _emit({"ok": False, "issues": [str(exc)]}, exit_code=1)
    _fail_if_needed(payload)


if __name__ == "__main__":
    main(prog_name="b2-run-sim")
