import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError

from . import api, client, gate, gate_admin
from .client import GateClient, GateError
from .model import Backend, ParquetCompression, format_error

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
    TimeoutError,
    GateError,
    OSError,
    yaml.YAMLError,
)

CampaignArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]
CampaignOpt = Annotated[Path | None, typer.Option(exists=True, dir_okay=False)]

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Deterministic Belle II campaign executor for humans and agents.",
)


def _emit(payload: dict, *, code: int = 0) -> None:
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    raise typer.Exit(code=code)


def _run(fn, *args, **kwargs) -> None:
    try:
        payload = fn(*args, **kwargs)
    except _CLI_ERRORS as exc:
        _emit({"ok": False, "issues": format_error(exc)}, code=1)
    _emit(payload, code=0 if payload.get("ok", True) else 1)


def _version_cb(show: bool) -> None:
    if show:
        typer.echo(f"b2-run-sim, version {__version__}")
        raise typer.Exit()


@app.callback()
def _callback(
    _: Annotated[
        bool, typer.Option("--version", callback=_version_cb, is_eager=True)
    ] = False,
) -> None:
    pass


@app.command("validate")
def validate_cmd(campaign: CampaignArg) -> None:
    """Validate a campaign YAML file."""
    _run(api.validate, campaign)


@app.command("plan")
def plan_cmd(campaign: CampaignArg) -> None:
    """Show what a campaign would create (no side effects)."""
    _run(api.plan, campaign)


@app.command("setup")
def setup_cmd(campaign: CampaignArg, exist_ok: bool = False) -> None:
    """Create run/trial directories, decay files, metadata, and manifest."""
    _run(api.setup, campaign, exist_ok=exist_ok)


@app.command("submit")
def submit_cmd(
    campaign: CampaignArg,
    dry_run: bool = True,
    yes: bool = False,
    failed: bool = False,
    backend: Backend = "lsf",
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    quiet: bool = False,
) -> None:
    """Submit ready/failed jobs (dry-run by default)."""
    _run(
        api.submit,
        campaign,
        dry_run=dry_run,
        yes=yes,
        only_failed=failed,
        backend=backend,
        limit=limit,
        verbose=not quiet,
    )


@app.command("poll")
def poll_cmd(
    run_dir: Path | None = None,
    campaign: CampaignOpt = None,
    bjobs: bool = True,
) -> None:
    """Refresh job ledger and print aggregate status."""
    _run(
        lambda: api.poll(
            api.resolve_run_dir(run_dir, campaign), query_lsf=bjobs
        )
    )


@app.command("report")
def report_cmd(
    run_dir: Path | None = None,
    campaign: CampaignOpt = None,
    tail: Annotated[int, typer.Option(min=0)] = 20,
    bjobs: bool = True,
) -> None:
    """Print status plus failed-job details."""
    _run(
        lambda: api.report(
            api.resolve_run_dir(run_dir, campaign),
            log_tail_lines=tail,
            query_lsf=bjobs,
        )
    )


@app.command("export")
def export_cmd(
    run_dir: Path | None = None,
    campaign: CampaignOpt = None,
    out_dir: Path | None = None,
    tree: Annotated[list[str] | None, typer.Option("--tree")] = None,
    column: Annotated[
        list[str] | None,
        typer.Option(
            "--column",
            "-c",
            help=(
                "ROOT branch name or glob (repeatable or comma-separated);"
                " metadata/parameter columns are always included."
            ),
        ),
    ] = None,
    float32: bool = True,
    compression: ParquetCompression = "snappy",
    merge: bool = False,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    bjobs: bool = True,
) -> None:
    """Export recon ROOT trees to flat Parquet files with trial metadata."""
    _run(
        lambda: api.export(
            api.resolve_run_dir(run_dir, campaign),
            out_dir=out_dir,
            trees=tree,
            columns=column,
            float32=float32,
            compression=compression,
            merge=merge,
            allow_incomplete=allow_incomplete,
            overwrite=overwrite,
            query_lsf=bjobs,
        )
    )


gate_app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help=(
        "Restricted SSH forced-command gate for autonomous MC campaigns"
        " without shell or real-data access."
    ),
)
app.add_typer(gate_app, name="gate")


@gate_app.command("init")
def gate_init_cmd(
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    work_dir: Path = gate.DEFAULT_WORK_DIR,
    setup_script: Path | None = None,
    b2_release: str | None = None,
    b2_tools: Path | None = None,
    lsf_profile: Path | None = None,
    auto_lsf: Annotated[
        bool,
        typer.Option(
            "--auto-lsf/--no-lsf",
            help="Auto-detect LSF profile.lsf when --lsf-profile is omitted.",
        ),
    ] = True,
    max_jobs_per_split: Annotated[int, typer.Option(min=1)] = 500,
    max_active_jobs_total: Annotated[int, typer.Option(min=1)] = 500,
    max_events_per_split: Annotated[int, typer.Option(min=1)] = 3_000_000,
    max_campaigns: Annotated[int, typer.Option(min=1)] = 20,
    max_splits_per_campaign: Annotated[int, typer.Option(min=1)] = 20,
    max_disk_pct: Annotated[float, typer.Option(min=1.0, max=99.0)] = 80.0,
    max_retries: Annotated[int, typer.Option(min=0)] = 2,
    queue: Annotated[list[str] | None, typer.Option("--queue")] = None,
    overwrite: bool = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify/--no-verify",
            help="Run fast self-checks on dispatch.sh and lsf_profile.",
        ),
    ] = True,
) -> None:
    """Initialize a restricted AI gate directory and dispatch.sh wrapper."""
    _run(
        gate.gate_init,
        gate_dir=gate_dir,
        work_dir=work_dir,
        setup_script=setup_script,
        b2_release=b2_release,
        b2_tools=b2_tools,
        lsf_profile=lsf_profile,
        auto_lsf_profile=auto_lsf,
        max_jobs_per_split=max_jobs_per_split,
        max_active_jobs_total=max_active_jobs_total,
        max_events_per_split=max_events_per_split,
        max_campaigns=max_campaigns,
        max_splits_per_campaign=max_splits_per_campaign,
        max_disk_pct=max_disk_pct,
        max_retries=max_retries,
        allowed_queues=queue if queue else ["s", "l"],
        overwrite=overwrite,
        verify=verify,
    )


@gate_app.command("doctor")
def gate_doctor_cmd(
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    check_b2: Annotated[
        bool,
        typer.Option(
            "--check-b2/--no-check-b2",
            help="Test non-interactive basf2 environment loading (~25s).",
        ),
    ] = True,
    authorized_keys: Path | None = None,
) -> None:
    """Run read-only diagnostics on an initialized AI gate."""
    _run(
        gate_admin.gate_doctor,
        gate_dir=gate_dir,
        check_b2=check_b2,
        authorized_keys=authorized_keys,
    )


@gate_app.command("ssh-config")
def gate_ssh_config_cmd(
    user: Annotated[str, typer.Option("--user", help="Remote SSH username.")],
    host: Annotated[
        str, typer.Option("--host", help="Compute server hostname.")
    ],
    alias: str = "b2-ai",
    jump_host: str | None = None,
    jump_user: str | None = None,
    jump_alias: str | None = None,
    key: str | None = None,
    agent_sock: str = "~/.ssh/b2_ai_agent.sock",
    dispatch_path: str | None = None,
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    connect_timeout: Annotated[int, typer.Option(min=1)] = 10,
    agent_lifetime: str = "8h",
    raw: Annotated[
        bool,
        typer.Option(
            "--raw", help="Print copy-pasteable text instead of JSON."
        ),
    ] = False,
) -> None:
    """Print ready-to-paste SSH config, authorized_keys, and agent snippets."""
    try:
        payload = gate_admin.gate_ssh_config(
            user=user,
            host=host,
            alias=alias,
            jump_host=jump_host,
            jump_user=jump_user,
            jump_alias=jump_alias,
            key_path=key,
            agent_sock=agent_sock,
            dispatch_path=dispatch_path,
            gate_dir=gate_dir,
            connect_timeout=connect_timeout,
            agent_lifetime=agent_lifetime,
        )
    except _CLI_ERRORS as exc:
        _emit({"ok": False, "issues": format_error(exc)}, code=1)
    if raw:
        typer.echo(gate_admin.format_ssh_config_raw(payload), nl=False)
        raise typer.Exit(code=0)
    _emit(payload, code=0)


@gate_app.command("add-profile")
def gate_add_profile_cmd(
    name: str,
    sim: Annotated[Path, typer.Option("--sim", exists=True, dir_okay=False)],
    recon: Annotated[
        Path, typer.Option("--recon", exists=True, dir_okay=False)
    ],
    params_schema: Annotated[
        Path | None,
        typer.Option(
            "--params-schema",
            exists=True,
            dir_okay=False,
            help="Optional typed parameter schema YAML for this profile.",
        ),
    ] = None,
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    description: str = "",
    overwrite: bool = False,
) -> None:
    """Register a human-reviewed steering pair with pinned SHA-256 hashes."""
    _run(
        gate.gate_add_profile,
        gate_dir,
        name,
        sim,
        recon,
        params_schema=params_schema,
        description=description,
        overwrite=overwrite,
    )


@gate_app.command("diff-profile")
def gate_diff_profile_cmd(
    name: str,
    sim: Annotated[
        Path | None, typer.Option("--sim", exists=True, dir_okay=False)
    ] = None,
    recon: Annotated[
        Path | None, typer.Option("--recon", exists=True, dir_okay=False)
    ] = None,
    params_schema: Annotated[
        Path | None,
        typer.Option("--params-schema", exists=True, dir_okay=False),
    ] = None,
    description: str | None = None,
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    raw: Annotated[
        bool,
        typer.Option(
            "--raw", help="Print human-readable unified diff instead of JSON."
        ),
    ] = False,
) -> None:
    """Show a unified diff between proposed files and an installed profile."""
    try:
        payload = gate_admin.gate_diff_profile(
            gate_dir,
            name,
            sim=sim,
            recon=recon,
            params_schema=params_schema,
            description=description,
        )
    except _CLI_ERRORS as exc:
        _emit({"ok": False, "issues": format_error(exc)}, code=1)
    if raw:
        typer.echo(gate_admin.format_profile_diff_raw(payload), nl=False)
        raise typer.Exit(code=0)
    _emit(payload, code=0)


@gate_app.command("update-profile")
def gate_update_profile_cmd(
    name: str,
    sim: Annotated[
        Path | None, typer.Option("--sim", exists=True, dir_okay=False)
    ] = None,
    recon: Annotated[
        Path | None, typer.Option("--recon", exists=True, dir_okay=False)
    ] = None,
    params_schema: Annotated[
        Path | None,
        typer.Option("--params-schema", exists=True, dir_okay=False),
    ] = None,
    description: str | None = None,
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Write changes (default is dry-run diff preview only).",
        ),
    ] = False,
    raw: Annotated[
        bool,
        typer.Option(
            "--raw", help="Print human-readable unified diff instead of JSON."
        ),
    ] = False,
) -> None:
    """Preview (dry-run) or apply partial updates to an installed profile."""
    try:
        payload = gate_admin.gate_update_profile(
            gate_dir,
            name,
            sim=sim,
            recon=recon,
            params_schema=params_schema,
            description=description,
            apply=apply,
        )
    except _CLI_ERRORS as exc:
        _emit({"ok": False, "issues": format_error(exc)}, code=1)
    if raw:
        typer.echo(gate_admin.format_profile_diff_raw(payload), nl=False)
        raise typer.Exit(code=0)
    _emit(payload, code=0)


@gate_app.command("dispatch")
def gate_dispatch_cmd(
    gate_dir: Path = gate.DEFAULT_GATE_DIR,
    command: str | None = None,
) -> None:
    """Execute SSH_ORIGINAL_COMMAND under strict gate guardrails."""
    code, payload = gate.gate_dispatch(gate_dir, raw_command=command)
    if payload is not None:
        _emit(payload, code=code)
    raise typer.Exit(code=code)


remote_app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Retry-safe local client commands for a remote b2-run-sim SSH gate.",
)
app.add_typer(remote_app, name="remote")


def _make_client(
    host: str | None,
    wsl: bool,
    retries: int,
    timeout: int,
) -> GateClient:
    transport: client.Transport | None = "wsl" if wsl else None
    return GateClient(
        host=host,
        transport=transport,
        retries=retries,
        connect_timeout=timeout,
    )


HostOpt = Annotated[
    str | None,
    typer.Option(
        "--host",
        help="SSH host alias (defaults to B2_RUN_SIM_GATE_HOST).",
    ),
]
WslOpt = Annotated[
    bool,
    typer.Option("--wsl/--no-wsl", help="Invoke ssh via WSL (Windows)."),
]
RetriesOpt = Annotated[int, typer.Option("--retries", min=1)]
TimeoutOpt = Annotated[int, typer.Option("--timeout", min=1)]


@remote_app.command("info")
def remote_info_cmd(
    host: HostOpt = None,
    wsl: WslOpt = False,
    retries: RetriesOpt = 5,
    timeout: TimeoutOpt = 15,
) -> None:
    """Query remote gate profiles, parameter schemas, limits, and campaigns."""
    _run(lambda: _make_client(host, wsl, retries, timeout).info())


@remote_app.command("show-profile")
def remote_show_profile_cmd(
    profile: str,
    host: HostOpt = None,
    wsl: WslOpt = False,
    retries: RetriesOpt = 5,
    timeout: TimeoutOpt = 15,
) -> None:
    """Fetch read-only steering files and schema for a remote profile."""
    _run(
        lambda: _make_client(host, wsl, retries, timeout).show_profile(profile)
    )


@remote_app.command("status")
def remote_status_cmd(
    campaign: str,
    split: str,
    bjobs: bool = True,
    host: HostOpt = None,
    wsl: WslOpt = False,
    retries: RetriesOpt = 5,
    timeout: TimeoutOpt = 15,
) -> None:
    """Query status of a remote campaign split."""
    _run(
        lambda: _make_client(host, wsl, retries, timeout).status(
            campaign, split, query_lsf=bjobs
        )
    )


@remote_app.command("submit")
def remote_submit_cmd(
    campaign: str,
    split: str,
    dry_run: bool = False,
    failed: bool = False,
    verbose: bool = False,
    host: HostOpt = None,
    wsl: WslOpt = False,
    retries: RetriesOpt = 5,
    timeout: TimeoutOpt = 15,
) -> None:
    """Submit a remote campaign split (compact output by default)."""
    _run(
        lambda: _make_client(host, wsl, retries, timeout).submit(
            campaign,
            split,
            dry_run=dry_run,
            only_failed=failed,
            verbose=verbose,
        )
    )


@remote_app.command("fetch")
def remote_fetch_cmd(
    campaign: str,
    remote_rel: str,
    dest: Path,
    host: HostOpt = None,
    wsl: WslOpt = False,
    retries: RetriesOpt = 5,
    timeout: TimeoutOpt = 15,
) -> None:
    """Download an exported Parquet or JSON atomically from the remote gate."""
    def _do() -> dict:
        out = _make_client(host, wsl, retries, timeout).fetch(
            campaign, remote_rel, dest
        )
        return {
            "ok": True,
            "path": str(out),
            "bytes": out.stat().st_size,
        }

    _run(_do)


main = app

if __name__ == "__main__":
    app(prog_name="b2-run-sim")
