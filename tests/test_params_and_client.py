"""Tests for parameterized profiles, compact submit, diff-profile, and GateClient."""

from __future__ import annotations

import io
import json
import shlex
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from b2_run_sim import (
    GateClient,
    GateError,
    ProfileParamsSchema,
    gate_add_profile,
    gate_diff_profile,
    gate_dispatch,
    gate_doctor,
    gate_init,
    gate_update_profile,
)
from b2_run_sim.cli import app
from b2_run_sim.gate_admin import format_profile_diff_raw
from b2_run_sim.model import Campaign, RunPaths, Trial
from b2_run_sim.runner import write_wrapper

SAMPLE_DEC = "Decay B0\n1.0 K*0 mu+ mu- {a} {b};\nEnddecay\nEnd\n"

SAMPLE_SCHEMA = """
sim:
  detector_sim:
    type: bool
    default: false
    description: "Toggle full Geant4 simulation"
  lepton:
    type: enum
    choices: ["mu", "e", "any"]
    default: "mu"
  q2_min:
    type: float
    min: 0.0
    max: 25.0
    nullable: true
    default: null
  q2_vetoes:
    type: intervals
    min: 0.0
    max: 25.0
    max_items: 4
    default: []
  exp_number:
    type: int
    min: 0
    max: 10000
    default: 1003
recon:
  mode:
    type: enum
    choices: ["gen", "det"]
    default: "gen"
  tag:
    type: str
    pattern: "^[A-Za-z0-9_]+$"
    default: "std"
  extra_vars:
    type: str_list
    choices: ["R2", "cosTBTO", "cosTBz"]
    max_items: 4
    default: []
"""


def _write_steer(root: Path, name: str, body: str = "print('ok')\n") -> Path:
    p = root / name
    p.write_text(body, encoding="utf-8")
    return p


def _disp(
    gd: Path,
    cmd: str,
    stdin: bytes = b"",
) -> tuple[int, dict | None]:
    return gate_dispatch(
        gd,
        raw_command=cmd,
        stdin_stream=io.BytesIO(stdin),
        stdout_stream=io.BytesIO(),
        backend="local",
    )


def test_params_schema_validation_and_security_rejections(tmp_path: Path):
    sp = tmp_path / "params_schema.yaml"
    sp.write_text(SAMPLE_SCHEMA, encoding="utf-8")
    schema = ProfileParamsSchema.load(sp)

    # Defaults filled deterministically
    sim_d, rec_d = schema.validate_params({}, {})
    assert sim_d == {
        "detector_sim": False,
        "exp_number": 1003,
        "lepton": "mu",
        "q2_min": None,
        "q2_vetoes": [],
    }
    assert rec_d == {"extra_vars": [], "mode": "gen", "tag": "std"}

    # Valid overrides accepted
    sim_v, rec_v = schema.validate_params(
        {
            "detector_sim": True,
            "lepton": "e",
            "q2_min": 0.0008,
            "q2_vetoes": [[7.3, 11.0], [12.0, 14.2]],
        },
        {"mode": "det", "extra_vars": ["R2", "cosTBTO"]},
    )
    assert sim_v["detector_sim"] is True
    assert sim_v["q2_vetoes"] == [[7.3, 11.0], [12.0, 14.2]]
    assert rec_v["extra_vars"] == ["R2", "cosTBTO"]

    # Reject unknown keys, bad types, booleans-as-ints, NaN, out-of-range
    bad_sim_cases = [
        {"unknown_key": 1},
        {"detector_sim": 1},
        {"detector_sim": "true"},
        {"exp_number": True},
        {"exp_number": 999999},
        {"lepton": "tau"},
        {"q2_min": float("nan")},
        {"q2_min": -0.5},
        {"q2_vetoes": [[11.0, 8.0]]},
        {"q2_vetoes": [[0.0, 1.0]] * 5},
    ]
    for bad in bad_sim_cases:
        with pytest.raises(ValueError):
            schema.validate_params(bad, {})

    # Reject injection / path chars even if a permissive regex were written
    loose = ProfileParamsSchema.model_validate(
        {
            "recon": {
                "free": {
                    "type": "str",
                    "pattern": "^.+$",
                    "default": "safe",
                }
            }
        }
    )
    for evil in (
        "../etc/passwd",
        "/tmp/x",
        "a;id",
        "$(whoami)",
        "`id`",
        "a\nb",
        "a'b",
        'a"b',
    ):
        with pytest.raises(ValueError):
            loose.validate_params({}, {"free": evil})

    # Schema itself rejects unsafe specs (str without pattern, bad default)
    with pytest.raises(ValueError):
        ProfileParamsSchema.model_validate(
            {"sim": {"x": {"type": "str", "default": "ok"}}}
        )
    with pytest.raises(ValueError):
        ProfileParamsSchema.model_validate(
            {"sim": {"x": {"type": "int", "min": 0, "max": 5, "default": 9}}}
        )


def test_gate_parameterized_profile_end_to_end_and_compact_submit(
    tmp_path: Path,
):
    gd, wd = tmp_path / "gate", tmp_path / "work"
    src = tmp_path / "src"
    src.mkdir()
    sim_py = _write_steer(src, "sim.py")
    rec_py = _write_steer(src, "rec.py")
    schema_yaml = src / "schema.yaml"
    schema_yaml.write_text(SAMPLE_SCHEMA, encoding="utf-8")

    gate_init(gate_dir=gd, work_dir=wd, verify=False)
    add_res = gate_add_profile(
        gd,
        "btokstll",
        sim_py,
        rec_py,
        params_schema=schema_yaml,
        description="Universal parameterized profile",
    )
    assert add_res["ok"] and len(add_res["params_schema_sha256"]) == 64

    # Also install a legacy profile WITHOUT params_schema
    gate_add_profile(gd, "legacy", sim_py, rec_py, description="No schema")

    # info & show-profile expose schema metadata cleanly
    code, info = _disp(gd, "info")
    assert code == 0 and info is not None
    pd_uni = info["profile_details"]["btokstll"]
    assert pd_uni["params_schema"]["sim"]["lepton"]["choices"] == [
        "mu",
        "e",
        "any",
    ]
    assert info["profile_details"]["legacy"]["params_schema"] is None

    code, shown = _disp(gd, "show-profile btokstll")
    assert code == 0 and shown is not None
    assert shown["params_schema_sha256"] == add_res["params_schema_sha256"]

    # Doctor validates profile schemas
    doc = gate_doctor(gd, check_b2=False)
    prof_chk = next(c for c in doc["checks"] if c["name"] == "profiles")
    assert prof_chk["status"] == "pass"

    # Put dec
    assert _disp(gd, "put-dec demo", SAMPLE_DEC.encode())[0] == 0

    base_camp = {
        "total_num_events": 4,
        "num_trials": 2,
        "num_subtrials_per_trial": 2,
        "sampling_type": "random",
        "seed": 11,
        "parameter_bounds": {"a": [-1.0, 1.0], "b": [-1.0, 1.0]},
    }

    # Legacy profile MUST reject sim_params
    bad_legacy = {**base_camp, "sim_params": {"detector_sim": True}}
    code, res = _disp(
        gd, "put-campaign demo s_leg legacy", yaml.safe_dump(bad_legacy).encode()
    )
    assert code == 1 and res is not None

    # Parameterized profile rejects out-of-range value
    bad_param = {**base_camp, "sim_params": {"q2_min": 999.0}}
    code, _ = _disp(
        gd,
        "put-campaign demo s_bad btokstll",
        yaml.safe_dump(bad_param).encode(),
    )
    assert code == 1

    # Valid parameterized campaign succeeds, freezes steer_params.json
    good_camp = {
        **base_camp,
        "sim_params": {
            "detector_sim": True,
            "lepton": "e",
            "q2_min": 0.0008,
            "q2_vetoes": [[7.3, 11.0]],
        },
        "recon_params": {"mode": "det", "extra_vars": ["R2"]},
    }
    code, res = _disp(
        gd,
        "put-campaign demo s1 btokstll",
        yaml.safe_dump(good_camp).encode(),
    )
    assert code == 0 and res is not None

    code, res = _disp(gd, "setup demo s1")
    assert code == 0 and res is not None
    run_dir = wd / "demo" / "data" / "s1"
    sp_file = RunPaths(run_dir).steer_params
    assert sp_file.is_file()
    frozen_params = json.loads(sp_file.read_text(encoding="utf-8"))
    assert frozen_params["sim"]["detector_sim"] is True
    assert frozen_params["sim"]["lepton"] == "e"
    assert frozen_params["recon"]["extra_vars"] == ["R2"]

    # Wrapper script exports B2_RUN_SIM_PARAMS_JSON pointing to steer_params.json
    camp_obj = Campaign.from_run(run_dir)
    tr0 = Trial.load(run_dir / "0")
    wrapper = write_wrapper(
        RunPaths(run_dir).trial(0), camp_obj, tr0, tr0.jobs[0]
    )
    assert (
        f"B2_RUN_SIM_PARAMS_JSON={shlex.quote(str(sp_file))}"
        in wrapper.read_text("utf-8")
    )

    # Compact gate submit omits 'jobs' by default; --verbose includes it
    code, sub_compact = _disp(gd, "submit demo s1 --dry-run")
    assert code == 0 and sub_compact is not None
    assert "jobs" not in sub_compact
    assert sub_compact["planned_jobs"] == 4

    code, sub_verbose = _disp(gd, "submit demo s1 --dry-run --verbose")
    assert code == 0 and sub_verbose is not None
    assert len(sub_verbose["jobs"]) == 4

    # Tampering with steer_params.json after setup causes submit to fail closed
    sp_file.write_text('{"sim": {"lepton": "evil"}}\n', encoding="utf-8")
    code, tamper_res = _disp(gd, "submit demo s1 --dry-run")
    assert code == 1 and tamper_res is not None
    assert "steer_params.json" in tamper_res["issues"][0]


def test_gate_diff_and_update_profile(tmp_path: Path):
    gd, wd = tmp_path / "gate", tmp_path / "work"
    src = tmp_path / "src"
    src.mkdir()
    sim_v1 = _write_steer(src, "sim_v1.py", "x = 1\ny = 2\n")
    rec_v1 = _write_steer(src, "rec_v1.py", "r = 1\n")
    sim_v2 = _write_steer(src, "sim_v2.py", "x = 1\ny = 3\nz = 4\n")
    schema_v1 = src / "schema_v1.yaml"
    schema_v1.write_text(SAMPLE_SCHEMA, encoding="utf-8")

    gate_init(gate_dir=gd, work_dir=wd, verify=False)
    gate_add_profile(gd, "p1", sim_v1, rec_v1, description="v1")

    # Dry-run diff-profile & update-profile do not modify installed files
    diff = gate_diff_profile(gd, "p1", sim=sim_v2, params_schema=schema_v1)
    assert diff["ok"] and diff["changed"] is True
    assert diff["files"]["sim"]["lines_added"] == 2
    assert diff["files"]["sim"]["lines_removed"] == 1
    assert "-y = 2" in diff["files"]["sim"]["diff"]
    assert "+y = 3" in diff["files"]["sim"]["diff"]
    raw_txt = format_profile_diff_raw(diff)
    assert "CHANGED (dry-run)" in raw_txt and "+y = 3" in raw_txt

    dry = gate_update_profile(gd, "p1", sim=sim_v2, apply=False)
    assert dry["applied"] is False
    assert (gd / "profiles" / "p1" / "steer_sim.py").read_text("utf-8") == (
        "x = 1\ny = 2\n"
    )

    # Apply updates sim + adds params_schema while preserving unchanged recon
    applied = gate_update_profile(
        gd, "p1", sim=sim_v2, params_schema=schema_v1, apply=True
    )
    assert applied["applied"] is True
    assert (gd / "profiles" / "p1" / "steer_sim.py").read_text("utf-8") == (
        "x = 1\ny = 3\nz = 4\n"
    )
    assert (gd / "profiles" / "p1" / "steer_recon.py").read_text("utf-8") == (
        "r = 1\n"
    )
    assert (gd / "profiles" / "p1" / "params_schema.yaml").is_file()

    # CLI smoke test for diff-profile --raw
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "gate",
            "diff-profile",
            "p1",
            "--gate-dir",
            str(gd),
            "--sim",
            str(sim_v2),
            "--raw",
        ],
    )
    assert cli_res.exit_code == 0
    assert "NO CHANGES" in cli_res.output


def test_gate_client_retries_errors_and_end_to_end_mock(tmp_path: Path):
    gd, wd = tmp_path / "gate", tmp_path / "work"
    src = tmp_path / "src"
    src.mkdir()
    sim_py = _write_steer(src, "sim.py")
    rec_py = _write_steer(src, "rec.py")
    gate_init(gate_dir=gd, work_dir=wd, verify=False)
    gate_add_profile(gd, "p1", sim_py, rec_py, description="mock")

    # 1. Transient SSH 255 retry + backoff, no retry on rc=1
    calls: list[list[str]] = []
    sleeps: list[float] = []
    flaky_count = {"n": 0}

    def flaky_runner(argv: list[str], stdin_bytes: bytes | None):
        calls.append(argv)
        cmd = argv[-1]
        if cmd == "info" and flaky_count["n"] < 2:
            flaky_count["n"] += 1
            return 255, b"", b"banner timeout"
        out_buf = io.BytesIO()
        rc, payload = gate_dispatch(
            gd,
            raw_command=cmd,
            stdin_stream=io.BytesIO(stdin_bytes or b""),
            stdout_stream=out_buf,
            backend="local",
        )
        if payload is not None:
            return rc, json.dumps(payload).encode("utf-8"), b""
        return rc, out_buf.getvalue(), b""

    cli = GateClient(
        "kekcc-ai",
        transport="wsl",
        retries=4,
        retry_backoff=1.5,
        runner=flaky_runner,
        sleep_fn=sleeps.append,
    )
    info = cli.info()
    assert info["profiles"] == ["p1"]
    assert sleeps == [1.5, 3.0]
    assert calls[0][:2] == ["wsl", "ssh"]
    assert "-n" in calls[0]

    # Non-255 error (disallowed verb) fails immediately without retry
    n_before = len(calls)
    with pytest.raises(GateError) as exc_info:
        cli.call_json("bash -c id")
    assert len(calls) == n_before + 1
    assert exc_info.value.returncode == 1
    assert any("Disallowed verb" in m for m in exc_info.value.issues)

    # Full workflow through GateClient (put_dec -> put_campaign -> setup -> fetch)
    assert cli.put_dec("demo", SAMPLE_DEC)["ok"]
    assert "-n" not in calls[-1]  # stdin present -> no -n
    put_res = cli.put_campaign(
        "demo",
        "s1",
        "p1",
        {
            "total_num_events": 2,
            "num_trials": 1,
            "num_subtrials_per_trial": 2,
            "sampling_type": "random",
            "seed": 7,
            "parameter_bounds": {"a": [-1.0, 1.0], "b": [-1.0, 1.0]},
        },
    )
    assert put_res["ok"]
    assert cli.setup("demo", "s1")["ok"]
    sub = cli.submit("demo", "s1", dry_run=True)
    assert sub["planned_jobs"] == 2 and "jobs" not in sub

    # Atomic binary fetch
    exp_dir = wd / "demo" / "exports" / "s1"
    exp_dir.mkdir(parents=True)
    (exp_dir / "meta.json").write_text('{"n": 42}\n', encoding="utf-8")
    dl = cli.fetch("demo", "s1/meta.json", tmp_path / "dl" / "meta.json")
    assert dl.read_text(encoding="utf-8") == '{"n": 42}\n'

    # Clean works via client
    assert cli.clean("demo", "s1")["ok"]
