from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from b2_run_sim import GateConfig, gate_add_profile, gate_dispatch, gate_init
from b2_run_sim.cli import app
from b2_run_sim.model import Trial

SAMPLE_DEC = """\
Decay MyB0
1.000 MyK*0 mu+ mu- BTOSLLNPR 0 0 {dC_7} 0 1 {dC_9} 0 2 0 0;
Enddecay
End
"""

SAMPLE_YAML = """\
total_num_events: 20
num_trials: 2
num_subtrials_per_trial: 2
sampling_type: random
seed: 42
queue: s
parameter_bounds:
  dC_7: [-0.1, 0.1]
  dC_9: [-1.0, 1.0]
"""


def _make_gate(tmp_path: Path, **init_kwargs) -> tuple[Path, Path]:
    gd, wd = tmp_path / "b2_ai_gate", tmp_path / "ai_work"
    sim, rec = tmp_path / "sim.py", tmp_path / "recon.py"
    sim.write_text("# sim\n", encoding="utf-8")
    rec.write_text("# recon\n", encoding="utf-8")

    res = gate_init(gate_dir=gd, work_dir=wd, **init_kwargs)
    assert res["ok"] and (gd / "dispatch.sh").is_file()
    assert 'command="' in res["authorized_keys_prefix"]
    assert gate_add_profile(gd, "det_mu", sim, rec, description="mu")["ok"]
    return gd, wd


def _disp(gd: Path, cmd: str, data: str | None = None, out=None):
    in_s = io.BytesIO(data.encode()) if data is not None else None
    return gate_dispatch(gd, cmd, stdin_stream=in_s, stdout_stream=out)


def test_init_rejects_overlapping_dirs(tmp_path: Path):
    gd = tmp_path / "gate"
    with pytest.raises(ValueError, match="must not overlap"):
        gate_init(gate_dir=gd, work_dir=gd / "work")
    with pytest.raises(ValueError, match="must not overlap"):
        gate_init(gate_dir=gd / "sub", work_dir=gd)


def test_steering_outside_profiles_rejected(tmp_path: Path):
    gd, wd = _make_gate(tmp_path)
    assert _disp(gd, "put-dec c1", SAMPLE_DEC)[0] == 0
    assert _disp(gd, "put-campaign c1 train det_mu", SAMPLE_YAML)[0] == 0

    # If campaign YAML ever pointed to an unapproved script, setup must fail
    evil = tmp_path / "evil.py"
    evil.write_text("# evil\n", encoding="utf-8")
    cyaml = wd / "c1" / "campaign_train.yaml"
    data = yaml.safe_load(cyaml.read_text("utf-8"))
    data["sim_steer"] = str(evil)
    cyaml.write_text(yaml.safe_dump(data), encoding="utf-8")

    code, res = _disp(gd, "setup c1 train")
    assert code == 1 and res is not None
    assert "outside approved profiles" in res["issues"][0]


def test_security_blocks_escapes_and_forbidden_keys(tmp_path: Path):
    gd, wd = _make_gate(tmp_path)

    for bad in ("../esc", "a/b", ".dot", "BAD", "x;ls"):
        assert _disp(gd, f"put-dec {bad}", SAMPLE_DEC)[0] == 1

    bad_dec = "Decay B0\n# /restricted/data/real.root\nEnd\n"
    assert _disp(gd, "put-dec c1", bad_dec)[0] == 1
    assert _disp(gd, "put-dec c1", SAMPLE_DEC)[0] == 0

    for k, v in (
        ("sim_steer", "/tmp/evil.py"),
        ("recon_steer", "/tmp/evil.py"),
        ("parent_dir", "/tmp/outside"),
        ("template_dec", "/etc/passwd"),
        ("keep_sim", True),
    ):
        body = yaml.safe_dump({**yaml.safe_load(SAMPLE_YAML), k: v})
        code, res = _disp(gd, "put-campaign c1 train det_mu", body)
        assert code == 1 and res is not None
        assert "Disallowed YAML keys" in res["issues"][0]

    assert _disp(gd, "bash -c 'ls /'")[0] == 1

    exp = wd / "c1" / "exports"
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "bad.py").write_text("x=1\n", encoding="utf-8")
    buf = io.BytesIO()
    assert _disp(gd, "fetch c1 ../dec.dec", out=buf)[0] == 1
    assert _disp(gd, "fetch c1 bad.py", out=buf)[0] == 1
    assert buf.getvalue() == b""


def test_guardrails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gd, _ = _make_gate(
        tmp_path,
        max_jobs_per_split=4,
        max_events_per_split=100,
        max_disk_pct=80.0,
        allowed_queues=["s"],
    )
    _disp(gd, "put-dec c1", SAMPLE_DEC)

    for override in (
        {"queue": "l"},
        {"total_num_events": 400},
        {"num_trials": 3, "num_subtrials_per_trial": 2, "total_num_events": 60},
    ):
        body = yaml.safe_dump({**yaml.safe_load(SAMPLE_YAML), **override})
        assert _disp(gd, "put-campaign c1 train det_mu", body)[0] == 1

    assert _disp(gd, "put-campaign c1 train det_mu", SAMPLE_YAML)[0] == 0
    assert _disp(gd, "setup c1 train")[0] == 0

    monkeypatch.setattr("b2_run_sim.gate._disk_pct", lambda _: 90.0)
    code, res = _disp(gd, "submit c1 train")
    assert code == 1 and res is not None and "Disk" in res["issues"][0]


def test_end_to_end_workflow_and_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gd, wd = _make_gate(tmp_path)

    assert _disp(gd, "put-dec demo", SAMPLE_DEC)[0] == 0
    code, res = _disp(gd, "put-campaign demo train det_mu", SAMPLE_YAML)
    assert code == 0 and res is not None and res["plan"]["jobs_total"] == 4
    assert _disp(gd, "setup demo train")[0] == 0

    code, res = _disp(gd, "submit demo train --dry-run")
    assert code == 0 and res is not None and res["planned_jobs"] == 4

    code, res = _disp(gd, "status demo train --no-bjobs")
    assert code == 0 and res is not None
    assert res["status"]["jobs"]["ready"] == 4

    t0 = wd / "demo" / "data" / "train" / "0"
    trial = Trial.load(t0)
    trial.jobs[0].state, trial.jobs[0].job_id = "running", "123456"
    trial.save(t0)

    monkeypatch.setattr("b2_run_sim.runner.query_lsf", lambda _: {"123456": "RUN"})
    monkeypatch.setattr("b2_run_sim.gate.query_lsf", lambda _: {"123456": "RUN"})
    assert _disp(gd, "clean demo train")[0] == 1

    killed: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        killed.append(list(cmd))

        class _P:
            returncode = 0

        return _P()

    monkeypatch.setattr("b2_run_sim.gate.run", fake_run)
    code, res = _disp(gd, "cancel demo train")
    assert code == 0 and res == {"ok": True, "killed_job_ids": ["123456"]}
    assert killed == [["bkill", "123456"]]

    exp = wd / "demo" / "exports" / "train" / "det.parquet"
    exp.parent.mkdir(parents=True, exist_ok=True)
    raw = b"PAR1\x00test-bytesPAR1"
    exp.write_bytes(raw)

    code, info = _disp(gd, "info")
    assert code == 0 and info is not None
    assert info["campaigns"]["demo"]["exports"] == [
        {"path": "train/det.parquet", "bytes": len(raw)}
    ]

    buf = io.BytesIO()
    code, res = _disp(gd, "fetch demo train/det.parquet", out=buf)
    assert code == 0 and res is None and buf.getvalue() == raw

    monkeypatch.setattr("b2_run_sim.gate.query_lsf", lambda _: {})
    assert _disp(gd, "clean demo train")[0] == 0
    assert not (wd / "demo" / "data" / "train").exists()

    log_path = Path(GateConfig.load(gd).gate_dir) / "audit.log"
    lines = log_path.read_text("utf-8").splitlines()
    assert len(lines) >= 8 and all("verb" in json.loads(ln) for ln in lines)


def test_cli_smoke(tmp_path: Path):
    runner = CliRunner()
    gd, wd = tmp_path / "gate", tmp_path / "work"
    sim, rec = tmp_path / "sim.py", tmp_path / "recon.py"
    sim.write_text("# sim\n", encoding="utf-8")
    rec.write_text("# recon\n", encoding="utf-8")

    r1 = runner.invoke(
        app, ["gate", "init", "--gate-dir", str(gd), "--work-dir", str(wd)]
    )
    assert r1.exit_code == 0 and json.loads(r1.output)["ok"]
    r2 = runner.invoke(
        app,
        [
            "gate",
            "add-profile",
            "p1",
            "--gate-dir",
            str(gd),
            "--sim",
            str(sim),
            "--recon",
            str(rec),
        ],
    )
    assert r2.exit_code == 0 and json.loads(r2.output)["profile"] == "p1"
    r3 = runner.invoke(
        app, ["gate", "dispatch", "--gate-dir", str(gd), "--command", "info"]
    )
    assert r3.exit_code == 0 and "p1" in json.loads(r3.output)["profiles"]
