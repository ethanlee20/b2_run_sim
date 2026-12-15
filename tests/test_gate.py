from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from b2_run_sim import (
    GateConfig,
    gate_add_profile,
    gate_dispatch,
    gate_doctor,
    gate_init,
    gate_ssh_config,
)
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

    b2_tools = tmp_path / "b2setup"
    b2_tools.write_text("# stub\n", encoding="utf-8")
    r4 = runner.invoke(
        app,
        [
            "gate",
            "init",
            "--gate-dir",
            str(gd),
            "--work-dir",
            str(wd),
            "--b2-release",
            "release-11-00-01",
            "--b2-tools",
            str(b2_tools),
            "--no-lsf",
            "--overwrite",
        ],
    )
    assert r4.exit_code == 0
    out4 = json.loads(r4.output)
    assert out4["b2_release"] == "release-11-00-01" and out4["lsf_profile"] is None


def test_init_env_options_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gd, wd = tmp_path / "gate", tmp_path / "work"
    b2_tools = tmp_path / "b2setup"
    lsf_prof = tmp_path / "profile.lsf"
    setup_sh = tmp_path / "setup.bash"
    for p in (b2_tools, lsf_prof, setup_sh):
        p.write_text("# stub\n", encoding="utf-8")

    # Reject conflicting / invalid options
    with pytest.raises(ValueError, match="at most one"):
        gate_init(
            gate_dir=gd,
            work_dir=wd,
            setup_script=setup_sh,
            b2_release="release-11-00-01",
            b2_tools=b2_tools,
        )
    with pytest.raises(ValueError, match="requires b2_release"):
        gate_init(gate_dir=gd, work_dir=wd, b2_tools=b2_tools)
    for bad_rel in ("rel;id", "bad release", "../rel"):
        with pytest.raises(ValueError, match="Invalid b2_release"):
            gate_init(
                gate_dir=gd,
                work_dir=wd,
                b2_release=bad_rel,
                b2_tools=b2_tools,
            )
    with pytest.raises(FileNotFoundError, match="b2setup not found"):
        gate_init(
            gate_dir=gd,
            work_dir=wd,
            b2_release="release-11-00-01",
            b2_tools=tmp_path / "missing_b2setup",
        )
    with pytest.raises(FileNotFoundError, match="lsf_profile not found"):
        gate_init(
            gate_dir=gd,
            work_dir=wd,
            lsf_profile=tmp_path / "missing_lsf",
        )

    # Auto-detection of LSF profile + official b2_release
    monkeypatch.setattr(
        "b2_run_sim.gate._detect_lsf_profile", lambda: str(lsf_prof)
    )
    res = gate_init(
        gate_dir=gd,
        work_dir=wd,
        b2_release="release-11-00-01",
        b2_tools=b2_tools,
    )
    assert res["ok"]
    assert res["lsf_profile"] == str(lsf_prof)
    assert res["b2_release"] == "release-11-00-01"
    assert res["setup_script"] is None
    assert "no-user-rc" in res["authorized_keys_prefix"]

    cfg = GateConfig.load(gd)
    assert cfg.b2_release == "release-11-00-01"
    assert cfg.b2_tools == str(b2_tools.resolve())
    assert cfg.lsf_profile == str(lsf_prof)

    # Disabling auto-detection leaves lsf_profile as None
    res2 = gate_init(
        gate_dir=gd,
        work_dir=wd,
        auto_lsf_profile=False,
        overwrite=True,
    )
    assert res2["lsf_profile"] is None

    # Legacy gate.yaml without the new optional fields still loads cleanly
    legacy = {
        "gate_dir": str(gd),
        "work_dir": str(wd),
        "setup_script": None,
        "max_jobs_per_split": 100,
    }
    (gd / "gate.yaml").write_text(yaml.safe_dump(legacy), encoding="utf-8")
    loaded = GateConfig.load(gd)
    assert loaded.b2_release is None and loaded.lsf_profile is None


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="POSIX bash test for dispatch.sh",
)
def test_dispatch_sh_three_tier_env_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    true_bin = shutil.which("true")
    assert true_bin is not None
    monkeypatch.setattr("b2_run_sim.gate.sys.executable", true_bin)

    trace = tmp_path / "trace.log"
    lsf_prof = tmp_path / "profile.lsf"
    b2_tools = tmp_path / "b2setup"
    custom_setup = tmp_path / "setup.bash"
    lsf_prof.write_text(f'echo "lsf" >> "{trace}"\n', encoding="utf-8")
    b2_tools.write_text(f'echo "b2:$1" >> "{trace}"\n', encoding="utf-8")
    custom_setup.write_text(f'echo "custom" >> "{trace}"\n', encoding="utf-8")

    gd, wd = tmp_path / "gate", tmp_path / "work"
    gate_init(
        gate_dir=gd,
        work_dir=wd,
        b2_release="release-11-00-01",
        b2_tools=b2_tools,
        lsf_profile=lsf_prof,
        verify=False,
    )
    dispatch = gd / "dispatch.sh"

    def run_cmd(raw: str) -> list[str]:
        trace.unlink(missing_ok=True)
        env = {**os.environ, "SSH_ORIGINAL_COMMAND": raw}
        proc = subprocess.run(
            ["bash", str(dispatch)], env=env, capture_output=True, check=False
        )
        assert proc.returncode == 0
        return (
            trace.read_text("utf-8").splitlines() if trace.is_file() else []
        )

    # Tier 1: pure Python + blocked/unknown verbs load neither LSF nor basf2
    for cmd in (
        "",
        "info",
        "show-profile det_mu",
        "put-dec c1",
        "put-campaign c1 s p",
        "setup c1 s",
        "fetch c1 s/det.parquet",
        "bash -c id",
    ):
        assert run_cmd(cmd) == [], f"Unexpected env load for {cmd!r}"

    # Tier 2: LSF control/query + submit --dry-run load LSF only
    for cmd in (
        "status c1 s",
        "cancel c1 s",
        "export c1 s --merge",
        "clean c1 s",
        "submit c1 s --dry-run",
        "  submit c1 s --dry-run",
    ):
        assert run_cmd(cmd) == ["lsf"], f"Unexpected env load for {cmd!r}"

    # Tier 3: real submit loads LSF + b2setup (including campaign containing --dry-run)
    for cmd in (
        "submit c1 s",
        "submit c1 s --failed",
        "submit my--dry-run s",
    ):
        assert run_cmd(cmd) == [
            "lsf",
            "b2:release-11-00-01",
        ], f"Unexpected env load for {cmd!r}"

    # Custom --setup-script works identically on Tier 2 vs Tier 3
    gate_init(
        gate_dir=gd,
        work_dir=wd,
        setup_script=custom_setup,
        lsf_profile=lsf_prof,
        overwrite=True,
        verify=False,
    )
    assert run_cmd("status c1 s") == ["lsf"]
    assert run_cmd("submit c1 s") == ["lsf", "custom"]


def test_enriched_info_and_show_profile(tmp_path: Path):
    b2_tools = tmp_path / "b2setup"
    b2_tools.write_text("# stub\n", encoding="utf-8")
    gd, _ = _make_gate(
        tmp_path,
        b2_release="release-11-00-01",
        b2_tools=b2_tools,
        auto_lsf_profile=False,
        max_jobs_per_split=42,
        max_events_per_split=10_000,
        max_disk_pct=75.0,
        max_retries=1,
        allowed_queues=["s"],
    )

    code, info = _disp(gd, "info")
    assert code == 0 and info is not None
    assert info["b2_release"] == "release-11-00-01"
    assert info["profiles"] == ["det_mu"]
    assert info["profile_details"]["det_mu"]["description"] == "mu"
    assert len(info["profile_details"]["det_mu"]["sim_sha256"]) == 64
    assert len(info["profile_details"]["det_mu"]["recon_sha256"]) == 64
    assert info["limits"] == {
        "allowed_queues": ["s"],
        "max_jobs_per_split": 42,
        "max_events_per_split": 10_000,
        "max_disk_pct": 75.0,
        "max_retries": 1,
    }
    # Raw server paths stay hidden from AI info output
    for hidden in ("gate_dir", "work_dir", "setup_script", "lsf_profile"):
        assert hidden not in info

    # Extra args on info are rejected
    assert _disp(gd, "info extra")[0] == 1

    # show-profile returns exact steering scripts and hashes
    code, prof = _disp(gd, "show-profile det_mu")
    assert code == 0 and prof is not None
    assert prof["profile"] == "det_mu"
    assert prof["description"] == "mu"
    assert prof["steer_sim"] == "# sim\n"
    assert prof["steer_recon"] == "# recon\n"
    assert prof["sim_sha256"] == info["profile_details"]["det_mu"]["sim_sha256"]
    assert (
        prof["recon_sha256"]
        == info["profile_details"]["det_mu"]["recon_sha256"]
    )

    # Reject missing, traversal, or extra args on show-profile
    for bad in (
        "show-profile",
        "show-profile det_mu extra",
        "show-profile missing",
        "show-profile ../gate.yaml",
        "show-profile ../audit.log",
    ):
        assert _disp(gd, bad)[0] == 1


def test_gate_doctor_and_init_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Uninitialized dir fails config check cleanly
    missing = gate_doctor(tmp_path / "nope")
    assert not missing["ok"] and missing["checks"][0]["name"] == "config"
    assert missing["checks"][0]["status"] == "fail"

    gd, wd = tmp_path / "gate", tmp_path / "work"
    res = gate_init(
        gate_dir=gd, work_dir=wd, auto_lsf_profile=False, verify=True
    )
    assert res["ok"] and isinstance(res["verification"], list)
    dispatch_sh = Path(res["dispatch_script"])
    ak = tmp_path / "authorized_keys"

    def by_name(report: dict) -> dict[str, dict[str, str]]:
        return {c["name"]: c for c in report["checks"]}

    # No profiles and missing authorized_keys -> warnings, not failures
    doc0 = gate_doctor(gd, check_b2=False, authorized_keys=ak)
    assert doc0["ok"]
    c0 = by_name(doc0)
    assert c0["profiles"]["status"] == "warn"
    assert c0["authorized_keys"]["status"] == "warn"

    # Register a profile + test authorized_keys parsing variants
    sim, rec = tmp_path / "sim.py", tmp_path / "recon.py"
    sim.write_text("# sim\n", encoding="utf-8")
    rec.write_text("# rec\n", encoding="utf-8")
    gate_add_profile(gd, "det_mu", sim, rec, description="mu")

    # Missing no-user-rc -> warn
    ak.write_text(
        f'command="{dispatch_sh}",no-port-forwarding,no-X11-forwarding,'
        "no-agent-forwarding,no-pty ssh-ed25519 AAAAC3Nza test\n",
        encoding="utf-8",
    )
    c1 = by_name(gate_doctor(gd, check_b2=False, authorized_keys=ak))
    assert c1["profiles"]["status"] == "pass"
    assert c1["authorized_keys"]["status"] == "warn"
    assert "no-user-rc" in c1["authorized_keys"]["detail"]

    # Full prefix from gate_init -> pass
    ak.write_text(
        f"{res['authorized_keys_prefix']} ssh-ed25519 AAAAC3Nza test\n",
        encoding="utf-8",
    )
    c2 = by_name(gate_doctor(gd, check_b2=False, authorized_keys=ak))
    assert c2["authorized_keys"]["status"] == "pass"

    # OpenSSH `restrict` shorthand -> pass; re-enabling port-forwarding -> warn
    ak.write_text(
        f'restrict,command="{dispatch_sh}" ssh-ed25519 AAAAC3Nza test\n',
        encoding="utf-8",
    )
    assert (
        by_name(gate_doctor(gd, check_b2=False, authorized_keys=ak))[
            "authorized_keys"
        ]["status"]
        == "pass"
    )
    ak.write_text(
        f'restrict,port-forwarding,command="{dispatch_sh}" '
        "ssh-ed25519 AAAAC3Nza test\n",
        encoding="utf-8",
    )
    c3 = by_name(gate_doctor(gd, check_b2=False, authorized_keys=ak))
    assert c3["authorized_keys"]["status"] == "warn"
    assert "port-forwarding" in c3["authorized_keys"]["detail"]

    # CLI gate doctor exits 0 on pass and 1 on disk failure
    runner = CliRunner()
    r_ok = runner.invoke(
        app,
        [
            "gate",
            "doctor",
            "--gate-dir",
            str(gd),
            "--no-check-b2",
            "--authorized-keys",
            str(ak),
        ],
    )
    assert r_ok.exit_code == 0 and json.loads(r_ok.output)["ok"]

    monkeypatch.setattr("b2_run_sim.gate_admin._disk_pct", lambda _: 95.0)
    r_fail = runner.invoke(
        app,
        [
            "gate",
            "doctor",
            "--gate-dir",
            str(gd),
            "--no-check-b2",
            "--authorized-keys",
            str(ak),
        ],
    )
    assert r_fail.exit_code == 1
    assert not json.loads(r_fail.output)["ok"]

    # gate_init(verify=True) surfaces core verification failure loudly
    monkeypatch.setattr(
        "b2_run_sim.gate_admin._check_dispatch_allow",
        lambda _: {
            "name": "dispatch_allow",
            "status": "fail",
            "detail": "broken python",
        },
    )
    with pytest.raises(RuntimeError, match="broken python"):
        gate_init(
            gate_dir=gd,
            work_dir=wd,
            auto_lsf_profile=False,
            overwrite=True,
            verify=True,
        )


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="POSIX bash test for gate_doctor",
)
def test_gate_doctor_posix_end_to_end(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("bsub", "bjobs", "bkill", "basf2"):
        p = bin_dir / tool
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    lsf_prof = tmp_path / "profile.lsf"
    lsf_prof.write_text(
        f'export LSF_ENVDIR="{tmp_path}"\nexport PATH="{bin_dir}:$PATH"\n',
        encoding="utf-8",
    )
    b2_tools = tmp_path / "b2setup"
    b2_tools.write_text(f'export PATH="{bin_dir}:$PATH"\n', encoding="utf-8")

    gd, wd = tmp_path / "gate", tmp_path / "work"
    res = gate_init(
        gate_dir=gd,
        work_dir=wd,
        b2_release="release-11-00-01",
        b2_tools=b2_tools,
        lsf_profile=lsf_prof,
        verify=True,
    )
    assert res["ok"]
    assert all(c["status"] == "pass" for c in res["verification"])

    sim, rec = tmp_path / "sim.py", tmp_path / "recon.py"
    sim.write_text("# sim\n", encoding="utf-8")
    rec.write_text("# rec\n", encoding="utf-8")
    gate_add_profile(gd, "det_mu", sim, rec, description="mu")

    ak = tmp_path / "authorized_keys"
    ak.write_text(
        f"{res['authorized_keys_prefix']} ssh-ed25519 AAAAC3Nza test\n",
        encoding="utf-8",
    )
    doc = gate_doctor(gd, check_b2=True, authorized_keys=ak)
    assert doc["ok"]
    checks = {c["name"]: c["status"] for c in doc["checks"]}
    for name in (
        "config",
        "permissions",
        "disk",
        "profiles",
        "dispatch_allow",
        "dispatch_deny",
        "lsf_env",
        "basf2_env",
        "authorized_keys",
    ):
        assert checks[name] == "pass", f"{name} -> {checks[name]}"

    # Broken LSF profile (missing LSF_ENVDIR) fails verification loudly
    bad_lsf = tmp_path / "bad_lsf"
    bad_lsf.write_text("unset LSF_ENVDIR\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LSF_ENVDIR"):
        gate_init(
            gate_dir=gd,
            work_dir=wd,
            lsf_profile=bad_lsf,
            overwrite=True,
            verify=True,
        )


def test_gate_ssh_config_json_raw_and_validation(tmp_path: Path):
    gd, wd = tmp_path / "gate", tmp_path / "work"
    gate_init(gate_dir=gd, work_dir=wd, auto_lsf_profile=False, verify=False)

    # With jump host + auto-detected dispatch.sh from gate_dir
    out = gate_ssh_config(
        user="elee20",
        host="login.cc.kek.jp",
        jump_host="sshcc1.kek.jp",
        alias="kekcc-ai",
        key_path="~/.ssh/id_kekcc_ai",
        gate_dir=gd,
    )
    assert out["ok"] and out["jump_alias"] == "kekcc-ai-jump"
    assert "ProxyJump kekcc-ai-jump" in out["ssh_config"]
    assert "IdentityAgent ~/.ssh/b2_ai_agent.sock" in out["ssh_config"]
    assert "ConnectTimeout 10" in out["ssh_config"]
    assert "GSSAPIAuthentication no" in out["ssh_config"]
    assert (
        out["jump_authorized_keys_prefix"]
        == 'restrict,port-forwarding,permitopen="login.cc.kek.jp:22",'
        'command="/bin/false"'
    )
    assert str((gd / "dispatch.sh").resolve()) in out[
        "target_authorized_keys_prefix"
    ]
    assert "no-user-rc" in out["target_authorized_keys_prefix"]
    assert "ssh-keygen -t ed25519" in out["commands"]["keygen"]
    assert "ssh-add -t 8h" in out["commands"]["unlock"]
    assert "ssh-add -D" in out["commands"]["revoke"]

    # Single-hop (no jump host) omits ProxyJump and jump prefix
    single = gate_ssh_config(
        user="alice", host="compute.example.org", gate_dir=tmp_path / "none"
    )
    assert single["jump_alias"] is None
    assert single["jump_authorized_keys_prefix"] is None
    assert "ProxyJump" not in single["ssh_config"]

    # Rejects newlines / whitespace / quotes
    for bad_kwargs in (
        {"user": "a b", "host": "h"},
        {"user": "u", "host": "h\nEvil yes"},
        {"user": "u", "host": "h", "dispatch_path": '/a/"b'},
    ):
        with pytest.raises(ValueError):
            gate_ssh_config(**bad_kwargs)

    # CLI returns JSON by default and copy-pasteable text with --raw
    runner = CliRunner()
    r_json = runner.invoke(
        app,
        [
            "gate",
            "ssh-config",
            "--user",
            "elee20",
            "--host",
            "login.cc.kek.jp",
            "--jump-host",
            "sshcc1.kek.jp",
            "--gate-dir",
            str(gd),
        ],
    )
    assert r_json.exit_code == 0 and json.loads(r_json.output)["ok"]

    r_raw = runner.invoke(
        app,
        [
            "gate",
            "ssh-config",
            "--user",
            "elee20",
            "--host",
            "login.cc.kek.jp",
            "--jump-host",
            "sshcc1.kek.jp",
            "--gate-dir",
            str(gd),
            "--raw",
        ],
    )
    assert r_raw.exit_code == 0
    assert "# 1. Create dedicated SSH key" in r_raw.output
    assert "Host b2-ai-jump" in r_raw.output
    assert "permitopen=\"login.cc.kek.jp:22\"" in r_raw.output
