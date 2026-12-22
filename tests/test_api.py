from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from b2_run_sim import (
    Campaign,
    CCDSampling,
    Interval,
    Trial,
    TrialPaths,
    derive_job_seed,
    derive_param_seed,
    export,
    plan,
    setup,
    status,
    submit,
    validate,
)
from b2_run_sim.cli import app
from b2_run_sim.model import format_decay
from b2_run_sim.runner import refresh_run, write_wrapper


def write_campaign(root: Path, overrides: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "steer_sim.py").write_text("print('sim')\n", encoding="utf-8")
    (root / "steer_recon.py").write_text("print('recon')\n", encoding="utf-8")
    (root / "dec.dec").write_text(
        "Decay X\n1.0 Y Z  {a} {b};\nEnddecay\n",
        encoding="utf-8",
    )
    data: dict = {
        "split": "train",
        "parent_dir": "data",
        "sim_steer": "steer_sim.py",
        "recon_steer": "steer_recon.py",
        "template_dec": "dec.dec",
        "seed": 7,
        "max_jobs": 10,
        "total_num_events": 4,
        "num_subtrials_per_trial": 2,
        "sampling": {"type": "random", "num_trials": 2},
        "parameter_bounds": {"a": [0, 1], "b": [1, 2]},
        "queue": "l",
        "keep_sim": True,
    }
    if overrides:
        data.update(overrides)
    path = root / "campaign.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def install_fake_basf2(bin_dir: Path, body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "basf2"
    exe.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_validate_plan_setup_submit_dry_run(tmp_path: Path):
    campaign = write_campaign(tmp_path)

    assert validate(campaign)["ok"]
    planned = plan(campaign)
    assert planned["ok"]
    assert planned["jobs_total"] == 4

    created = setup(campaign)
    assert created["ok"]
    run_dir = Path(created["run_dir"])
    for rel in (
        "campaign.yaml",
        "status.json",
        "parameters.csv",
        "0/decay.dec",
    ):
        assert (run_dir / rel).is_file()
    assert not (run_dir / "metadata.json").exists()

    assert setup(campaign, exist_ok=True)["ok"]

    sub = submit(campaign, dry_run=True, verbose=False)
    assert sub["ok"]
    assert sub["planned_jobs"] == 4
    assert sub["submitted_jobs"] == 0

    st = status(run_dir, query_lsf=False)
    assert st["status"]["state"] == "ready"
    assert st["failed_jobs"] == []


def test_seeded_random_is_reproducible(tmp_path: Path):
    r1 = Path(setup(write_campaign(tmp_path / "a"))["run_dir"])
    r2 = Path(setup(write_campaign(tmp_path / "b"))["run_dir"])
    t1, t2 = Trial.load(r1 / "0"), Trial.load(r2 / "0")
    assert t1.parameter_values == t2.parameter_values
    assert t1.jobs[0].seed == t2.jobs[0].seed


def test_grid_sampling_and_examples_validate(tmp_path: Path):
    campaign = write_campaign(
        tmp_path,
        {
            "sampling": {"type": "grid", "counts": {"a": 1, "b": 3}},
            "total_num_events": 6,
            "num_subtrials_per_trial": 1,
            "parameter_bounds": {"a": [0, 0], "b": [-1, 1]},
        },
    )
    assert plan(campaign)["num_trials"] == 3
    run_dir = Path(setup(campaign)["run_dir"])
    vals = [Trial.load(run_dir / str(i)).parameter_values for i in range(3)]
    assert vals == [
        {"a": 0.0, "b": -1.0},
        {"a": 0.0, "b": 0.0},
        {"a": 0.0, "b": 1.0},
    ]

    examples = Path(__file__).resolve().parents[1] / "examples" / "btokstll"
    for name in ("campaign_train.yaml", "campaign_val.yaml"):
        assert validate(examples / name)["ok"]
        assert plan(examples / name)["ok"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"parameter_bounds": {"a": [2, 1], "b": [1, 2]}},
        {"total_num_events": 5},
        {"seed": None},
        {"split": "../escape"},
        {"queue": "   "},
        {
            "sampling": {"type": "grid", "counts": {"a": 1, "b": 2}},
            "parameter_bounds": {"a": [0, 1], "b": [1, 2]},
        },
    ],
)
def test_validation_rejects_bad_configs(tmp_path: Path, overrides: dict):
    with pytest.raises(ValueError):
        Interval(left=2.0, right=1.0)
    campaign = write_campaign(tmp_path, overrides)
    assert not validate(campaign)["ok"]
    assert not plan(campaign)["ok"]


def test_exist_ok_detects_provenance_drift(tmp_path: Path):
    campaign = write_campaign(tmp_path)
    assert setup(campaign)["ok"]
    assert setup(campaign, exist_ok=True)["ok"]

    (tmp_path / "dec.dec").write_text(
        "Decay X\n# changed\n1.0 Y Z  {a} {b};\nEnddecay\n",
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError):
        setup(campaign, exist_ok=True)


def test_format_decay_handles_literal_braces_and_errors():
    text = "# note {1}\nDecay X {a} {b};\n"
    assert format_decay(text, {"a": 0.5, "b": 1.25}) == (
        "# note {1}\nDecay X 0.5 1.25;\n"
    )
    with pytest.raises(ValueError):
        format_decay(text, {"a": 0.5})
    with pytest.raises(ValueError):
        format_decay(text, {"a": 0.5, "b": 1.0, "c": 2.0})


def test_job_ledger_state_machine_and_lsf_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = Path(setup(write_campaign(tmp_path))["run_dir"])
    t0_dir, t1_dir = run_dir / "0", run_dir / "1"
    p0, p1 = TrialPaths(t0_dir), TrialPaths(t1_dir)

    for tdir, ids in ((t0_dir, ("1001", "1002")), (t1_dir, ("1003", "1004"))):
        trial = Trial.load(tdir)
        for job, jid in zip(trial.jobs, ids):
            job.job_id, job.state = jid, "submitted"
        trial.save(tdir)

    # Partial recon without exit_code must stay running, not complete
    p0.recon(0).write_bytes(b"partial")
    p0.started(0).write_text("2026-12-08T00:00:00Z\n", encoding="utf-8")

    status = refresh_run(run_dir, query_lsf_queue=False)
    assert Trial.load(t0_dir).jobs[0].state == "running"
    assert Trial.load(t0_dir).jobs[1].state == "submitted"
    assert status.jobs.complete == 0

    # Exit 0 without recon output -> failed
    p0.exit_code(1).write_text("0\n", encoding="utf-8")
    refresh_run(run_dir, query_lsf_queue=False)
    assert Trial.load(t0_dir).jobs[1].state == "failed"

    # Mocked bjobs (-a -o "jobid stat" -noheader -u <user>):
    # 1001 RUN, 1003 PEND, 9999 unrelated job ignored, 1004 vanished
    seen_cmd: list[list[str]] = []
    fake_bjobs = subprocess.CompletedProcess(
        args=["bjobs"],
        returncode=0,
        stdout="1001 RUN\n1003 PEND\n9999 RUN\n",
        stderr="",
    )

    def _fake_run(cmd, *a, **kw):
        seen_cmd.append(list(cmd))
        return fake_bjobs

    monkeypatch.setattr("b2_run_sim.runner.run", _fake_run)
    refresh_run(run_dir, query_lsf_queue=True)
    assert seen_cmd and "-u" in seen_cmd[0] and "all" not in seen_cmd[0]
    assert "-o" in seen_cmd[0] and "jobid stat" in seen_cmd[0]
    assert Trial.load(t0_dir).jobs[0].state == "running"
    assert Trial.load(t1_dir).jobs[0].state == "submitted"
    assert Trial.load(t1_dir).jobs[1].state == "failed"

    # Proper completion & non-zero failure
    p0.exit_code(0).write_text("0\n", encoding="utf-8")
    p1.exit_code(0).write_text("7\n", encoding="utf-8")
    status = refresh_run(run_dir, query_lsf_queue=False)
    assert Trial.load(t0_dir).jobs[0].state == "complete"
    assert Trial.load(t1_dir).jobs[0].state == "failed"
    assert status.jobs.complete == 1
    assert status.jobs.failed == 3


def test_wrapper_script_quoting_and_env_vars(tmp_path: Path):
    space_dir = tmp_path / "dir with space"
    space_dir.mkdir()
    sim = space_dir / "sim$1.py"
    sim.write_text("print('sim')\n", encoding="utf-8")
    campaign_path = write_campaign(
        tmp_path,
        {
            "sim_steer": str(sim),
            "keep_sim": False,
        },
    )
    run_dir = Path(setup(campaign_path)["run_dir"])
    campaign = Campaign.from_run(run_dir)
    trial = Trial.load(run_dir / "0")
    wrapper = write_wrapper(
        TrialPaths(run_dir / "0"), campaign, trial, trial.jobs[0]
    )
    text = wrapper.read_text(encoding="utf-8")
    expected_seed = derive_job_seed(7, "train", 0, 0)
    assert trial.jobs[0].seed == expected_seed
    assert f"B2_RUN_SIM_SEED={expected_seed}" in text
    assert f"'{sim}'" in text
    assert 'rm -f "$SIM_OUT"' in text
    assert "STARTED_FILE=" in text


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX bash local runner test"
)
def test_local_end_to_end_failure_retry_and_max_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fail_seed = derive_job_seed(7, "train", 0, 1)
    bin_dir = tmp_path / "bin"
    install_fake_basf2(
        bin_dir,
        f"""
if [ "$B2_RUN_SIM_SEED" = "{fail_seed}" ]; then
  echo "simulated crash for seed {fail_seed}" >&2
  exit 3
fi
if [ "$#" -eq 4 ]; then
  echo "sim-$B2_RUN_SIM_SEED" > "$3"
else
  echo "recon-$B2_RUN_SIM_SEED" > "$3"
fi
""",
    )
    campaign = write_campaign(
        tmp_path,
        {
            "keep_sim": False,
            "max_retries": 1,
            "total_num_events": 4,
            "sampling": {"type": "random", "num_trials": 1},
            "num_subtrials_per_trial": 2,
        },
    )
    run_dir = Path(setup(campaign)["run_dir"])
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    res = submit(
        campaign, dry_run=False, yes=True, backend="local", verbose=False
    )
    assert res["ok"]
    assert res["submitted_jobs"] == 2
    assert res["status"]["jobs"]["complete"] == 1
    assert res["status"]["jobs"]["failed"] == 1

    p0 = TrialPaths(run_dir / "0")
    assert p0.recon(0).is_file()
    assert not p0.sim(0).exists()

    rep = status(run_dir, log_tail_lines=10, query_lsf=False)
    assert len(rep["failed_jobs"]) == 1
    assert any(
        f"simulated crash for seed {fail_seed}" in line
        for line in rep["failed_jobs"][0]["log_tail"]
    )

    r1 = submit(
        campaign,
        dry_run=False,
        yes=True,
        only_failed=True,
        backend="local",
        verbose=False,
    )
    assert r1["submitted_jobs"] == 1
    assert Trial.load(run_dir / "0").jobs[1].retries == 1

    r2 = submit(
        campaign,
        dry_run=False,
        yes=True,
        only_failed=True,
        backend="local",
        verbose=False,
    )
    assert r2["submitted_jobs"] == 0
    assert r2["skipped_max_retries"] == 1


def test_lsf_submit_limit_and_retry_counter_without_failed_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    campaign = write_campaign(tmp_path)
    run_dir = Path(setup(campaign)["run_dir"])
    ids = iter(["2001", "2002"])

    def fake_bsub(cmd, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=f"Job <{next(ids)}> is submitted to queue <l>.\n",
            stderr="",
        )

    monkeypatch.setattr("b2_run_sim.runner.run", fake_bsub)
    monkeypatch.setattr("b2_run_sim.api.sleep", lambda _: None)

    res = submit(campaign, dry_run=False, yes=True, limit=1, verbose=False)
    assert res["submitted_jobs"] == 1
    assert res["status"]["jobs"]["submitted"] == 1
    assert res["status"]["jobs"]["ready"] == 3

    TrialPaths(run_dir / "0").exit_code(0).write_text("2\n", encoding="utf-8")
    refresh_run(run_dir, query_lsf_queue=False)
    assert Trial.load(run_dir / "0").jobs[0].state == "failed"

    submit(
        campaign,
        dry_run=False,
        yes=True,
        only_failed=False,
        limit=1,
        verbose=False,
    )
    assert Trial.load(run_dir / "0").jobs[0].retries == 1


def test_cli_outputs_pure_json_even_when_verbose_or_failing(tmp_path: Path):
    runner = CliRunner()
    campaign = write_campaign(tmp_path)

    res = runner.invoke(app, ["setup", str(campaign)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["ok"]

    res = runner.invoke(app, ["submit", str(campaign)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["planned_jobs"] == 4

    res = runner.invoke(app, ["submit", str(campaign), "--limit", "1"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["planned_jobs"] == 1

    res = runner.invoke(app, ["submit", str(campaign), "--no-dry-run"])
    assert res.exit_code == 1
    assert not json.loads(res.stdout)["ok"]

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("split: [unclosed\n", encoding="utf-8")
    res = runner.invoke(app, ["validate", str(bad_yaml)])
    assert res.exit_code == 1
    assert not json.loads(res.stdout)["ok"]

    res = runner.invoke(app, ["status", "--run-dir", str(tmp_path / "missing")])
    assert res.exit_code == 1
    assert not json.loads(res.stdout)["ok"]


def _write_fake_recon_roots(run_dir: Path) -> None:
    import numpy as np
    import uproot

    for trial_num in (0, 1):
        tpaths = TrialPaths(run_dir / str(trial_num))
        for subtrial in (0, 1):
            recon = tpaths.recon(subtrial)
            with uproot.recreate(recon) as f:
                f.mktree(
                    "gen",
                    {
                        "M": np.array([5.28, 5.27], dtype=np.float64),
                        "PDG": np.array([511, -511], dtype=np.int32),
                        "__eventType__": ["signal", "signal"],
                    },
                )
                if trial_num == 1 and subtrial == 1:
                    f.mktree("reco", {"p": np.array([], dtype=np.float64)})
                else:
                    f.mktree(
                        "reco",
                        {"p": np.array([1.5 + subtrial], dtype=np.float64)},
                    )
                f.mktree("persistent", {"meta": np.array([1], dtype=np.int32)})
            tpaths.exit_code(subtrial).write_text("0\n", encoding="utf-8")


def test_export_root_to_parquet(tmp_path: Path):
    import numpy as np
    import pandas as pd

    campaign = write_campaign(tmp_path)
    run_dir = Path(setup(campaign)["run_dir"])

    # Incomplete campaign is rejected by default
    blocked = export(run_dir, query_lsf=False)
    assert not blocked["ok"]

    _write_fake_recon_roots(run_dir)
    res = export(run_dir, query_lsf=False)
    assert res["ok"], res
    assert res["compression"] == "zstd"
    assert res["float32"] is False
    assert res["trees"] == ["gen", "reco"]
    assert res["files_written"] == 8
    assert res["rows_written"] == {"gen": 8, "reco": 3}

    out_dir = Path(res["out_dir"])
    assert not (out_dir / "persistent").exists()

    # Whole-tree load combines all trials cleanly with int32 trial_num/subtrial
    df_gen = pd.read_parquet(out_dir / "gen")
    assert len(df_gen) == 8
    assert df_gen["M"].dtype == np.float64
    assert df_gen["PDG"].dtype == np.int32
    assert list(df_gen["__eventType__"]) == ["signal"] * 8
    assert df_gen["trial_num"].dtype == np.int32
    assert df_gen["subtrial"].dtype == np.int32
    assert df_gen["a"].dtype == np.float64
    assert df_gen["b"].dtype == np.float64
    assert sorted(df_gen["trial_num"].unique().tolist()) == [0, 1]

    # Predicate pushdown on trial_num works cleanly
    df_t0 = pd.read_parquet(out_dir / "gen", filters=[("trial_num", "==", 0)])
    assert len(df_t0) == 4
    t0_params = Trial.load(run_dir / "0").parameter_values
    assert np.isclose(df_t0["a"].iloc[0], t0_params["a"])

    # Single subtrial file also contains trial_num, subtrial, and parameters
    df_single = pd.read_parquet(out_dir / "gen" / "trial_0" / "subtrial_0.parquet")
    assert list(df_single["trial_num"]) == [0, 0]
    assert list(df_single["subtrial"]) == [0, 0]

    # Empty (0-row) subtrial reco file merges cleanly with non-empty ones
    df_reco = pd.read_parquet(out_dir / "reco")
    assert len(df_reco) == 3
    assert df_reco["p"].dtype == np.float64

    # Existing files require overwrite=True
    with pytest.raises(FileExistsError):
        export(run_dir, query_lsf=False)

    # --float32 + --tree filter
    out_f32 = tmp_path / "f32_out"
    res32 = export(
        run_dir,
        out_dir=out_f32,
        trees=["reco"],
        float32=True,
        query_lsf=False,
    )
    assert res32["trees"] == ["reco"]
    df_reco32 = pd.read_parquet(out_f32 / "reco")
    assert df_reco32["p"].dtype == np.float32
    assert df_reco32["a"].dtype == np.float32

    # CLI export returns pure JSON
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "export",
            "--campaign",
            str(campaign),
            "--overwrite",
            "--no-bjobs",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    payload = json.loads(cli_res.stdout)
    assert payload["ok"]
    assert payload["files_written"] == 8


def test_export_columns_compression_and_merge(tmp_path: Path):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    campaign = write_campaign(tmp_path)
    run_dir = Path(setup(campaign)["run_dir"])
    _write_fake_recon_roots(run_dir)

    # Column selection (exact + comma-separated + glob) + zstd + merge
    merged_dir = tmp_path / "merged_gen"
    res = export(
        run_dir,
        out_dir=merged_dir,
        trees=["gen"],
        columns=["PDG,M", "M*"],
        compression="zstd",
        merge=True,
        query_lsf=False,
    )
    assert res["ok"], res
    assert res["files_written"] == 1
    assert res["rows_written"] == {"gen": 8}
    assert res["columns"] == ["PDG", "M", "M*"]
    assert res["compression"] == "zstd"
    assert res["merge"] is True
    merged_file = merged_dir / "gen.parquet"
    assert merged_file.is_file()
    assert list(merged_dir.glob("*.tmp.*")) == []

    # Metadata/parameter columns are always kept; unselected branch dropped
    df = pd.read_parquet(merged_file)
    assert list(df.columns) == ["PDG", "M", "trial_num", "subtrial", "a", "b"]
    assert "__eventType__" not in df.columns
    assert len(df) == 8
    assert df["M"].dtype == np.float64
    assert df["PDG"].dtype == np.int32

    # Codec is ZSTD and predicate pushdown works on merged row groups
    with pq.ParquetFile(merged_file) as pf:
        assert pf.metadata.num_row_groups == 4
        assert pf.metadata.row_group(0).column(0).compression == "ZSTD"
    df_t1 = pd.read_parquet(merged_file, filters=[("trial_num", "==", 1)])
    assert len(df_t1) == 4
    assert set(df_t1["trial_num"]) == {1}

    # Existing merged file requires overwrite=True
    with pytest.raises(FileExistsError):
        export(
            run_dir,
            out_dir=merged_dir,
            trees=["gen"],
            columns=["PDG"],
            merge=True,
            query_lsf=False,
        )

    # Merge handles 0-row subtrial (reco trial 1 subtrial 1) and compression=none
    merged_all = tmp_path / "merged_all"
    res_all = export(
        run_dir,
        out_dir=merged_all,
        compression="none",
        merge=True,
        query_lsf=False,
    )
    assert res_all["ok"]
    assert res_all["files_written"] == 2
    assert res_all["rows_written"] == {"gen": 8, "reco": 3}
    df_reco = pd.read_parquet(merged_all / "reco.parquet")
    assert len(df_reco) == 3
    with pq.ParquetFile(merged_all / "reco.parquet") as pf_reco:
        assert (
            pf_reco.metadata.row_group(0).column(0).compression
            == "UNCOMPRESSED"
        )

    # Invalid column / empty column / invalid compression raise ValueError
    with pytest.raises(ValueError, match="Column\\(s\\) not found"):
        export(
            run_dir,
            out_dir=tmp_path / "bad_col",
            trees=["gen"],
            columns=["does_not_exist"],
            query_lsf=False,
        )
    with pytest.raises(ValueError, match="at least one branch"):
        export(
            run_dir,
            out_dir=tmp_path / "empty_col",
            trees=["gen"],
            columns=[" , "],
            query_lsf=False,
        )
    with pytest.raises(ValueError, match="Unsupported compression"):
        export(
            run_dir,
            out_dir=tmp_path / "bad_codec",
            compression="lz4",  # type: ignore[arg-type]
            query_lsf=False,
        )

    # CLI flags: -c / --column, --compression, --merge, --overwrite
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "export",
            "--campaign",
            str(campaign),
            "--out-dir",
            str(merged_dir),
            "--tree",
            "gen",
            "-c",
            "PDG",
            "--column",
            "M*",
            "--compression",
            "zstd",
            "--merge",
            "--overwrite",
            "--no-bjobs",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    payload = json.loads(cli_res.stdout)
    assert payload["ok"]
    assert payload["files_written"] == 1
    assert payload["compression"] == "zstd"
    assert payload["merge"] is True
    assert payload["columns"] == ["PDG", "M*"]


def _write_ccd_campaign(
    root: Path,
    bounds: dict[str, list[float]],
    overrides: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "steer_sim.py").write_text("print('sim')\n", encoding="utf-8")
    (root / "steer_recon.py").write_text("print('recon')\n", encoding="utf-8")
    placeholders = " ".join(f"{{{k}}}" for k in bounds)
    (root / "dec.dec").write_text(
        f"Decay X\n1.0 Y Z {placeholders};\nEnddecay\n",
        encoding="utf-8",
    )
    data: dict = {
        "split": "train",
        "parent_dir": "data",
        "sim_steer": "steer_sim.py",
        "recon_steer": "steer_recon.py",
        "template_dec": "dec.dec",
        "seed": 1000,
        "max_jobs": 500,
        "total_num_events": 240,
        "num_subtrials_per_trial": 2,
        "sampling": {"type": "ccd"},
        "parameter_bounds": bounds,
        "queue": "l",
        "keep_sim": False,
    }
    if overrides:
        data.update(overrides)
    path = root / "campaign.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _quadratic_rank(
    rows: list[dict[str, float]],
    bounds: dict[str, list[float]],
    active: list[str],
) -> int:
    import numpy as np

    scaled = np.array(
        [
            [
                (r[k] - 0.5 * (bounds[k][0] + bounds[k][1]))
                / (0.5 * (bounds[k][1] - bounds[k][0]))
                for k in active
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    cols = [np.ones(len(rows))] + [scaled[:, i] for i in range(len(active))]
    for i in range(len(active)):
        for j in range(i, len(active)):
            cols.append(scaled[:, i] * scaled[:, j])
    return int(np.linalg.matrix_rank(np.column_stack(cols)))


def test_ccd_sampling_weights_fixed_params_and_rank(tmp_path: Path):
    from collections import Counter

    bounds = {
        "dC_7": [-0.1, 0.1],
        "dC_9": [-2.0, 1.0],
        "dC_10": [-1.5, 1.5],
        "dC_7p": [-0.1, 0.1],
        "dC_9p": [-1.5, 1.5],
        "dC_10p": [-1.5, 1.5],
        "fixed": [3.0, 3.0],
    }
    active = ["dC_7", "dC_9", "dC_10", "dC_7p", "dC_9p", "dC_10p"]

    # Default CCD sampling uses (1, 4, 8, half_fraction=False) -> 120 trials
    c_path = _write_ccd_campaign(tmp_path / "full", bounds)
    assert validate(c_path)["ok"]
    planned = plan(c_path)
    assert planned["ok"]
    assert planned["num_trials"] == 120
    assert planned["sampling"] == CCDSampling().model_dump()

    run_dir = Path(setup(c_path)["run_dir"])
    trials = [Trial.load(run_dir / str(i)) for i in range(120)]
    rows = [t.parameter_values for t in trials]

    # Fixed param untouched; exact multiplicities 64x1, 12x4, 1x8
    assert all(r["fixed"] == 3.0 for r in rows)
    counts = Counter(tuple(r[k] for k in active) for r in rows)
    assert len(counts) == 77
    assert Counter(counts.values()) == {1: 64, 4: 12, 8: 1}

    # All 240 job RNG seeds are strictly distinct
    seeds = [j.seed for t in trials for j in t.jobs]
    assert len(set(seeds)) == 240

    # Full quadratic rank (28 monomials in 6D)
    assert _quadratic_rank(rows, bounds, active) == 28

    # Explicit default ccd matches identity; changing weights detects drift
    explicit = _write_ccd_campaign(
        tmp_path / "full",
        bounds,
        {"sampling": CCDSampling().model_dump()},
    )
    assert setup(explicit, exist_ok=True)["ok"]
    drifted = _write_ccd_campaign(
        tmp_path / "full",
        bounds,
        {
            "total_num_events": 200,
            "sampling": {
                "type": "ccd",
                "corner_weight": 1,
                "face_weight": 2,
                "center_weight": 12,
                "half_fraction": False,
            },
        },
    )
    with pytest.raises(FileExistsError):
        setup(drifted, exist_ok=True)

    # Half-fraction 6D CCD: 32*1 + 12*2 + 4 = 60 trials, 45 unique, full rank 28
    hf_path = _write_ccd_campaign(
        tmp_path / "half",
        bounds,
        {
            "total_num_events": 120,
            "sampling": {
                "type": "ccd",
                "corner_weight": 1,
                "face_weight": 2,
                "center_weight": 4,
                "half_fraction": True,
            },
        },
    )
    assert validate(hf_path)["ok"]
    hf_dir = Path(setup(hf_path)["run_dir"])
    hf_rows = [Trial.load(hf_dir / str(i)).parameter_values for i in range(60)]
    hf_counts = Counter(tuple(r[k] for k in active) for r in hf_rows)
    assert len(hf_counts) == 45
    assert Counter(hf_counts.values()) == {1: 32, 2: 12, 4: 1}
    assert _quadratic_rank(hf_rows, bounds, active) == 28


@pytest.mark.parametrize(
    ("bounds", "overrides"),
    [
        # ccd options disallowed on random sampling
        (
            {"a": [0, 1], "b": [0, 1]},
            {
                "total_num_events": 4,
                "sampling": {
                    "type": "random",
                    "num_trials": 2,
                    "corner_weight": 1,
                },
            },
        ),
        # grid counts disallowed on ccd
        (
            {"a": [0, 1], "b": [0, 1]},
            {
                "total_num_events": 56,
                "sampling": {"type": "ccd", "counts": {"a": 2, "b": 2}},
            },
        ),
        # Top-level num_trials rejected (computed from CCD)
        (
            {"a": [0, 1], "b": [0, 1]},
            {"num_trials": 28, "total_num_events": 56},
        ),
        # total_num_events not divisible by auto-computed jobs_total (28 * 2 = 56)
        (
            {"a": [0, 1], "b": [0, 1]},
            {"total_num_events": 40},
        ),
        # Fewer than 2 varying parameters
        (
            {"a": [0, 1], "b": [0, 0]},
            {"total_num_events": 20},
        ),
        # half_fraction requires d >= 5
        (
            {"a": [0, 1], "b": [0, 1], "c": [0, 1], "d": [0, 1]},
            {
                "total_num_events": 96,
                "sampling": {
                    "type": "ccd",
                    "corner_weight": 1,
                    "face_weight": 4,
                    "center_weight": 8,
                    "half_fraction": True,
                },
            },
        ),
        # Weighted CCD requires seed
        (
            {"a": [0, 1], "b": [0, 1]},
            {"total_num_events": 56, "seed": None},
        ),
    ],
)
def test_ccd_validation_rejects_invalid_configs(
    tmp_path: Path, bounds: dict[str, list[float]], overrides: dict
):
    campaign = _write_ccd_campaign(tmp_path, bounds, overrides)
    assert not validate(campaign)["ok"]
    assert not plan(campaign)["ok"]


def test_unweighted_ccd_allows_no_seed(tmp_path: Path):
    bounds = {"a": [-1, 1], "b": [-1, 1]}
    campaign = _write_ccd_campaign(
        tmp_path,
        bounds,
        {
            "seed": None,
            "num_subtrials_per_trial": 1,
            "total_num_events": 18,
            "sampling": {
                "type": "ccd",
                "corner_weight": 1,
                "face_weight": 1,
                "center_weight": 1,
                "half_fraction": False,
            },
        },
    )
    assert validate(campaign)["ok"]
    run_dir = Path(setup(campaign)["run_dir"])
    assert len(list(run_dir.glob("[0-9]*"))) == 9


def test_hashed_seeds_disjoint_across_adjacent_and_named_splits(
    tmp_path: Path,
):
    # 1. Consecutive split seeds (820001..820007) across 7 splits x 12 jobs
    all_seeds: list[int] = []
    all_params: list[tuple[float, float]] = []
    for idx in range(7):
        split_name = f"test_{idx + 1:02d}"
        cfg = write_campaign(
            tmp_path / split_name,
            {
                "split": split_name,
                "seed": 820001 + idx,
                "sampling": {"type": "random", "num_trials": 3},
                "num_subtrials_per_trial": 4,
                "total_num_events": 12,
                "max_jobs": 50,
            },
        )
        res = setup(cfg)
        assert res["ok"], res
        run_dir = Path(res["run_dir"])
        for t in range(3):
            tr = Trial.load(run_dir / str(t))
            all_params.append((tr.parameter_values["a"], tr.parameter_values["b"]))
            all_seeds.extend(j.seed for j in tr.jobs if j.seed is not None)

    assert len(all_seeds) == 84
    assert len(set(all_seeds)) == 84
    assert all(1 <= s <= (1 << 31) - 1 for s in all_seeds)
    assert len(set(all_params)) == 21

    # 2. Consecutive seeds with the SAME split name never overlap
    same_split_seeds = []
    for seed_val in (100, 101):
        cfg = write_campaign(
            tmp_path / f"same_{seed_val}",
            {
                "split": "train",
                "seed": seed_val,
                "sampling": {"type": "random", "num_trials": 5},
                "num_subtrials_per_trial": 4,
                "total_num_events": 20,
                "max_jobs": 50,
            },
        )
        res = setup(cfg)
        assert res["ok"], res
        run_dir = Path(res["run_dir"])
        seeds_i = {
            j.seed
            for t in range(5)
            for j in Trial.load(run_dir / str(t)).jobs
        }
        same_split_seeds.append(seeds_i)
    assert same_split_seeds[0].isdisjoint(same_split_seeds[1])

    # 3. Identical seed with DIFFERENT split names yields independent draws
    split_seeds = {}
    split_params = {}
    for split_name in ("train", "val", "test"):
        cfg = write_campaign(
            tmp_path / f"shared_{split_name}",
            {
                "split": split_name,
                "seed": 42,
                "sampling": {"type": "random", "num_trials": 3},
                "num_subtrials_per_trial": 2,
                "total_num_events": 6,
            },
        )
        res = setup(cfg)
        assert res["ok"], res
        run_dir = Path(res["run_dir"])
        split_seeds[split_name] = {
            j.seed
            for t in range(3)
            for j in Trial.load(run_dir / str(t)).jobs
        }
        split_params[split_name] = [
            Trial.load(run_dir / str(t)).parameter_values for t in range(3)
        ]
    assert split_seeds["train"].isdisjoint(split_seeds["val"])
    assert split_seeds["train"].isdisjoint(split_seeds["test"])
    assert split_seeds["val"].isdisjoint(split_seeds["test"])
    assert split_params["train"] != split_params["val"]
    assert split_params["train"] != split_params["test"]
    assert derive_param_seed(42, "train") != derive_param_seed(42, "val")


def test_job_seed_independent_of_num_subtrials_and_collision_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Changing num_subtrials_per_trial preserves (trial_num, subtrial) seeds
    c2 = write_campaign(
        tmp_path / "n2",
        {
            "split": "train",
            "seed": 99,
            "sampling": {"type": "random", "num_trials": 2},
            "num_subtrials_per_trial": 2,
            "total_num_events": 8,
        },
    )
    c4 = write_campaign(
        tmp_path / "n4",
        {
            "split": "train",
            "seed": 99,
            "sampling": {"type": "random", "num_trials": 2},
            "num_subtrials_per_trial": 4,
            "total_num_events": 8,
        },
    )
    r2 = Path(setup(c2)["run_dir"])
    r4 = Path(setup(c4)["run_dir"])
    assert Trial.load(r2 / "1").jobs[0].seed == Trial.load(r4 / "1").jobs[0].seed

    # Collision safeguard rehashes via collision_nonce if a duplicate occurs
    orig = derive_job_seed

    def colliding(seed, split, trial_num, subtrial, *, collision_nonce=0):
        if collision_nonce == 0:
            return 12345
        return orig(
            seed, split, trial_num, subtrial, collision_nonce=collision_nonce
        )

    monkeypatch.setattr("b2_run_sim.api.derive_job_seed", colliding)
    cc = write_campaign(
        tmp_path / "coll",
        {
            "split": "train",
            "seed": 99,
            "sampling": {"type": "random", "num_trials": 2},
            "num_subtrials_per_trial": 2,
            "total_num_events": 4,
        },
    )
    rc = Path(setup(cc)["run_dir"])
    seeds = [
        j.seed
        for t in range(2)
        for j in Trial.load(rc / str(t)).jobs
    ]
    assert len(set(seeds)) == 4
    assert seeds[0] == 12345
    assert seeds[1] == orig(99, "train", 0, 1, collision_nonce=1)
