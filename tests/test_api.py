from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from click.testing import CliRunner

from b2_run_sim import (
    plan,
    poll,
    report,
    retry_failed,
    setup,
    submit,
    validate,
)
from b2_run_sim.cli import main as cli_main
from b2_run_sim.layout import (
    format_decay,
    refresh_status,
    setup_campaign,
)
from b2_run_sim.model import Campaign, FilePaths, Interval, load_trial
from b2_run_sim.submit import write_job_wrapper


def _write_campaign(root: Path, overrides: dict | None = None) -> Path:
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
        "num_trials": 2,
        "num_subtrials_per_trial": 2,
        "sampling_type": "random",
        "parameter_bounds": {"a": [0, 1], "b": [1, 2]},
        "queue": "l",
        "keep_sim": True,
    }
    if overrides:
        data.update(overrides)
    campaign = root / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )
    return campaign


def _install_fake_basf2(bin_dir: Path, script_body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "basf2"
    exe.write_text("#!/usr/bin/env bash\n" + script_body, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class ApiTests(unittest.TestCase):
    def test_validate_plan_setup_submit_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            campaign = _write_campaign(Path(tmp))

            validated = validate(campaign)
            self.assertTrue(validated["ok"], validated)

            planned = plan(campaign)
            self.assertTrue(planned["ok"], planned)
            self.assertEqual(planned["jobs_total"], 4)

            created = setup(campaign)
            self.assertTrue(created["ok"], created)
            run_dir = Path(created["run_dir"])
            self.assertTrue((run_dir / "campaign.yaml").is_file())
            self.assertFalse((run_dir / "metadata.json").exists())
            self.assertTrue((run_dir / "status.json").is_file())
            self.assertTrue((run_dir / "parameters.csv").is_file())
            self.assertTrue((run_dir / "0" / "decay.dec").is_file())

            again = setup(campaign, exist_ok=True)
            self.assertTrue(again["ok"], again)

            submitted = submit(campaign, dry_run=True, verbose=False)
            self.assertTrue(submitted["ok"], submitted)
            self.assertEqual(submitted["planned_jobs"], 4)
            self.assertEqual(submitted["submitted_jobs"], 0)

            self.assertEqual(
                poll(run_dir, query_lsf=False)["status"]["state"],
                "ready",
            )
            self.assertEqual(
                report(run_dir, query_lsf=False)["failed_jobs"],
                [],
            )

    def test_seeded_random_is_reproducible(self):
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            c1 = _write_campaign(Path(tmp1))
            c2 = _write_campaign(Path(tmp2))
            r1 = Path(setup(c1)["run_dir"])
            r2 = Path(setup(c2)["run_dir"])
            t1 = load_trial(r1 / "0")
            t2 = load_trial(r2 / "0")
            self.assertEqual(t1.parameter_values, t2.parameter_values)
            self.assertEqual(t1.jobs[0].seed, t2.jobs[0].seed)

    def test_grid_sampling_and_examples_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            campaign = _write_campaign(
                Path(tmp),
                {
                    "sampling_type": "grid",
                    "num_trials": 3,
                    "total_num_events": 6,
                    "num_subtrials_per_trial": 1,
                    "parameter_bounds": {"a": [0, 0], "b": [-1, 1]},
                    "parameter_grid_counts": {"a": 1, "b": 3},
                },
            )
            res = setup(campaign)
            self.assertTrue(res["ok"], res)
            run_dir = Path(res["run_dir"])
            vals = [load_trial(run_dir / str(i)).parameter_values for i in range(3)]
            self.assertEqual(
                vals,
                [
                    {"a": 0.0, "b": -1.0},
                    {"a": 0.0, "b": 0.0},
                    {"a": 0.0, "b": 1.0},
                ],
            )

        repo_root = Path(__file__).resolve().parents[1]
        for name in ("campaign_train.yaml", "campaign_val.yaml"):
            path = repo_root / "examples" / "btokstll" / name
            self.assertTrue(validate(path)["ok"], name)
            self.assertTrue(plan(path)["ok"], name)

    def test_validation_catches_bad_configs_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Inverted interval
            with self.assertRaises(ValueError):
                Interval(left=2.0, right=1.0)
            bad_bounds = _write_campaign(
                root, {"parameter_bounds": {"a": [2, 1], "b": [1, 2]}}
            )
            self.assertFalse(validate(bad_bounds)["ok"])
            self.assertFalse(plan(bad_bounds)["ok"])

            # Indivisible sizing does not crash plan()
            bad_size = _write_campaign(root, {"total_num_events": 5})
            p = plan(bad_size)
            self.assertFalse(p["ok"])
            self.assertIsNone(p["events_per_trial"])
            self.assertIsNone(p["events_per_subtrial"])

            # Random without seed caught in validate()
            no_seed = _write_campaign(root, {"seed": None})
            v = validate(no_seed)
            self.assertFalse(v["ok"])
            self.assertTrue(any("seed" in msg for msg in v["issues"]))

            # Unsafe split
            bad_split = _write_campaign(root, {"split": "../escape"})
            self.assertFalse(validate(bad_split)["ok"])

            # Grid count=1 with left != right
            bad_grid = _write_campaign(
                root,
                {
                    "sampling_type": "grid",
                    "num_trials": 2,
                    "parameter_bounds": {"a": [0, 1], "b": [1, 2]},
                    "parameter_grid_counts": {"a": 1, "b": 2},
                },
            )
            self.assertFalse(validate(bad_grid)["ok"])

    def test_exist_ok_detects_provenance_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = _write_campaign(root)
            self.assertTrue(setup(campaign)["ok"])
            self.assertTrue(setup(campaign, exist_ok=True)["ok"])

            # Editing template changes provenance hash
            (root / "dec.dec").write_text(
                "Decay X\n# changed\n1.0 Y Z  {a} {b};\nEnddecay\n",
                encoding="utf-8",
            )
            with self.assertRaises(FileExistsError):
                setup(campaign, exist_ok=True)

    def test_format_decay_handles_literal_braces_and_errors(self):
        text = "# note {1}\nDecay X {a} {b};\n"
        self.assertEqual(
            format_decay(text, {"a": 0.5, "b": 1.25}),
            "# note {1}\nDecay X 0.5 1.25;\n",
        )
        with self.assertRaises(ValueError):
            format_decay(text, {"a": 0.5})
        with self.assertRaises(ValueError):
            format_decay(text, {"a": 0.5, "b": 1.0, "c": 2.0})

    def test_job_ledger_state_machine_and_lsf_polling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign_path = _write_campaign(root)
            campaign = Campaign.model_validate(
                {
                    **yaml.safe_load(
                        campaign_path.read_text(encoding="utf-8")
                    ),
                    "source_path": str(campaign_path),
                }
            )
            run_dir = setup_campaign(campaign)
            t0_dir = run_dir / "0"
            t1_dir = run_dir / "1"
            p0 = FilePaths(t0_dir)
            p1 = FilePaths(t1_dir)

            # Simulate submitted LSF jobs
            t0 = load_trial(t0_dir)
            t0.jobs[0].job_id = "1001"
            t0.jobs[0].state = "submitted"
            t0.jobs[1].job_id = "1002"
            t0.jobs[1].state = "submitted"
            from b2_run_sim.model import save_trial

            save_trial(t0, t0_dir)

            t1 = load_trial(t1_dir)
            t1.jobs[0].job_id = "1003"
            t1.jobs[0].state = "submitted"
            t1.jobs[1].job_id = "1004"
            t1.jobs[1].state = "submitted"
            save_trial(t1, t1_dir)

            # In-progress recon file WITHOUT exit_code must NOT be complete
            p0.recon(0).write_bytes(b"partial")
            p0.started(0).write_text("2026-12-08T00:00:00Z\n", encoding="utf-8")

            # Without bjobs: job 0 running (started), job 1 stays submitted
            status = refresh_status(run_dir, query_lsf=False)
            self.assertEqual(load_trial(t0_dir).jobs[0].state, "running")
            self.assertEqual(load_trial(t0_dir).jobs[1].state, "submitted")
            self.assertEqual(status.jobs_complete, 0)

            # Exit 0 without recon file -> failed!
            p0.exit_code(1).write_text("0\n", encoding="utf-8")
            refresh_status(run_dir, query_lsf=False)
            j1 = load_trial(t0_dir).jobs[1]
            self.assertEqual(j1.state, "failed")
            self.assertIn("without non-empty recon", j1.error or "")

            # Now simulate mocked bjobs:
            # 1001 RUN, 1003 PEND, 1004 disappeared (SIGKILL/OOM)
            fake_bjobs = subprocess.CompletedProcess(
                args=["bjobs"],
                returncode=0,
                stdout="1001 user RUN l host\n1003 user PEND l -\n",
                stderr="Job <1004> is not found\n",
            )
            with mock.patch("b2_run_sim.layout.run", return_value=fake_bjobs):
                refresh_status(run_dir, query_lsf=True)

            self.assertEqual(load_trial(t0_dir).jobs[0].state, "running")
            self.assertEqual(load_trial(t1_dir).jobs[0].state, "submitted")
            j_lost = load_trial(t1_dir).jobs[1]
            self.assertEqual(j_lost.state, "failed")
            self.assertIn("no longer in queue", j_lost.error or "")

            # Complete job 0 properly
            p0.exit_code(0).write_text("0\n", encoding="utf-8")
            refresh_status(run_dir, query_lsf=False)
            self.assertEqual(load_trial(t0_dir).jobs[0].state, "complete")

            # Non-zero exit code -> failed
            p1.exit_code(0).write_text("7\n", encoding="utf-8")
            refresh_status(run_dir, query_lsf=False)
            self.assertEqual(load_trial(t1_dir).jobs[0].state, "failed")

    def test_wrapper_script_quoting_and_env_vars(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "job_0.sh"
            write_job_wrapper(
                wrapper_path=wrapper,
                sim_steer_file_path="/dir with space/sim$1.py",
                recon_steer_file_path="/recon.py",
                decay_file_path="/decay.dec",
                sim_file_path="/sim.root",
                recon_file_path="/recon.root",
                log_file_path="/log.log",
                exit_code_path="/exit.txt",
                started_path="/started.txt",
                num_events=10,
                keep_sim=False,
                seed=99,
                globaltag="mc_tag",
            )
            text = wrapper.read_text(encoding="utf-8")
            self.assertIn("'/dir with space/sim$1.py'", text)
            self.assertIn("B2_RUN_SIM_SEED=99", text)
            self.assertIn("B2_RUN_SIM_GLOBALTAG=mc_tag", text)
            self.assertIn('rm -f "$SIM_OUT"', text)
            self.assertIn("STARTED_FILE=", text)

    def test_local_end_to_end_failure_retry_and_max_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            # Stub basf2: fails if B2_RUN_SIM_SEED == 8, succeeds otherwise
            _install_fake_basf2(
                bin_dir,
                """
if [ "$B2_RUN_SIM_SEED" = "8" ] && [ ! -f "$PWD/allow_8" ]; then
  echo "simulated crash for seed 8" >&2
  exit 3
fi
if [ "$#" -eq 4 ]; then
  echo "sim-data-$B2_RUN_SIM_SEED" > "$3"
else
  echo "recon-data-$B2_RUN_SIM_SEED" > "$3"
fi
""",
            )
            campaign = _write_campaign(
                root,
                {
                    "keep_sim": False,
                    "max_retries": 1,
                    "total_num_events": 4,
                    "num_trials": 1,
                    "num_subtrials_per_trial": 2,
                },
            )
            created = setup(campaign)
            run_dir = Path(created["run_dir"])

            env_path = f"{bin_dir}:{os.environ.get('PATH', '')}"
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                res = submit(
                    campaign,
                    dry_run=False,
                    yes=True,
                    backend="local",
                    verbose=False,
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["submitted_jobs"], 2)
            self.assertEqual(res["status"]["jobs_complete"], 1)
            self.assertEqual(res["status"]["jobs_failed"], 1)

            # keep_sim=False removed sim_0.root after completion
            p0 = FilePaths(run_dir / "0")
            self.assertTrue(p0.recon(0).is_file())
            self.assertFalse(p0.sim(0).exists())

            # report includes log tail with failure message
            rep = report(run_dir, log_tail_lines=10, query_lsf=False)
            self.assertEqual(len(rep["failed_jobs"]), 1)
            self.assertTrue(
                any(
                    "simulated crash for seed 8" in line
                    for line in rep["failed_jobs"][0]["log_tail"]
                )
            )

            # Retry failed job (still fails -> retries becomes 1)
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                r1 = retry_failed(
                    campaign,
                    dry_run=False,
                    yes=True,
                    backend="local",
                    verbose=False,
                )
            self.assertEqual(r1["submitted_jobs"], 1)
            self.assertEqual(load_trial(run_dir / "0").jobs[1].retries, 1)

            # Further retry is blocked by max_retries=1
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                r2 = retry_failed(
                    campaign,
                    dry_run=False,
                    yes=True,
                    backend="local",
                    verbose=False,
                )
            self.assertEqual(r2["submitted_jobs"], 0)
            self.assertEqual(r2["skipped_max_retries"], 1)

    def test_lsf_submit_limit_and_retry_counter_without_failed_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = _write_campaign(root)
            run_dir = Path(setup(campaign)["run_dir"])

            counter = iter(["2001", "2002", "2003"])

            def fake_bsub(cmd, **kwargs):
                jid = next(counter)
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=f"Job <{jid}> is submitted to queue <l>.\n",
                    stderr="",
                )

            with (
                mock.patch("b2_run_sim.submit.run", side_effect=fake_bsub),
                mock.patch("b2_run_sim.submit.sleep"),
            ):
                res = submit(
                    campaign,
                    dry_run=False,
                    yes=True,
                    limit=1,
                    verbose=False,
                )
            self.assertEqual(res["submitted_jobs"], 1)
            self.assertEqual(res["status"]["jobs_submitted"], 1)
            self.assertEqual(res["status"]["jobs_ready"], 3)

            # Mark that job failed and resubmit WITHOUT only_failed=True
            FilePaths(run_dir / "0").exit_code(0).write_text(
                "2\n", encoding="utf-8"
            )
            refresh_status(run_dir, query_lsf=False)
            self.assertEqual(load_trial(run_dir / "0").jobs[0].state, "failed")

            with (
                mock.patch("b2_run_sim.submit.run", side_effect=fake_bsub),
                mock.patch("b2_run_sim.submit.sleep"),
            ):
                submit(
                    campaign,
                    dry_run=False,
                    yes=True,
                    only_failed=False,
                    limit=1,
                    verbose=False,
                )
            self.assertEqual(load_trial(run_dir / "0").jobs[0].retries, 1)


class CliTests(unittest.TestCase):
    def test_cli_outputs_pure_json_even_when_verbose_or_failing(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = _write_campaign(root)

            res = runner.invoke(cli_main, ["setup", str(campaign)])
            self.assertEqual(res.exit_code, 0, res.output)
            setup_payload = json.loads(res.stdout)
            self.assertTrue(setup_payload["ok"])

            # submit without --quiet must STILL emit valid JSON on stdout
            res = runner.invoke(cli_main, ["submit", str(campaign)])
            self.assertEqual(res.exit_code, 0, res.output)
            sub_payload = json.loads(res.stdout)
            self.assertTrue(sub_payload["ok"])
            self.assertEqual(sub_payload["planned_jobs"], 4)

            # --limit works on CLI
            res = runner.invoke(
                cli_main, ["submit", str(campaign), "--limit", "1"]
            )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(json.loads(res.stdout)["planned_jobs"], 1)

            # Missing --yes returns structured JSON error, exit 1
            res = runner.invoke(
                cli_main, ["submit", str(campaign), "--no-dry-run"]
            )
            self.assertEqual(res.exit_code, 1)
            err_payload = json.loads(res.stdout)
            self.assertFalse(err_payload["ok"])

            # Invalid YAML returns structured JSON error, exit 1
            bad_yaml = root / "bad.yaml"
            bad_yaml.write_text("split: [unclosed\n", encoding="utf-8")
            res = runner.invoke(cli_main, ["validate", str(bad_yaml)])
            self.assertEqual(res.exit_code, 1)
            self.assertFalse(json.loads(res.stdout)["ok"])

            # Missing run-dir on poll returns structured JSON error, exit 1
            res = runner.invoke(
                cli_main,
                ["poll", "--run-dir", str(root / "does_not_exist")],
            )
            self.assertEqual(res.exit_code, 1)
            self.assertFalse(json.loads(res.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
