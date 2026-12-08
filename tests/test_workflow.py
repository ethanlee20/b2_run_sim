from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from b2_run_sim import workflow
from b2_run_sim.campaign import CampaignConfig
from b2_run_sim.config import FilePaths, load_trial_metadata
from b2_run_sim.setup import setup_from_campaign
from b2_run_sim.status import refresh_run_status
from b2_run_sim.submit import write_job_wrapper


def _write_minimal_campaign(root: Path) -> Path:
    (root / "steer_sim.py").write_text("print('sim')\n", encoding="utf-8")
    (root / "steer_recon.py").write_text("print('recon')\n", encoding="utf-8")
    (root / "dec.dec").write_text(
        "Decay X\n1.0 Y Z  {a} {b};\nEnddecay\n",
        encoding="utf-8",
    )
    campaign = root / "campaign.yaml"
    campaign.write_text(
        """
split: train
parent_dir: data
sim_steer: steer_sim.py
recon_steer: steer_recon.py
template_dec: dec.dec
seed: 7
max_jobs: 10
total_num_events: 4
num_trials: 2
num_subtrials_per_trial: 2
sampling_type: random
parameter_bounds:
  a: [0, 1]
  b: [1, 2]
queue: l
keep_sim: true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return campaign


class WorkflowTests(unittest.TestCase):
    def test_validate_plan_setup_submit_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign = _write_minimal_campaign(root)

            validated = workflow.validate(campaign)
            self.assertTrue(validated["ok"], validated)

            planned = workflow.plan(campaign)
            self.assertTrue(planned["ok"], planned)
            self.assertEqual(planned["jobs_total"], 4)
            self.assertEqual(planned["num_trials"], 2)

            setup = workflow.setup(campaign)
            self.assertTrue(setup["ok"], setup)
            run_dir = Path(setup["run_dir"])
            self.assertTrue((run_dir / "metadata.json").is_file())
            self.assertTrue((run_dir / "status.json").is_file())
            self.assertTrue((run_dir / "parameters.csv").is_file())

            # Idempotent reuse
            setup2 = workflow.setup(campaign, exist_ok=True)
            self.assertTrue(setup2["ok"], setup2)

            submitted = workflow.submit(campaign, dry_run=True, verbose=False)
            self.assertTrue(submitted["ok"], submitted)
            self.assertEqual(submitted["planned_jobs"], 4)
            self.assertEqual(submitted["submitted_jobs"], 0)

            status = workflow.poll(run_dir)
            self.assertEqual(status["status"]["state"], "ready")

            report = workflow.report(run_dir)
            self.assertEqual(report["failed_jobs"], [])

    def test_seeded_random_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            c1 = _write_minimal_campaign(Path(tmp1))
            c2 = _write_minimal_campaign(Path(tmp2))
            r1 = workflow.setup(c1)["run_dir"]
            r2 = workflow.setup(c2)["run_dir"]
            t1 = load_trial_metadata(Path(r1) / "0")
            t2 = load_trial_metadata(Path(r2) / "0")
            self.assertEqual(t1.parameter_values, t2.parameter_values)
            self.assertEqual(t1.jobs[0].seed, t2.jobs[0].seed)

    def test_job_ledger_marks_failed_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign_path = _write_minimal_campaign(root)
            campaign = CampaignConfig.from_dict(
                yaml.safe_load(campaign_path.read_text(encoding="utf-8")),
                source_path=str(campaign_path),
            )
            run_dir = setup_from_campaign(campaign)
            trial_dir = run_dir / "0"
            paths = FilePaths(trial_dir)

            # Mark subtrial 0 complete via recon + exit 0
            paths.recon(0).write_bytes(b"root")
            paths.exit_code(0).write_text("0\n", encoding="utf-8")
            # Mark subtrial 1 failed
            paths.exit_code(1).write_text("7\n", encoding="utf-8")

            status = refresh_run_status(run_dir)
            trial = load_trial_metadata(trial_dir)
            self.assertEqual(trial.jobs[0].state, "complete")
            self.assertEqual(trial.jobs[1].state, "failed")
            self.assertEqual(status.jobs_complete, 1)
            self.assertGreaterEqual(status.jobs_failed, 1)

    def test_wrapper_script_contains_basf2_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "job_0.sh"
            write_job_wrapper(
                wrapper_path=wrapper,
                sim_steer_file_path="/sim.py",
                recon_steer_file_path="/recon.py",
                decay_file_path="/decay.dec",
                sim_file_path="/sim.root",
                recon_file_path="/recon.root",
                log_file_path="/log.log",
                exit_code_path="/exit.txt",
                num_events=10,
                keep_sim=False,
                seed=99,
            )
            text = wrapper.read_text(encoding="utf-8")
            self.assertIn("basf2 \"/sim.py\"", text)
            self.assertIn("basf2 \"/recon.py\"", text)
            self.assertIn('rm -f "/sim.root"', text)
            self.assertIn("B2_RUN_SIM_SEED", text)


if __name__ == "__main__":
    unittest.main()
