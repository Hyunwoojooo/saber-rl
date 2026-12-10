import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launch
from protocol import ARMS, read_json, write_json


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.cell = "drawerclose_td3"
        self.folder = self.out / self.cell
        self.folder.mkdir()
        self.manifest = launch.verify_package()
        patcher = patch.object(launch, "OUT", self.out)
        patcher.start()
        self.addCleanup(patcher.stop)

    def mark_cpu_passed(self):
        directory = self.folder / "preflight"
        directory.mkdir()
        write_json(directory / "passed.json", {"cell": self.cell, "passed": True,
                                              "source_manifest_sha256": self.manifest})

    def mark_gpu_passed(self):
        write_json(self.folder / "gate.json", {"passed": True, "source_manifest_sha256": self.manifest,
                                             "environment": {"cuda": "13.0"}})

    def test_plans_are_three_complete_cohorts(self):
        for cell in launch.CELLS:
            plan = launch.plan(cell)
            self.assertEqual(plan["runs"], 30)
            self.assertEqual(plan["steps_per_run"], 2_000_000)
            self.assertEqual(plan["total_steps"], 60_000_000)
            self.assertEqual((plan["parallel"], plan["eval_every_steps"], plan["eval_episodes"]), (6, 10_000, 20))
            self.assertEqual(plan["jobs"], [{"seed": seed, "arm": arm} for seed in range(1, 11) for arm in ARMS])
        with self.assertRaisesRegex(ValueError, "Not in this handoff"):
            launch.plan("fpp_ddpg")

    @patch("run_matrix.run_workers")
    def test_skip_preflight_is_rejected(self, workers):
        for stage in ("smoke", "run"):
            with self.assertRaisesRegex(ValueError, "Required validation not passed"):
                launch.gpu_stage(self.cell, stage, self.manifest, "13.0")
        workers.assert_not_called()

    @patch("run_matrix.run_workers")
    def test_skip_smoke_is_rejected(self, workers):
        self.mark_cpu_passed()
        with self.assertRaisesRegex(ValueError, "gate.json"):
            launch.gpu_stage(self.cell, "run", self.manifest, "13.0")
        workers.assert_not_called()

    @patch("run_matrix.run_workers")
    def test_old_gate_and_existing_results_are_rejected(self, workers):
        self.mark_cpu_passed()
        self.mark_gpu_passed()
        with self.assertRaisesRegex(ValueError, "CUDA build"):
            launch.gpu_stage(self.cell, "run", self.manifest, "12.8")
        write_json(self.folder / "report.json", {"preserve": True})
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            launch.gpu_stage(self.cell, "run", self.manifest, "13.0")
        self.assertEqual(read_json(self.folder / "report.json"), {"preserve": True})
        workers.assert_not_called()

    @patch("run_matrix.report", return_value=True)
    @patch("run_matrix.run_workers", return_value=[])
    @patch("launch.require_idle_gpu")
    def test_only_selected_cell_is_dispatched(self, idle, workers, report):
        self.mark_cpu_passed()
        self.mark_gpu_passed()
        with patch("builtins.print"):
            launch.gpu_stage(self.cell, "run", self.manifest, "13.0")
        idle.assert_called_once()
        workers.assert_called_once_with(self.cell, "production")
        report.assert_called_once_with(self.cell, self.manifest)

    @patch("run_matrix.verify_smoke")
    @patch("run_matrix.run_workers", return_value=[(11, "random")])
    @patch("launch.require_idle_gpu")
    def test_failed_smoke_does_not_publish_gate(self, idle, workers, verify_smoke):
        self.mark_cpu_passed()
        with self.assertRaisesRegex(RuntimeError, "GPU smoke failed"):
            launch.gpu_stage(self.cell, "smoke", self.manifest, "13.0")
        idle.assert_called_once()
        workers.assert_called_once_with(self.cell, "smoke")
        verify_smoke.assert_not_called()
        self.assertFalse((self.folder / "gate.json").exists())
