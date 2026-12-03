"""Completed-cohort publication guards; no simulator, trainer or new training."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sac_seed_extension_results import (
    BASELINE_SOURCE, SOURCE, LOSS_FIELDS, METRICS, PUBLICATIONS, append_drawerclose_baselines,
    append_method, comparison_groups, make_readme,
    require_complete, require_complete_her, scan_training_csv, source_directories, summarize,
)
from export_local_experiments import write_json
from sac_results import curve


def completed():
    return {"status": "completed", "seeds": {
        str(s): {"status": "completed", "exit_code": 0, "step": 2000000, "nonfinite_loss": []}
        for s in range(6, 11)}}


def rows(method="her"):
    return [{"method": method, "seed": s, **{k: 0.0 for k in METRICS}, "hit90": None}
            for s in range(1, 11)]


class PublicationTests(unittest.TestCase):
    def test_five_new_her_seeds_required(self):
        require_complete_her(completed())
        for key, value in (("status", "running"), ("step", 1990000), ("exit_code", 1),
                           ("nonfinite_loss", ["critic"])):
            state = completed()
            state["seeds"]["8"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_complete_her(state)

    def test_missing_completion_rejected(self):
        state = completed()
        del state["seeds"]["8"]
        with self.assertRaises(ValueError):
            require_complete_her(state)

    def test_three_cohorts_without_paired_ci(self):
        report = summarize(rows())
        self.assertEqual(report["comparisons"], {})
        self.assertEqual(report["published_methods"], ["her"])
        self.assertEqual([r["n"] for r in report["aggregates"]], [5, 5, 10])

    def test_drawerclose_her_readme_uses_its_own_task_and_results(self):
        values = rows()
        for row in values[5:]:
            row["hit90"] = 30000
        report = summarize(values, task="drawer_close")
        text = make_readme(report, {"exported_utc": "2026-11-26"}, {"finished_utc": "2026-11-25"})
        self.assertIn("# DrawerClose SAC: HER Seed Extension", text)
        self.assertIn("5/5 new seeds reach Hit90 at least once and 5/5 finish with zero success", text)
        self.assertIn("../drawer_close_sac_her_saber_hgr_per_2m/README.md", text)
        self.assertIn("verify --task drawer_close", text)
        self.assertNotIn("DrawerOpen", text)
        self.assertEqual(report["comparisons"], {})

    def test_other_methods_not_exported_even_if_completed(self):
        values = rows()
        values.append({**values[-1], "method": "saber"})
        with self.assertRaises(ValueError):
            summarize(values)

    def test_zero_success_not_dropped(self):
        values = rows()
        values[5]["auc"] = 1.0
        report = summarize(values)
        self.assertEqual(report["aggregates"][1]["auc_mean"], 0.2)
        self.assertEqual(report["aggregates"][1]["auc_sd"], 5 ** -0.5)
        with self.assertRaises(ValueError):
            summarize(values[:7] + values[8:])

    def test_duplicate_seed_rejected(self):
        values = rows()
        values[-1] = copy.deepcopy(values[-2])
        with self.assertRaises(ValueError):
            summarize(values)

    def test_complete_saber_enables_three_paired_cohorts(self):
        report = summarize(rows() + rows("saber"), ("her", "saber"))
        self.assertEqual(report["new_completed_runs"], 10)
        self.assertEqual(report["historical_reference_runs"], 10)
        self.assertEqual(report["published_methods"], ["her", "saber"])
        for cohort, n in (("historical_1_5", 5), ("extension_6_10", 5), ("pooled_1_10", 10)):
            value = report["comparisons"][cohort]["auc"]
            self.assertEqual(value["n"], n)
            self.assertEqual(value["ci95"], [0.0, 0.0])
            self.assertEqual(value["seed_differences"], [0.0] * n)

    def test_drawerclose_saber_readme_preserves_cohort_direction(self):
        values = rows() + rows("saber")
        for row in values:
            if (row["method"], row["seed"]) == ("her", 4):
                row["auc"] = 0.9
            if (row["method"], row["seed"]) == ("saber", 9):
                row.update(auc=0.7, final=1.0)
        report = summarize(values, ("her", "saber"), task="drawer_close")
        text = make_readme(report, {"exported_utc": "2026-11-27", "saber_finished_utc": "2026-11-27"}, {})
        self.assertIn("# DrawerClose SAC: HER and SABER Seed Extensions", text)
        self.assertIn("+0.140000 in seeds 6-10 and -0.020000 in seeds 1-10", text)
        self.assertIn("seed 9 (+0.700000)", text)
        self.assertIn("verify --task drawer_close", text)
        self.assertNotIn("DrawerOpen", text)
        self.assertNotIn("0.700 and Hit90 coverage 7/10", text)

    def test_drawerclose_baselines_cannot_be_appended_separately(self):
        for method in ("hgr", "per"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "append-drawerclose-baselines"):
                append_method(Path("/nonexistent"), method, task="drawer_close")

    def test_drawerclose_joint_append_checks_both_methods_before_export(self):
        experiment, artifact = PUBLICATIONS["drawer_close"]
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder) / "workspace"
            repo = Path(folder) / "publication"
            root = repo / artifact
            write_json(root / "provenance.json", {"published_methods": ["her", "saber"]})
            for name in ("protocol.json", "provenance/her_completion.json", "provenance/saber_completion.json"):
                write_json(root / name, {})
            per = completed()
            per["seeds"]["9"]["status"] = "running"
            write_json(workspace / experiment / "outputs/queue_status.json",
                       {"status": "completed", "current_arm": None, "arms": {"hgr": completed(), "per": per}})
            with patch("sac_seed_extension_results.verify"), patch("sac_seed_extension_results.export_method") as exporter:
                with self.assertRaisesRegex(ValueError, "Invalid completion record"):
                    append_drawerclose_baselines(workspace, repo)
                exporter.assert_not_called()

    def test_drawerclose_four_method_readme_uses_drawerclose_results(self):
        methods = ("her", "saber", "hgr", "per")
        values = [row for method in methods for row in rows(method)]
        for row in values:
            if row["method"] == "per":
                row["auc"] = 0.4 if row["seed"] <= 5 else 0.1
        report = summarize(values, methods, task="drawer_close")
        text = make_readme(report, {"exported_utc": "2026-12-03", "per_finished_utc": "2026-11-29"}, {})
        self.assertIn("# DrawerClose SAC: Completed HER, SABER, HGR and PER", text)
        self.assertIn("ten completed HGR and PER executions", text)
        self.assertIn("0.400000 on seeds 1-5 and 0.100000 on seeds 6-10", text)
        self.assertIn("The pooled mean is 0.250000", text)
        self.assertNotIn("DrawerOpen", text)
        self.assertNotIn("final success 1.0 in all ten runs", text)

    def test_missing_or_duplicate_saber_seed_rejected(self):
        values = rows() + rows("saber")
        for bad in (values[:-1], values[:-1] + [values[-2]]):
            with self.assertRaises(ValueError):
                summarize(bad, ("her", "saber"))

    def test_hgr_and_per_not_authorized_by_saber_append(self):
        for method in ("hgr", "per"):
            with self.assertRaises(ValueError):
                summarize(rows() + rows(method), ("her", method))

    def test_hgr_append_requires_all_ten_seeds(self):
        values = rows() + rows("saber") + rows("hgr")
        report = summarize(values, ("her", "saber", "hgr"))
        self.assertEqual(report["new_completed_runs"], 15)
        self.assertEqual(report["historical_reference_runs"], 15)
        self.assertEqual(len(report["aggregates"]), 9)
        for bad in (values[:-1], values[:-1] + [values[-2]]):
            with self.assertRaises(ValueError):
                summarize(bad, ("her", "saber", "hgr"))

    def test_hgr_publication_does_not_enable_per(self):
        values = rows() + rows("saber") + rows("hgr")
        with self.assertRaises(ValueError):
            summarize(values + rows("per"), ("her", "saber", "hgr"))
        with self.assertRaises(ValueError):
            append_method(Path("/nonexistent"), "pal")

    def test_explicit_per_publication_requires_all_ten_seeds(self):
        values = rows() + rows("saber") + rows("hgr") + rows("per")
        report = summarize(values, ("her", "saber", "hgr", "per"))
        self.assertEqual(report["new_completed_runs"], 20)
        self.assertEqual(report["historical_reference_runs"], 20)
        self.assertEqual(len(report["aggregates"]), 12)
        self.assertEqual(len(report["runs"]), 40)
        for bad in (values[:-1], values[:-1] + [values[-2]]):
            with self.assertRaises(ValueError):
                summarize(bad, ("her", "saber", "hgr", "per"))

    def test_per_preserves_existing_comparisons_and_seed_pairing(self):
        values = rows() + rows("saber") + rows("hgr") + rows("per")
        for row in values:
            row["auc"] = row["seed"] / {"her": 100, "saber": 50, "hgr": 25, "per": 20}[row["method"]]
        old = summarize([r for r in values if r["method"] != "per"], ("her", "saber", "hgr"))
        report = summarize(values[::-1], ("her", "saber", "hgr", "per"))
        self.assertEqual(report["comparisons"], old["comparisons"])
        self.assertEqual(report["baseline_comparisons"]["saber_minus_hgr"],
                         old["baseline_comparisons"]["saber_minus_hgr"])
        groups = comparison_groups(report)
        self.assertEqual(set(groups), {"saber_minus_her", "saber_minus_hgr", "saber_minus_per"})
        per = groups["saber_minus_per"]["pooled_1_10"]["auc"]
        self.assertAlmostEqual(per["mean_difference"], -.165)
        self.assertEqual(per["positive_pairs"], 0)
        for seed, diff in enumerate(per["seed_differences"], 1):
            self.assertAlmostEqual(diff, -.03 * seed)

    def test_per_uses_already_published_baseline_source(self):
        self.assertEqual(source_directories(("her", "saber", "hgr", "per")),
                         source_directories(("her", "saber", "hgr")))

    def test_per_bootstrap_preserves_predeclared_adjustment(self):
        import numpy as np
        values = rows() + rows("saber") + rows("hgr") + rows("per")
        diffs = np.asarray([-.13, -.84, -.77, -.02, .02, -.10, -.03, -.72, .16, -.29])
        for row in values:
            row["auc"] = .16 - (diffs[row["seed"] - 1] if row["method"] == "per" else 0)
        report = summarize(values, ("her", "saber", "hgr", "per"))
        result = report["baseline_comparisons"]["saber_minus_per"]["pooled_1_10"]["auc"]
        ids = np.random.default_rng(2027).integers(0, 10, size=(10000, 10))
        means = diffs[ids].mean(axis=1)
        np.testing.assert_allclose(result["ci95"], np.quantile(means, [.025, .975]), atol=1e-12)
        np.testing.assert_allclose(result["ci_bonferroni_three"], np.quantile(means, [.05/6, 1-.05/6]), atol=1e-12)

    def test_zero_per_success_is_retained(self):
        report = summarize(rows() + rows("saber") + rows("hgr") + rows("per"), ("her", "saber", "hgr", "per"))
        pooled = report["baseline_comparisons"]["saber_minus_per"]["pooled_1_10"]["auc"]
        self.assertEqual(pooled["n"], 10)
        self.assertEqual(pooled["ci95"], [0.0, 0.0])

    def test_per_cannot_skip_preceding_publication_methods(self):
        for methods in (("per",), ("her", "per"), ("her", "saber", "per")):
            with self.subTest(methods=methods), self.assertRaises(ValueError):
                summarize([r for method in methods for r in rows(method)], methods)

    def test_hgr_source_family_is_explicit(self):
        self.assertEqual(source_directories(("her", "saber")), {"her_saber": SOURCE})
        self.assertEqual(source_directories(("her", "saber", "hgr")),
                         {"her_saber": SOURCE, "hgr_per": BASELINE_SOURCE})

    def test_hgr_contrast_preserves_her_results_and_sign(self):
        values = rows() + rows("saber") + rows("hgr")
        for row in values:
            row["auc"] = row["seed"] / {"her": 100, "saber": 50, "hgr": 25}[row["method"]]
        old = summarize([r for r in values if r["method"] != "hgr"], ("her", "saber"))
        report = summarize(values[::-1], ("her", "saber", "hgr"))
        self.assertEqual(report["comparisons"], old["comparisons"])
        groups = comparison_groups(report)
        self.assertEqual(set(groups), {"saber_minus_her", "saber_minus_hgr"})
        result = groups["saber_minus_hgr"]["pooled_1_10"]["auc"]
        self.assertAlmostEqual(result["mean_difference"], -.11)
        self.assertEqual(result["positive_pairs"], 0)
        for seed, diff in enumerate(result["seed_differences"], 1):
            self.assertAlmostEqual(diff, -seed / 50)

    def test_hgr_bootstrap_retains_three_comparison_adjustment(self):
        import numpy as np
        values = rows() + rows("saber") + rows("hgr")
        diffs = np.asarray([.01, -.66, -.80, .08, .08, .07, .01, -.59, -.03, -.14])
        for row in values:
            row["auc"] = .9 - (diffs[row["seed"] - 1] if row["method"] == "hgr" else 0)
        report = summarize(values, ("her", "saber", "hgr"))
        result = report["baseline_comparisons"]["saber_minus_hgr"]["pooled_1_10"]["auc"]
        ids = np.random.default_rng(2027).integers(0, 10, size=(10000, 10))
        means = diffs[ids].mean(axis=1)
        np.testing.assert_allclose(result["ci95"], np.quantile(means, [.025, .975]), atol=1e-12)
        np.testing.assert_allclose(result["ci_bonferroni_three"], np.quantile(means, [.05/6, 1-.05/6]), atol=1e-12)

    def test_zero_hgr_success_is_retained(self):
        report = summarize(rows() + rows("saber") + rows("hgr"), ("her", "saber", "hgr"))
        pooled = report["baseline_comparisons"]["saber_minus_hgr"]["pooled_1_10"]["auc"]
        self.assertEqual(pooled["n"], 10)
        self.assertEqual(pooled["ci95"], [0.0, 0.0])

    def test_pairing_uses_seed_and_saber_minus_her_direction(self):
        values = rows() + rows("saber")
        for row in values:
            row["auc"] = row["seed"] / (100 if row["method"] == "saber" else 200)
        expected = summarize(values, ("her", "saber"))
        self.assertEqual(expected, summarize(values[::-1], ("her", "saber")))
        value = expected["comparisons"]["pooled_1_10"]["auc"]
        self.assertAlmostEqual(value["mean_difference"], .0275)
        self.assertEqual(value["positive_pairs"], 10)
        for seed, difference in enumerate(value["seed_differences"], 1):
            self.assertAlmostEqual(difference, seed / 200)

    def test_bootstrap_matches_predeclared_single_metric_calculation(self):
        import numpy as np
        values = rows() + rows("saber")
        diffs = np.asarray([-.1, .1, 0, .03, .04, -.02, .09, 0, -.21, .22])
        for row in values:
            row["auc"] = .3 + (diffs[row["seed"] - 1] if row["method"] == "saber" else 0)
        report = summarize(values, ("her", "saber"))
        value = report["comparisons"]["pooled_1_10"]["auc"]
        indices = np.random.default_rng(2027).integers(0, 10, size=(10000, 10))
        means = diffs[indices].mean(axis=1)
        np.testing.assert_allclose(value["ci95"], np.quantile(means, [.025, .975]), atol=1e-12)
        np.testing.assert_allclose(value["ci_bonferroni_three"], np.quantile(means, [.05/6, 1-.05/6]), atol=1e-12)
        self.assertLessEqual(value["ci_bonferroni_three"][0], value["ci95"][0])
        self.assertGreaterEqual(value["ci_bonferroni_three"][1], value["ci95"][1])

    def test_saber_completion_required_without_performance_filter(self):
        state = completed()
        require_complete(state)
        state["seeds"]["8"]["status"] = "running"
        with self.assertRaises(ValueError):
            require_complete(state)

    def test_exact_evaluation_grid(self):
        values = [{"step": s, "eval/env_success_mean": 0.0} for s in range(10000, 2000001, 10000)]
        self.assertEqual(len(curve(values)), 200)
        for bad in (values[:-1], values + [values[-1]], values[::-1]):
            with self.assertRaises(ValueError):
                curve(bad)

    def test_nonfinite_training_losses_are_not_sanitized_away(self):
        fields = ["step", "runtime/total_sec", "eval/env_success_mean", *LOSS_FIELDS]
        base = {"step": 2000000, "runtime/total_sec": 100.0, "eval/env_success_mean": "",
                **{k: 1.0 for k in LOSS_FIELDS}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.csv"
            for key, value in (("loss/critic", "nan"), ("loss/actor", "inf"), ("sac/alpha", "0")):
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow({**base, key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    scan_training_csv(path)

    def test_training_reset_rejected(self):
        fields = ["step", "runtime/total_sec", "eval/env_success_mean", *LOSS_FIELDS]
        base = {"step": 10000, "runtime/total_sec": 100.0, "eval/env_success_mean": "",
                **{k: 1.0 for k in LOSS_FIELDS}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.csv"
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows([base, {**base, "step": 5000}])
            with self.assertRaises(ValueError):
                scan_training_csv(path)


if __name__ == "__main__":
    unittest.main()
