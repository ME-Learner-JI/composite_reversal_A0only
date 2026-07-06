import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _mock_c9(n=60):
    rng = np.random.default_rng(123)
    c9 = np.column_stack(
        [
            np.linspace(80, 180, n),
            rng.uniform(5, 25, n),
            rng.uniform(5, 25, n),
            rng.uniform(8, 35, n),
            rng.uniform(3, 20, n),
            rng.uniform(8, 35, n),
            rng.uniform(3, 9, n),
            rng.uniform(3, 9, n),
            rng.uniform(3, 9, n),
        ]
    )
    return c9.astype(np.float32)


class Phase5DSingleLayupC9Tests(unittest.TestCase):
    def test_split_audit_detects_test_outside_train_range(self):
        from phase5d_single_layup_utils import audit_split_distribution

        c9 = _mock_c9(30)
        split = {
            "train": np.arange(0, 20),
            "val": np.arange(20, 25),
            "test": np.arange(25, 30),
        }
        rows, report = audit_split_distribution(c9, split)
        self.assertTrue(rows)
        self.assertGreater(report["outside_train_range_parameter_count"], 0)
        self.assertTrue(any(row["test_outside_train_range"] for row in rows if row["parameter"] == "C11"))

    def test_stratified_interpolation_split_has_no_overlap_and_less_extreme_test(self):
        from phase5d_single_layup_utils import make_stiffness_stratified_interpolation_split

        c9 = _mock_c9(90)
        split = make_stiffness_stratified_interpolation_split(c9, seed=7)
        train, val, test = map(set, (split["train"], split["val"], split["test"]))
        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)
        self.assertEqual(len(train | val | test), 90)
        train_c11 = c9[split["train"], 0]
        test_c11 = c9[split["test"], 0]
        self.assertLessEqual(float(test_c11.min()), float(train_c11.max()))
        self.assertGreaterEqual(float(test_c11.max()), float(train_c11.min()))

    def test_c9_combination_targets_are_correct(self):
        from phase5d_single_layup_utils import c9_combination_targets

        c9 = np.array([[100, 10, 14, 20, 8, 24, 5, 6, 7]], dtype=np.float32)
        combo, names = c9_combination_targets(c9)
        self.assertEqual(names, ["C12_plus_C13", "C12_minus_C13", "C23_plus_C33", "C23_minus_C33"])
        np.testing.assert_allclose(combo, [[24, -4, 32, -16]])

    def test_standardized_d6_residual_uses_train_std(self):
        from phase5d_single_layup_utils import standardized_auxiliary_residual

        pred = np.array([[2.0, 4.0], [3.0, 8.0]], dtype=float)
        true = np.array([[1.0, 2.0], [1.0, 4.0]], dtype=float)
        train = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], dtype=float)
        residual = standardized_auxiliary_residual(pred, true, train)
        expected_std = np.std(train, axis=0, keepdims=True)
        np.testing.assert_allclose(residual, (pred - true) / expected_std)

    def test_learning_curve_rows_include_requested_train_sizes(self):
        from phase5d_single_layup_utils import build_learning_curve_plan

        plan = build_learning_curve_plan(train_sizes=[10, 20], models=["ridge"], inputs=["raw_k"], splits=["random"])
        self.assertEqual(len(plan), 2)
        self.assertEqual({row["train_size"] for row in plan}, {10, 20})

    def test_multi_layup_smoke_metadata_shapes(self):
        from phase5d_single_layup_utils import multi_layup_smoke_metadata

        payload = multi_layup_smoke_metadata(sample_count=50, frequency_count=200, direction_count=7)
        self.assertEqual(payload["expected_wave_shape_per_layup"], [50, 7, 200, 1])
        self.assertEqual(payload["expected_multi_view_shape"], [50, 4, 7, 200, 1])
        self.assertEqual(len(payload["layups"]), 4)

    def test_report_builder_runs_with_mock_csv(self):
        from build_phase5d_report import build_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "split_audit").mkdir(parents=True)
            (root / "split_audit" / "split_audit_report.json").write_text(
                json.dumps({"outside_train_range_parameter_count": 3, "stiffness_grouped_is_extreme_ood": True}),
                encoding="utf-8",
            )
            (root / "learning_curve_results.csv").write_text(
                "target,model,input_config,split,train_size,macro_r2,weak_r2,C13_r2,C23_r2,C33_r2\n"
                "full_C9,ridge,raw_k,random_70_15_15,500,0.3,0.1,0.0,0.1,0.2\n"
                "full_C9,ridge,raw_k,random_70_15_15,2100,0.6,0.3,0.2,0.25,0.3\n",
                encoding="utf-8",
            )
            (root / "C9_model_summary.csv").write_text(
                "target,model,input_config,split,macro_r2_mean,weak_r2_mean,risk_r2_mean,C13_r2_mean,C23_r2_mean,C33_r2_mean,C22_r2_mean\n"
                "full_C9,ridge,combined_all,stiffness_stratified_interpolation_70_15_15,0.55,0.22,0.35,0.2,0.21,0.2,0.8\n",
                encoding="utf-8",
            )
            (root / "single_target_probe_summary.csv").write_text(
                "target,model,input_config,split,macro_r2_mean\nC13,ridge,combined_all,random_70_15_15,0.3\n",
                encoding="utf-8",
            )
            (root / "target_parameterization_results.csv").write_text(
                "parameterization,macro_r2,weak_r2,C23_r2,C33_r2\nC9_plus_combinations,0.57,0.24,0.23,0.22\n",
                encoding="utf-8",
            )
            payload = build_report(root)
            self.assertTrue((root / "phase5d_report.md").exists())
            self.assertTrue((root / "phase5d_report.json").exists())
            self.assertIn("recommendation", payload)


if __name__ == "__main__":
    unittest.main()
