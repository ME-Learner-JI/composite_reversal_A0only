import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Phase5ERobustnessTests(unittest.TestCase):
    def test_repeated_stratified_splits_are_disjoint_and_balanced(self):
        from make_phase5e_repeated_stratified_splits import make_repeated_stratified_splits

        rng = np.random.default_rng(123)
        c9 = rng.normal(size=(120, 9)).astype(np.float32)
        splits, report = make_repeated_stratified_splits(c9, repeat_count=3, seed=20260624)
        self.assertEqual(set(splits), {"stiffness_stratified_seed_1", "stiffness_stratified_seed_2", "stiffness_stratified_seed_3"})
        for split in splits.values():
            train = set(map(int, split["train"]))
            val = set(map(int, split["val"]))
            test = set(map(int, split["test"]))
            self.assertFalse(train & val)
            self.assertFalse(train & test)
            self.assertFalse(val & test)
            self.assertLess(abs(len(train) / 120.0 - 0.70), 0.20)
        self.assertIn("stiffness_stratified_seed_1", report)

    def test_learning_curve_gate_ignores_ood_rows(self):
        from run_phase5e_learning_curve_fixed_gate import learning_curve_gate

        rows = [
            {"split": "random_70_15_15", "train_size": "1500", "weak_r2": "0.20", "C13_r2": "0.21", "C23_r2": "0.22", "C33_r2": "0.23"},
            {"split": "random_70_15_15", "train_size": "2100", "weak_r2": "0.21", "C13_r2": "0.22", "C23_r2": "0.23", "C33_r2": "0.24"},
            {"split": "stiffness_stratified_interpolation_70_15_15", "train_size": "1500", "weak_r2": "0.30", "C13_r2": "0.25", "C23_r2": "0.25", "C33_r2": "0.25"},
            {"split": "stiffness_stratified_interpolation_70_15_15", "train_size": "2100", "weak_r2": "0.34", "C13_r2": "0.29", "C23_r2": "0.29", "C33_r2": "0.29"},
            {"split": "stiffness_grouped_70_15_15", "train_size": "2100", "weak_r2": "-99.0", "C13_r2": "-99", "C23_r2": "-99", "C33_r2": "-99"},
        ]
        verdict = learning_curve_gate(rows, leakage_free=True, repeated_stable=True)
        self.assertTrue(verdict["recommend_10000"])
        self.assertNotIn("stiffness_grouped_70_15_15", verdict["used_splits"])

    def test_multiview_mock_dataset_shape_and_shared_targets(self):
        from generate_phase5e_multiview_A0_dataset import generate_multiview_dataset

        with TemporaryDirectory() as tmp:
            result = generate_multiview_dataset(out_dir=tmp, samples=6, mock_safe=True, workers=1)
            self.assertEqual(result["wave_shape"], [6, 4, 7, 200, 1])
            path = Path(tmp) / "data" / "multiview_A0_dataset.npz"
            with np.load(path, allow_pickle=True) as npz:
                self.assertEqual(npz["wave_number_rad_per_m"].shape, (6, 4, 7, 200, 1))
                self.assertEqual(npz["stiffness_gpa"].shape, (6, 9))
                self.assertTrue(bool(np.asarray(npz["source_consistency_passed"]).item()))

    def test_report_builder_with_mock_outputs(self):
        from build_phase5e_report import build_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "report_logic_audit.json").write_text(json.dumps({"phase5d_report_logic_corrected": True}), encoding="utf-8")
            (root / "D_eff_consistent_ablation_report.json").write_text(json.dumps({"D_eff_gain_full_C9": 0.08, "potential_leakage": False}), encoding="utf-8")
            (root / "repeated_C9_validation_summary.csv").write_text(
                "model,input_config,split_category,macro_r2_mean,macro_r2_std,weak_r2_mean,weak_r2_std,risk_r2_mean,risk_r2_std,C13_r2_mean,C23_r2_mean,C33_r2_mean,C22_r2_mean\n"
                "ridge,combined_all,interpolation_stratified_repeated,0.70,0.01,0.36,0.02,0.48,0.02,0.31,0.32,0.33,0.94\n",
                encoding="utf-8",
            )
            (root / "learning_curve_fixed_gate_report.json").write_text(json.dumps({"recommend_10000": True}), encoding="utf-8")
            (root / "multiview_report.json").write_text(json.dumps({"status": "complete", "multi_view_improved_C13_C23_C33": True}), encoding="utf-8")
            payload = build_report(root)
            self.assertTrue((root / "phase5e_report.md").exists())
            self.assertTrue((root / "phase5e_report.json").exists())
            self.assertIn("recommendation", payload)

    def test_phase5e_scripts_do_not_default_to_fd_or_10000(self):
        from generate_phase5e_multiview_A0_dataset import build_arg_parser
        from run_phase5e_learning_curve_fixed_gate import build_arg_parser as lc_parser

        self.assertFalse(build_arg_parser().parse_args([]).mock_safe)
        self.assertFalse(lc_parser().parse_args([]).generate_10000)


if __name__ == "__main__":
    unittest.main()
