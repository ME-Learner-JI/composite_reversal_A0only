import inspect
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Phase5DValidationTests(unittest.TestCase):
    def test_phase5c_generation_defaults_do_not_run_finite_difference(self):
        from generate_phase5c_single_layup_A0_dataset import generate_single_layup_dataset

        sig = inspect.signature(generate_single_layup_dataset)
        self.assertIs(sig.parameters["run_finite_difference"].default, False)

    def test_resume_rebuilds_missing_derived_outputs(self):
        from generate_phase5c_single_layup_A0_dataset import generate_single_layup_dataset

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate_single_layup_dataset(out_dir=root, samples=5, mock_safe=True, run_finite_difference=False)
            feature_path = root / "features" / "single_layup_A0_features.npz"
            target_path = root / "targets" / "single_layup_targets.npz"
            feature_path.unlink()
            target_path.unlink()
            result = generate_single_layup_dataset(out_dir=root, samples=5, mock_safe=True, resume=True, rebuild_derived=True)
            self.assertFalse(result.get("skipped_existing", False))
            self.assertTrue(feature_path.exists())
            self.assertTrue(target_path.exists())

    def test_D_eff_feature_configs_have_expected_shapes(self):
        from phase5d_validation_utils import phase5d_feature_stack

        features = {
            "k": np.ones((4, 7, 200, 1), dtype=np.float32),
            "D_eff": np.ones((4, 7, 200, 1), dtype=np.float32) * 2,
            "cp": np.ones((4, 7, 200, 1), dtype=np.float32) * 3,
            "cg": np.ones((4, 7, 200, 1), dtype=np.float32) * 4,
            "dk_df": np.ones((4, 7, 200, 1), dtype=np.float32) * 5,
            "d2k_df2": np.ones((4, 7, 200, 1), dtype=np.float32) * 6,
            "angular_anisotropy_stats": np.ones((4, 200, 5), dtype=np.float32),
        }
        fourier = np.ones((4, 200, 5), dtype=np.float32)
        x, f = phase5d_feature_stack(features, fourier, "D_eff_only")
        self.assertEqual(x.shape, (4, 1, 7, 200))
        self.assertEqual(f.shape, (4, 200, 5))
        x2, _ = phase5d_feature_stack(features, fourier, "raw_fourier_no_D_eff")
        self.assertEqual(x2.shape, (4, 1, 7, 200))
        x3, _ = phase5d_feature_stack(features, fourier, "combined_all")
        self.assertGreater(x3.shape[1], x2.shape[1])

    def test_permutation_reduces_r2_for_perfect_signal(self):
        from audit_phase5d_D_eff import permutation_r2_drop

        x = np.arange(30, dtype=float).reshape(-1, 1)
        y = x.copy()
        result = permutation_r2_drop(x, y, seed=123)
        self.assertGreater(result["baseline_r2"], 0.95)
        self.assertLess(result["target_permutation_r2"], 0.5)

    def test_validation_report_builder_with_mock_outputs(self):
        from build_phase5d_report import build_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "code_output_audit.json").write_text(json.dumps({"code_feasible": True}), encoding="utf-8")
            (root / "D_eff_audit_report.json").write_text(json.dumps({"potential_leakage": False, "D_eff_full_C9_gain": 0.1}), encoding="utf-8")
            (root / "split_audit_report.json").write_text(json.dumps({"stiffness_grouped_is_extreme_ood": True}), encoding="utf-8")
            (root / "C9_validation_summary.csv").write_text(
                "target,model,input_config,split,macro_r2_mean,weak_r2_mean,risk_r2_mean,C13_r2_mean,C23_r2_mean,C33_r2_mean,C22_r2_mean\n"
                "full_C9,ridge,combined_all,stiffness_stratified_interpolation_70_15_15,0.6,0.22,0.3,0.2,0.21,0.22,0.8\n",
                encoding="utf-8",
            )
            (root / "learning_curve_results.csv").write_text(
                "target,model,input_config,split,train_size,macro_r2,weak_r2\n"
                "full_C9,ridge,raw,random_70_15_15,500,0.3,0.1\n"
                "full_C9,ridge,raw,random_70_15_15,2100,0.5,0.2\n",
                encoding="utf-8",
            )
            payload = build_report(root)
            self.assertTrue((root / "phase5d_report.md").exists())
            self.assertTrue((root / "phase5d_report.json").exists())
            self.assertIn("recommendation", payload)


if __name__ == "__main__":
    unittest.main()
