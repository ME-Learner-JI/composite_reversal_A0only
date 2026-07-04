import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Phase5CSingleLayupA0Tests(unittest.TestCase):
    def test_generator_writes_fixed_single_layup_dataset_and_targets(self):
        from generate_phase5c_single_layup_A0_dataset import generate_single_layup_dataset
        from phase5_a0_utils import bending_d6_targets, lamina_constrained_c6

        with TemporaryDirectory() as tmp:
            result = generate_single_layup_dataset(
                out_dir=tmp,
                samples=6,
                layup="0,45,-45,90,90,-45,45,0",
                ply_thickness_mm=0.125,
                material_space="free_C9",
                directions=(0, 15, 30, 45, 60, 75, 90),
                freq_start=1,
                freq_end=200,
                freq_step=1,
                workers=1,
                resume=False,
                mock_safe=True,
                run_finite_difference=False,
            )
            self.assertEqual(result["samples"], 6)

            root = Path(tmp)
            data_path = root / "data" / "single_layup_A0_D7_dataset.npz"
            feature_path = root / "features" / "single_layup_A0_features.npz"
            target_path = root / "targets" / "single_layup_targets.npz"
            split_path = root / "splits" / "single_layup_splits.json"
            self.assertTrue(data_path.exists())
            self.assertTrue(feature_path.exists())
            self.assertTrue(target_path.exists())
            self.assertTrue(split_path.exists())

            with np.load(data_path, allow_pickle=True) as data:
                wave = np.asarray(data["wave_number_rad_per_m"])
                stack = np.asarray(data["stack"], dtype=float)
                layer_count = np.asarray(data["layer_count"], dtype=int)
                full_c9 = np.asarray(data["stiffness_gpa"], dtype=float)
                full_mat = np.asarray(data["stiffness_matrix_gpa"], dtype=float)
                self.assertEqual(wave.shape, (6, 7, 200, 1))
                self.assertEqual([str(x) for x in data["mode_labels"]], ["A0"])
                np.testing.assert_allclose(data["directions_deg"], [0, 15, 30, 45, 60, 75, 90])
                np.testing.assert_allclose(data["frequency_khz"], np.arange(1, 201))
                for row in stack:
                    np.testing.assert_allclose(row[:8], stack[0, :8])
                self.assertTrue(np.all(layer_count == 8))
                for matrix in full_mat:
                    np.testing.assert_allclose(matrix, matrix.T)
                    self.assertGreater(float(np.min(np.linalg.eigvalsh(matrix))), 0.0)

            with np.load(feature_path, allow_pickle=True) as features:
                self.assertEqual(features["angular_anisotropy_stats"].shape, (6, 200, 5))
                self.assertEqual(features["fourier_coefficients"].shape, (6, 200, 5))

            with np.load(target_path, allow_pickle=True) as targets:
                np.testing.assert_allclose(targets["full_C9"], full_c9)
                np.testing.assert_allclose(targets["lamina_constrained_C6"], lamina_constrained_c6(full_c9))
                expected_d6, _ = bending_d6_targets(full_mat, stack, layer_count)
                np.testing.assert_allclose(targets["bending_D6"], expected_d6)

            splits = json.loads(split_path.read_text(encoding="utf-8"))
            for split_name, split in splits.items():
                train = set(split["train"])
                val = set(split["val"])
                test = set(split["test"])
                self.assertFalse(train & val, split_name)
                self.assertFalse(train & test, split_name)
                self.assertFalse(val & test, split_name)

    def test_lamina_material_space_enforces_transverse_isotropy_targets(self):
        from generate_phase5c_single_layup_A0_dataset import build_material_plan

        plan = build_material_plan(samples=8, material_space="lamina_C6", seed=123)
        c = plan["stiffness_gpa"]
        self.assertTrue(np.allclose(c[:, 1], c[:, 2], rtol=1e-5, atol=1e-5))
        self.assertTrue(np.allclose(c[:, 7], c[:, 8], rtol=1e-5, atol=1e-5))

    def test_phase5c_physics_loss_forward_backward(self):
        from run_phase5c_single_layup_training import phase5c_physics_loss

        pred = torch.tensor(
            [[120.0, 5.0, 5.2, 11.0, 3.5, 10.5, 3.2, 4.5, 4.7]],
            dtype=torch.float32,
            requires_grad=True,
        )
        true = pred.detach().clone()
        d_true = torch.randn(1, 6)
        stack = torch.tensor(
            [[0.125, 0.0, 1.0], [0.125, 45.0, 1.0], [0.125, -45.0, 1.0], [0.125, 90.0, 1.0]],
            dtype=torch.float32,
        )
        loss, parts = phase5c_physics_loss(
            pred,
            true,
            d_true,
            stack,
            lambda_d=0.1,
            lambda_spd=0.01,
            lambda_lamina_prior=0.01,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("spd_penalty", parts)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.all(torch.isfinite(pred.grad)))

    def test_report_builder_writes_phase5c_report(self):
        from build_phase5c_single_layup_report import build_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training").mkdir(parents=True)
            (root / "identifiability").mkdir(parents=True)
            (root / "features").mkdir(parents=True)
            (root / "data").mkdir(parents=True)
            (root / "training" / "model_summary.csv").write_text(
                "target,model,input_config,split,macro_r2_mean,weak_r2_mean,C22_r2_mean,C12_r2_mean,C13_r2_mean,C23_r2_mean,C33_r2_mean,D6_mean_r2_mean,C6_mean_r2_mean\n"
                "full_C9,ridge,raw_k,random_70_15_15,0.72,0.31,0.28,0.2,0.1,0.18,0.21,,\n"
                "bending_D6,ridge,raw_k,random_70_15_15,0.95,,,,,,,,0.95,\n",
                encoding="utf-8",
            )
            (root / "training" / "physics_constraint_results.csv").write_text(
                "target,model,input_config,split,macro_r2,weak_r2\nfull_C9,A0PolarFourierNet,k_cp_cg_derivatives,random_70_15_15,0.75,0.34\n",
                encoding="utf-8",
            )
            (root / "training" / "single_target_probe_results.csv").write_text(
                "target,model,input_config,split,macro_r2\nC23,ridge,k_cp_cg_derivatives,random_70_15_15,0.4\n",
                encoding="utf-8",
            )
            (root / "identifiability" / "finite_difference_summary.csv").write_text(
                "target,rank_1e-3,condition_number,min_singular_value,C12_C13_cosine,C23_C33_cosine\nfull_C9,9,100,0.01,0.2,0.3\n",
                encoding="utf-8",
            )
            payload = build_report(root)
            self.assertTrue((root / "phase5c_single_layup_A0_C9_report.md").exists())
            self.assertTrue((root / "phase5c_single_layup_A0_C9_report.json").exists())
            self.assertIn("answers", payload)
            self.assertIn("recommendation", payload)


if __name__ == "__main__":
    unittest.main()
