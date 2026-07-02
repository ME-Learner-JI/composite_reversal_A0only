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


def synthetic_a0_wave(n=3):
    freq = np.arange(1.0, 201.0, 1.0)
    directions = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    f = freq.reshape(1, 1, -1, 1)
    theta = np.deg2rad(directions).reshape(1, -1, 1, 1)
    sample = np.arange(n, dtype=float).reshape(-1, 1, 1, 1)
    wave = 10.0 + 0.08 * f + 0.6 * np.cos(2.0 * theta) + 0.2 * np.sin(4.0 * theta) + 0.05 * sample
    return freq, directions, wave.astype(float), np.ones_like(wave, dtype=bool)


class Phase5A0OnlyTests(unittest.TestCase):
    def test_a0_feature_shapes_and_velocities_are_finite(self):
        from phase5_a0_utils import compute_a0_features

        freq, directions, wave, mask = synthetic_a0_wave(n=2)
        density = np.array([1550.0, 1600.0])
        stack = np.zeros((2, 10, 3), dtype=float)
        stack[:, :4, 0] = 0.125
        layer_count = np.array([4, 4])
        features = compute_a0_features(freq, directions, wave, mask, density, stack, layer_count)

        self.assertEqual(features["k"].shape, (2, 7, 200, 1))
        self.assertEqual(features["cp"].shape, (2, 7, 200, 1))
        self.assertEqual(features["cg"].shape, (2, 7, 200, 1))
        self.assertEqual(features["dk_df"].shape, (2, 7, 200, 1))
        self.assertEqual(features["d2k_df2"].shape, (2, 7, 200, 1))
        self.assertEqual(features["direction_residual"].shape, (2, 7, 200, 1))
        self.assertEqual(features["fourier_coefficients"].shape, (2, 200, 5))
        self.assertEqual(features["D_eff"].shape, (2, 7, 200, 1))
        self.assertTrue(np.all(np.isfinite(features["cp"][mask])))
        self.assertTrue(np.all(np.isfinite(features["cg"][mask])))
        self.assertTrue(np.all(np.isfinite(features["D_eff"][mask])))

        omega = 2.0 * np.pi * freq[0] * 1000.0
        expected_cp = omega / wave[0, 0, 0, 0]
        self.assertAlmostEqual(float(features["cp"][0, 0, 0, 0]), float(expected_cp), places=9)

    def test_fourier_coefficients_recover_simple_angular_signal(self):
        from phase5_a0_utils import angular_fourier_coefficients

        directions = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
        theta = np.deg2rad(directions)
        values = 3.0 + 2.0 * np.cos(2 * theta) - 0.5 * np.sin(2 * theta) + 0.75 * np.cos(4 * theta)
        coeff = angular_fourier_coefficients(values.reshape(1, 7, 1, 1), directions)
        self.assertEqual(coeff.shape, (1, 1, 5))
        self.assertAlmostEqual(float(coeff[0, 0, 0]), 3.0, places=8)
        self.assertAlmostEqual(float(coeff[0, 0, 1]), 2.0, places=8)
        self.assertAlmostEqual(float(coeff[0, 0, 2]), -0.5, places=8)
        self.assertAlmostEqual(float(coeff[0, 0, 3]), 0.75, places=8)

    def test_target_construction_c6_and_bending_d6(self):
        from phase5_a0_utils import bending_d6_targets, lamina_constrained_c6

        c9 = np.array([[100.0, 10.0, 14.0, 20.0, 8.0, 24.0, 5.0, 6.0, 10.0]])
        c6 = lamina_constrained_c6(c9)
        np.testing.assert_allclose(c6, [[100.0, 12.0, 22.0, 8.0, 5.0, 8.0]])

        cmat = np.zeros((1, 6, 6), dtype=float)
        cmat[0, 0, 0] = 100.0
        cmat[0, 0, 1] = cmat[0, 1, 0] = 10.0
        cmat[0, 1, 1] = 20.0
        cmat[0, 5, 5] = 7.0
        cmat[0, 2, 2] = 30.0
        cmat[0, 3, 3] = cmat[0, 4, 4] = 4.0
        stack = np.full((1, 10, 3), np.nan)
        stack[0, :2] = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
        d6, bnorm = bending_d6_targets(cmat, stack, np.array([2]))
        self.assertEqual(d6.shape, (1, 6))
        self.assertLess(float(bnorm[0]), 1e-12)
        self.assertGreater(float(d6[0, 0]), float(d6[0, 2]))

    def test_a0_polar_fourier_net_forward(self):
        from phase5_a0_models import A0PolarFourierNet

        model = A0PolarFourierNet(input_channels=5, direction_count=7, frequency_count=200, output_dim=9, d_model=24)
        x = torch.randn(4, 5, 7, 200)
        fourier = torch.randn(4, 200, 5)
        out = model(x, fourier)
        self.assertEqual(out.shape, (4, 9))

    def test_report_builder_with_mock_csv(self):
        from build_phase5_A0_only_report import build_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training").mkdir(parents=True)
            (root / "identifiability").mkdir(parents=True)
            (root / "training" / "A0_model_summary.csv").write_text(
                "target,model,input_config,split,macro_r2_mean,weak_r2_mean,risk_r2_mean,C6_mean_r2,D6_mean_r2\n"
                "full_C9,ridge,raw,grouped,0.1,0.02,0.03,,\n"
                "bending_D6,ridge,raw,grouped,0.5,,, ,0.5\n",
                encoding="utf-8",
            )
            (root / "identifiability" / "A0_identifiability_summary.csv").write_text(
                "target,rank_1e-3,condition_number,min_singular_value\nfull_C9,5,100,0.01\nbending_D6,6,10,0.1\n",
                encoding="utf-8",
            )
            payload = build_report(root)
            self.assertTrue((root / "phase5_A0_only_report.md").exists())
            self.assertTrue((root / "phase5_A0_only_report.json").exists())
            self.assertIn("recommendation", payload)


if __name__ == "__main__":
    unittest.main()
