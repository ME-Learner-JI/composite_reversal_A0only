import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion import solver  # noqa: E402


class MatlabCompatibleTraceTests(unittest.TestCase):
    def test_trace_modes_returns_root_index_for_assigned_roots(self):
        wave_number_all = np.array(
            [
                [1.0, 2.0],
                [1.1, 2.1],
                [1.2, 2.2],
            ],
            dtype=np.complex128,
        )
        mode_shapes_raw = np.zeros((3, 2, 3), dtype=np.complex128)
        mode_shapes_raw[:, 0, :] = np.array([[1.0], [0.0], [0.0]], dtype=np.complex128)
        mode_shapes_raw[:, 1, :] = np.array([[0.0], [1.0], [0.0]], dtype=np.complex128)
        freq_hz = np.array([1.0e3, 2.0e3, 3.0e3], dtype=float)
        omega = 2.0 * np.pi * freq_hz

        wave_number, root_index, mode_shape_d = solver.trace_modes(
            wave_number_all,
            mode_shapes_raw,
            freq_hz,
            omega,
            min_real_wavenumber=0.1,
            angle_threshold_deg=5.0,
            match_tolerance=0.5,
        )

        self.assertEqual(wave_number.shape, (3, 2))
        self.assertEqual(root_index.shape, (3, 2))
        self.assertEqual(mode_shape_d.shape, (3, 2, 3))
        np.testing.assert_allclose(np.real(wave_number), wave_number_all)

    def test_trace_modes_uses_greedy_assignment_like_matlab(self):
        cost = np.array(
            [
                [0.2, 0.1],
                [0.15, 0.3],
            ],
            dtype=float,
        )

        pairs = solver.greedy_assign(cost, max_cost=1.25)

        self.assertEqual(pairs, [(0, 1), (1, 0)])


class MatlabCompatibleGroupVelocityTests(unittest.TestCase):
    def test_compute_group_velocity_uses_local_curve_derivative(self):
        omega = 2.0 * np.pi * np.array([1.0e3, 2.0e3, 3.0e3], dtype=float)
        k = np.array([[10.0], [20.0], [30.0]], dtype=np.complex128)

        group = solver.compute_group_velocity(omega, k)

        expected = (omega[1] - omega[0]) / 10.0
        np.testing.assert_allclose(np.real(group[:, 0]), expected)


if __name__ == "__main__":
    unittest.main()
