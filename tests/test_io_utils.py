import csv
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion.io_utils import save_csv, save_mat  # noqa: E402


class SaveCsvCoverageTests(unittest.TestCase):
    def test_save_csv_exports_matlab_style_curve_columns(self):
        result = {
            "direction_deg": 20.0,
            "frequency_vector_hz": np.array([1.0e3, 2.0e3], dtype=float),
            "wave_number_rad_per_m": np.array([[10.0], [20.0]], dtype=np.complex128),
            "phase_velocity_m_per_s": np.array([[1000.0], [2000.0]], dtype=np.complex128),
            "group_velocity_m_per_s": np.array([[900.0], [np.nan]], dtype=np.complex128),
            "mode_labels": np.array(["S0"], dtype=object),
            "mode_families": np.array(["S"], dtype=object),
            "mode_point_labels": np.array([["S0"], ["S0"]], dtype=object),
            "mode_point_orders": np.array([[0.0], [0.0]], dtype=float),
            "mode_backward_mask": np.zeros((2, 1), dtype=bool),
        }
        out_dir = PROJECT_ROOT / "outputs" / "test_artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"matlab_style_curve_export_{uuid.uuid4().hex}.csv"

        save_csv(out_path, result)

        with out_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertNotIn("velocity_outlier", rows[0])
        self.assertEqual(rows[0]["direction_deg"], "20.0")
        self.assertEqual(rows[0]["mode_id"], "1")

    def test_save_csv_writes_all_directions_for_multi_direction_result(self):
        base_direction = {
            "frequency_vector_hz": np.array([1.0e3, 2.0e3], dtype=float),
            "wave_number_rad_per_m": np.array([[10.0], [20.0]], dtype=np.complex128),
            "phase_velocity_m_per_s": np.array([[1000.0], [2000.0]], dtype=np.complex128),
            "group_velocity_m_per_s": np.array([[900.0], [1800.0]], dtype=np.complex128),
            "mode_labels": np.array(["S0"], dtype=object),
            "mode_families": np.array(["S"], dtype=object),
            "mode_point_labels": np.array([["S0"], ["S0"]], dtype=object),
            "mode_point_orders": np.array([[0.0], [0.0]], dtype=float),
            "mode_backward_mask": np.zeros((2, 1), dtype=bool),
        }
        direction0 = dict(base_direction)
        direction0["direction_deg"] = 0.0
        direction10 = dict(base_direction)
        direction10["direction_deg"] = 10.0
        direction10["wave_number_rad_per_m"] = np.array([[11.0], [21.0]], dtype=np.complex128)

        result = {
            **direction0,
            "directional_results": [direction0, direction10],
            "direction_scan_deg": np.array([0.0, 10.0], dtype=float),
            "display_direction_deg": 0.0,
        }

        out_dir = PROJECT_ROOT / "outputs" / "test_artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"multi_direction_export_{uuid.uuid4().hex}.csv"

        save_csv(out_path, result)

        with out_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        exported_directions = sorted({float(row["direction_deg"]) for row in rows})
        self.assertEqual(
            exported_directions,
            [0.0, 10.0],
            "CSV export for a multi-direction result should include every solved direction so downstream scripts can rebuild directivity curves.",
        )


class SaveMatCoverageTests(unittest.TestCase):
    def test_save_mat_writes_result_and_config_payloads(self):
        try:
            from scipy.io import loadmat
        except ModuleNotFoundError as exc:  # pragma: no cover
            self.skipTest(str(exc))

        direction0 = {
            "direction_deg": 0.0,
            "frequency_vector_hz": np.array([1.0e3, 2.0e3], dtype=float),
            "wave_number_rad_per_m": np.array([[10.0], [20.0]], dtype=np.complex128),
            "phase_velocity_m_per_s": np.array([[1000.0], [2000.0]], dtype=np.complex128),
            "group_velocity_m_per_s": np.array([[900.0], [1800.0]], dtype=np.complex128),
        }
        direction10 = dict(direction0)
        direction10["direction_deg"] = 10.0
        result = {
            **direction0,
            "directional_results": [direction0, direction10],
            "display_direction_deg": 0.0,
        }
        config = {
            "materialType": "laminate",
            "direction": {"mode": "multi", "displayDeg": 0.0},
        }

        out_dir = PROJECT_ROOT / "outputs" / "test_artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"multi_direction_export_{uuid.uuid4().hex}.mat"

        save_mat(out_path, result, config)

        payload = loadmat(out_path, simplify_cells=True)
        self.assertIn("result", payload)
        self.assertIn("config", payload)
        self.assertEqual(float(payload["result"]["display_direction_deg"]), 0.0)
        self.assertEqual(len(payload["result"]["directional_results"]), 2)
        self.assertEqual(str(payload["config"]["materialType"]), "laminate")

    def test_save_mat_supports_real_result_long_field_names(self):
        try:
            from scipy.io import loadmat
        except ModuleNotFoundError as exc:  # pragma: no cover
            self.skipTest(str(exc))

        result = {
            "display_direction_deg": 0.0,
            "wave_number_rad_per_m": np.array([[10.0, 11.0]], dtype=float),
            "mode_shape_displacement": np.ones((3, 1, 1), dtype=np.complex128),
        }
        config = {
            "materialType": "laminate",
            "solver": {"matchTolerance": 180.0},
        }

        out_dir = PROJECT_ROOT / "outputs" / "test_artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"long_field_export_{uuid.uuid4().hex}.mat"

        save_mat(out_path, result, config)

        payload = loadmat(out_path, simplify_cells=True)
        self.assertIn("wave_number_rad_per_m", payload["result"])
        self.assertEqual(float(payload["result"]["display_direction_deg"]), 0.0)


if __name__ == "__main__":
    unittest.main()
