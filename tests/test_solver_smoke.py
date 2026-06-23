import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion.config import default_config  # noqa: E402
from safe_dispersion.solver import safe_run  # noqa: E402


class SafeRunSmokeTests(unittest.TestCase):
    def test_laminate_20_degree_smoke_returns_matlab_style_result(self):
        config = default_config("laminate")
        config["frequency"]["stepKHz"] = 1.0
        config["frequency"]["endKHz"] = 3.0
        config["frequency"]["currentKHz"] = 2.0
        config["direction"]["mode"] = "single"
        config["direction"]["displayDeg"] = 20.0
        config["solver"]["directionWorkers"] = 1

        with redirect_stdout(StringIO()):
            result = safe_run(config)

        wave = np.asarray(result["wave_number_rad_per_m"])
        group = np.asarray(result["group_velocity_m_per_s"])

        self.assertEqual(float(result["display_direction_deg"]), 20.0)
        self.assertEqual(wave.shape[0], 3)
        self.assertEqual(group.shape, wave.shape)
        self.assertEqual(result["eigen_solver"], "complex_matlab_linearization")
        self.assertNotIn("tracking_diagnostics", result)
        self.assertNotIn("velocity_outlier_mask", result)
        self.assertTrue(np.any(np.isfinite(wave)), "20-degree smoke solve should return at least one finite branch point.")


if __name__ == "__main__":
    unittest.main()
