import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion.config import default_config  # noqa: E402
from safe_dispersion.solver import normalize_safe_config  # noqa: E402


class LaminateDefaultConfigTests(unittest.TestCase):
    def test_laminate_defaults_match_matlab_reference_case(self):
        config = default_config("laminate")

        self.assertEqual(config["frequency"]["stepKHz"], 1.0)
        self.assertEqual(config["frequency"]["endKHz"], 2000.0)
        self.assertEqual(config["frequency"]["currentKHz"], 100.0)
        np.testing.assert_allclose(config["direction"]["scanDeg"], np.arange(0.0, 91.0, 10.0))
        self.assertEqual(config["direction"]["displayDeg"], 10.0)
        self.assertEqual(config["laminate"]["defaultElementsPerLayer"], 1)

    def test_solver_config_only_exposes_matlab_solver_knobs(self):
        solver = default_config("laminate")["solver"]

        self.assertEqual(
            set(solver),
            {"minRealWavenumber", "angleThresholdDeg", "matchTolerance", "directionWorkers"},
        )
        self.assertEqual(solver["minRealWavenumber"], 1.0)
        self.assertEqual(solver["angleThresholdDeg"], 2.0)
        self.assertEqual(solver["matchTolerance"], 180.0)

    def test_solver_config_normalizes_matlab_solver_knobs(self):
        config = normalize_safe_config(
            {
                "materialType": "laminate",
                "solver": {
                    "minRealWavenumber": 2,
                    "angleThresholdDeg": 3,
                    "matchTolerance": 120,
                    "directionWorkers": 2,
                },
            }
        )

        solver = config["solver"]
        self.assertEqual(solver["minRealWavenumber"], 2.0)
        self.assertEqual(solver["angleThresholdDeg"], 3.0)
        self.assertEqual(solver["matchTolerance"], 120.0)
        self.assertEqual(solver["directionWorkers"], 2)


if __name__ == "__main__":
    unittest.main()
