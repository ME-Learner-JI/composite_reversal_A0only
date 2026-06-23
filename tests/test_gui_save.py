import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion import gui as gui_module  # noqa: E402
from safe_dispersion.config import default_config  # noqa: E402


class DummyVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class DummyTable:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def get_data(self):
        return self.data


class GuiSaveActionTests(unittest.TestCase):
    def setUp(self):
        self.gui = gui_module.SafeDispersionGUI.__new__(gui_module.SafeDispersionGUI)
        self.gui.root = object()
        self.gui.result = {"wave_number_rad_per_m": [[1.0]]}
        self.gui.config = {"materialType": "laminate"}
        self.gui._ensure_result = mock.Mock(return_value=True)
        self.gui.set_status = mock.Mock()

    def test_save_mat_uses_full_result_and_config(self):
        filename = str(PROJECT_ROOT / "outputs" / "test_artifacts" / "gui_save_result.mat")
        with (
            mock.patch.object(gui_module.filedialog, "asksaveasfilename", return_value=filename) as ask_mock,
            mock.patch.object(gui_module, "save_mat") as save_mock,
        ):
            gui_module.SafeDispersionGUI._save_mat(self.gui)

        ask_mock.assert_called_once()
        save_mock.assert_called_once_with(filename, self.gui.result, self.gui.config)
        self.gui.set_status.assert_called_once_with("MAT result saved.")

    def test_save_csv_uses_full_result_payload(self):
        filename = str(PROJECT_ROOT / "outputs" / "test_artifacts" / "gui_save_curves.csv")
        with (
            mock.patch.object(gui_module.filedialog, "asksaveasfilename", return_value=filename) as ask_mock,
            mock.patch.object(gui_module, "save_csv") as save_mock,
        ):
            gui_module.SafeDispersionGUI._save_csv(self.gui)

        ask_mock.assert_called_once()
        save_mock.assert_called_once_with(filename, self.gui.result)
        self.gui.set_status.assert_called_once_with("CSV curves saved.")


class GuiSolverConfigTests(unittest.TestCase):
    def test_gather_config_contains_only_matlab_solver_controls(self):
        defaults = default_config("laminate")
        gui = gui_module.SafeDispersionGUI.__new__(gui_module.SafeDispersionGUI)
        gui.material_var = DummyVar("Laminated Composite")
        gui.freq_step_var = DummyVar("2")
        gui.freq_end_var = DummyVar("20")
        gui.current_freq_var = DummyVar("4")
        gui.direction_mode_var = DummyVar("single")
        gui.display_direction_var = DummyVar("20")
        gui.scan_directions_var = DummyVar("0:10:30")
        gui.polar_freq_var = DummyVar("10")
        gui.polar_symmetry_var = DummyVar("periodic")
        gui.polar_abs_var = DummyVar(True)
        gui.min_wave_var = DummyVar("1")
        gui.angle_threshold_var = DummyVar("2")
        gui.match_tolerance_var = DummyVar("180")
        gui.direction_workers_var = DummyVar("2")
        gui.show_sh_var = DummyVar(True)
        gui.thickness_var = DummyVar("4")
        gui.young_var = DummyVar("72.4")
        gui.poisson_var = DummyVar("0.33")
        gui.al_density_var = DummyVar("2780")
        gui.al_damping_var = DummyVar("0")
        gui.al_elements_var = DummyVar("20")
        gui.stack_command_dirty = False
        gui.stack_table = DummyTable(defaults["laminate"]["stack"])
        gui.stiffness_table = DummyTable(defaults["laminate"]["stiffnessGPa"])
        gui.lam_density_var = DummyVar("1685.8")
        gui.lam_damping_var = DummyVar("0")
        gui.lam_elements_var = DummyVar("1")

        config = gui_module.SafeDispersionGUI.gather_config(gui)
        solver = config["solver"]

        self.assertEqual(
            set(solver),
            {"minRealWavenumber", "angleThresholdDeg", "matchTolerance", "directionWorkers"},
        )
        self.assertEqual(solver["minRealWavenumber"], 1.0)
        self.assertEqual(solver["angleThresholdDeg"], 2.0)
        self.assertEqual(solver["matchTolerance"], 180.0)
        self.assertEqual(solver["directionWorkers"], 2)


if __name__ == "__main__":
    unittest.main()
