import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_generator_module():
    module_path = PROJECT_ROOT / "generate_random_laminate_dataset.py"
    spec = importlib.util.spec_from_file_location("generate_random_laminate_dataset", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RandomLaminateDatasetGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = load_generator_module()

    def test_stiffness_sampling_respects_ranges_and_positive_definite_check(self):
        gen = self.generator
        settings = gen.DatasetSettings(
            num_samples=1,
            rng_seed=123,
            output_dir="unused",
            frequency_start_khz=0.0,
            frequency_end_khz=3.0,
            frequency_step_khz=1.0,
            directions_deg=(0.0, 30.0, 60.0, 90.0),
            layer_count_range=(3, 10),
            ply_thickness_range_mm=(0.1, 0.2),
            density_range_kg_m3=(1300.0, 2000.0),
            elements_per_layer=1,
            symmetric_preset_names=tuple(gen.SYMMETRIC_PRESET_NAMES),
            stiffness_order=tuple(gen.STIFFNESS_ORDER),
            stiffness_ranges_gpa={name: tuple(bounds) for name, bounds in gen.STIFFNESS_RANGES_GPA.items()},
            max_modes_to_store=12,
            direction_workers=1,
            write_curves_csv=False,
            checkpoint_every=0,
            enforce_positive_definite_stiffness=True,
            max_stiffness_attempts=10000,
            max_solver_attempts_per_sample=1,
        )
        vector, matrix, attempts = gen.sample_stiffness_gpa(np.random.default_rng(123), settings)

        self.assertGreaterEqual(attempts, 1)
        self.assertTrue(gen.is_positive_definite(matrix))
        for value, name in zip(vector, settings.stiffness_order):
            lower, upper = settings.stiffness_ranges_gpa[name]
            self.assertGreaterEqual(float(value), lower)
            self.assertLessEqual(float(value), upper)

    def test_random_stack_is_symmetric_and_uses_gui_preset_names(self):
        gen = self.generator
        settings = gen.DatasetSettings(
            num_samples=1,
            rng_seed=321,
            output_dir="unused",
            frequency_start_khz=0.0,
            frequency_end_khz=3.0,
            frequency_step_khz=1.0,
            directions_deg=(0.0, 30.0, 60.0, 90.0),
            layer_count_range=(3, 10),
            ply_thickness_range_mm=(0.1, 0.2),
            density_range_kg_m3=(1300.0, 2000.0),
            elements_per_layer=1,
            symmetric_preset_names=tuple(gen.SYMMETRIC_PRESET_NAMES),
            stiffness_order=tuple(gen.STIFFNESS_ORDER),
            stiffness_ranges_gpa={name: tuple(bounds) for name, bounds in gen.STIFFNESS_RANGES_GPA.items()},
            max_modes_to_store=12,
            direction_workers=1,
            write_curves_csv=False,
            checkpoint_every=0,
            enforce_positive_definite_stiffness=True,
            max_stiffness_attempts=10000,
            max_solver_attempts_per_sample=1,
        )
        preset_name, stack = gen.sample_symmetric_stack(np.random.default_rng(321), settings)

        self.assertIn(preset_name, settings.symmetric_preset_names)
        self.assertGreaterEqual(stack.shape[0], 3)
        self.assertLessEqual(stack.shape[0], 10)
        np.testing.assert_allclose(stack, np.flipud(stack), atol=1e-12, rtol=0)
        self.assertTrue(np.all(stack[:, 0] >= settings.ply_thickness_range_mm[0]))
        self.assertTrue(np.all(stack[:, 0] <= settings.ply_thickness_range_mm[1]))


if __name__ == "__main__":
    unittest.main()
