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

    def test_default_settings_generate_1000_four_direction_a0_s0_samples(self):
        gen = self.generator
        args = gen.build_arg_parser().parse_args([])
        settings = gen.settings_from_args(args)

        self.assertEqual(settings.num_samples, 1000)
        self.assertEqual(settings.frequency_start_khz, 0.0)
        self.assertEqual(settings.frequency_end_khz, 200.0)
        self.assertEqual(settings.frequency_step_khz, 2.0)
        self.assertEqual(settings.directions_deg, (0.0, 30.0, 60.0, 90.0))
        self.assertEqual(settings.target_mode_labels, ("A0", "S0"))
        self.assertEqual(settings.max_modes_to_store, 2)
        self.assertFalse(settings.write_curves_csv)

    def test_extract_wavenumber_tensor_selects_a0_s0_by_mode_labels(self):
        gen = self.generator
        settings = gen.DatasetSettings(
            num_samples=1,
            rng_seed=123,
            output_dir="unused",
            frequency_start_khz=0.0,
            frequency_end_khz=6.0,
            frequency_step_khz=2.0,
            directions_deg=(0.0, 30.0, 60.0, 90.0),
            layer_count_range=(3, 10),
            ply_thickness_range_mm=(0.1, 0.2),
            density_range_kg_m3=(1300.0, 2000.0),
            elements_per_layer=1,
            symmetric_preset_names=tuple(gen.SYMMETRIC_PRESET_NAMES),
            stiffness_order=tuple(gen.STIFFNESS_ORDER),
            stiffness_ranges_gpa={name: tuple(bounds) for name, bounds in gen.STIFFNESS_RANGES_GPA.items()},
            max_modes_to_store=2,
            target_mode_labels=("A0", "S0"),
            direction_workers=1,
            write_curves_csv=False,
            checkpoint_every=0,
            enforce_positive_definite_stiffness=True,
            max_stiffness_attempts=10000,
            max_solver_attempts_per_sample=1,
        )
        freq_hz = np.array([2000.0, 4000.0, 6000.0])
        directional = []
        for direction in settings.directions_deg:
            directional.append(
                {
                    "direction_deg": direction,
                    "frequency_vector_hz": freq_hz,
                    "wave_number_rad_per_m": np.array(
                        [
                            [101.0 + direction, 201.0 + direction, 301.0 + direction],
                            [102.0 + direction, 202.0 + direction, 302.0 + direction],
                            [103.0 + direction, 203.0 + direction, 303.0 + direction],
                        ]
                    ),
                    "mode_labels": np.array(["S0", "SH0", "A0"], dtype=object),
                }
            )

        freq_khz, wave, mask = gen.extract_wavenumber_tensor({"directional_results": directional}, settings)

        np.testing.assert_allclose(freq_khz, [2.0, 4.0, 6.0])
        self.assertEqual(wave.shape, (4, 3, 2))
        self.assertTrue(mask.all())
        np.testing.assert_allclose(wave[0, :, 0], [301.0, 302.0, 303.0])
        np.testing.assert_allclose(wave[0, :, 1], [101.0, 102.0, 103.0])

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
            target_mode_labels=tuple(gen.TARGET_MODE_LABELS),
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
            target_mode_labels=tuple(gen.TARGET_MODE_LABELS),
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
