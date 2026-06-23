"""Random laminate SAFE dispersion dataset generator.

This script follows the GUI solve path without opening the GUI:

1. Build a laminate config from ``safe_dispersion.config.default_config``.
2. Randomize one orthotropic 6x6 stiffness matrix from the 9 independent
   entries used by the GUI table.
3. Randomize a symmetric laminate stack using the same angle preset library as
   the GUI, plus mirrored random ply thicknesses.
4. Run ``safe_dispersion.solver.safe_run`` for 0, 30, 60, and 90 degree
   propagation directions.
5. Save only frequency-wavenumber data plus the initial material parameters.

The SAFE solver itself starts from the first positive frequency point. With the
default settings below, a nominal 0-200 kHz sweep is stored as 2, 4, ..., 200 kHz.
The zero-frequency row is not solved because the existing solver requires a
positive frequency grid for mode tracing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from safe_dispersion.config import build_symmetric_angles, default_config, symmetric_preset_pattern  # noqa: E402
from safe_dispersion.solver import safe_run  # noqa: E402


# ---------------------------------------------------------------------------
# User-editable defaults
# ---------------------------------------------------------------------------

NUM_SAMPLES = 1000
RNG_SEED = 20260604
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "random_laminate_dataset"

FREQUENCY_START_KHZ = 0.0
FREQUENCY_END_KHZ = 200.0
FREQUENCY_STEP_KHZ = 2.0
DIRECTIONS_DEG = (0.0, 30.0, 60.0, 90.0)

LAYER_COUNT_RANGE = (3, 10)
PLY_THICKNESS_RANGE_MM = (0.1, 0.2)
DENSITY_RANGE_KG_M3 = (1300.0, 2000.0)
ELEMENTS_PER_LAYER = 1

# GUI symmetric-preset names from safe_dispersion.config.symmetric_preset_pattern.
SYMMETRIC_PRESET_NAMES = (
    "all0",
    "0_90",
    "0_45",
    "0_m45",
    "0_30_60",
    "0_45_m45",
    "0_45_m45_90",
    "45_m45_0",
)

STIFFNESS_ORDER = ("C11", "C12", "C13", "C22", "C23", "C33", "C44", "C55", "C66")
STIFFNESS_RANGES_GPA = {
    "C11": (30.0, 300.0),
    "C12": (30.0, 300.0),
    "C13": (30.0, 300.0),
    "C22": (30.0, 300.0),
    "C23": (30.0, 300.0),
    "C33": (30.0, 300.0),
    "C44": (1.0, 20.0),
    "C55": (1.0, 20.0),
    "C66": (1.0, 20.0),
}

TARGET_MODE_LABELS = ("A0", "S0")
MAX_MODES_TO_STORE = len(TARGET_MODE_LABELS)
DIRECTION_WORKERS = max(1, min(4, os.cpu_count() or 1))
WRITE_CURVES_CSV = False
CHECKPOINT_EVERY = 10

ENFORCE_POSITIVE_DEFINITE_STIFFNESS = True
MAX_STIFFNESS_ATTEMPTS = 10000
MAX_SOLVER_ATTEMPTS_PER_SAMPLE = 10


@dataclass
class DatasetSettings:
    num_samples: int
    rng_seed: int
    output_dir: str
    frequency_start_khz: float
    frequency_end_khz: float
    frequency_step_khz: float
    directions_deg: tuple[float, ...]
    layer_count_range: tuple[int, int]
    ply_thickness_range_mm: tuple[float, float]
    density_range_kg_m3: tuple[float, float]
    elements_per_layer: int
    symmetric_preset_names: tuple[str, ...]
    stiffness_order: tuple[str, ...]
    stiffness_ranges_gpa: dict[str, tuple[float, float]]
    max_modes_to_store: int
    target_mode_labels: tuple[str, ...]
    direction_workers: int
    write_curves_csv: bool
    checkpoint_every: int
    enforce_positive_definite_stiffness: bool
    max_stiffness_attempts: int
    max_solver_attempts_per_sample: int


@dataclass
class SampleDefinition:
    sample_id: int
    preset_name: str
    layer_count: int
    density_kg_m3: float
    stiffness_vector_gpa: np.ndarray
    stiffness_matrix_gpa: np.ndarray
    stack: np.ndarray
    stiffness_attempts: int


class ConsoleProgress:
    def __init__(self, sample_id: int, step_percent: int = 25) -> None:
        self.sample_id = int(sample_id)
        self.step_percent = max(1, int(step_percent))
        self.last_percent = -1

    def __call__(self, fraction: float, message: str) -> None:
        percent = int(round(float(fraction) * 100.0))
        if percent >= self.last_percent + self.step_percent or percent in (0, 100):
            print(f"sample {self.sample_id:05d} [{percent:3d}%] {message}")
            self.last_percent = percent


def stiffness_vector_to_matrix_gpa(values: Iterable[float]) -> np.ndarray:
    c11, c12, c13, c22, c23, c33, c44, c55, c66 = [float(v) for v in values]
    return np.array(
        [
            [c11, c12, c13, 0.0, 0.0, 0.0],
            [c12, c22, c23, 0.0, 0.0, 0.0],
            [c13, c23, c33, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ],
        dtype=float,
    )


def stiffness_matrix_to_vector_gpa(matrix: np.ndarray) -> np.ndarray:
    c = np.asarray(matrix, dtype=float)
    return np.array(
        [c[0, 0], c[0, 1], c[0, 2], c[1, 1], c[1, 2], c[2, 2], c[3, 3], c[4, 4], c[5, 5]],
        dtype=float,
    )


def is_positive_definite(matrix: np.ndarray, tolerance: float = 1e-8) -> bool:
    c = np.asarray(matrix, dtype=float)
    if c.shape != (6, 6) or not np.all(np.isfinite(c)):
        return False
    if not np.allclose(c, c.T, atol=1e-10, rtol=0):
        return False
    eigvals = np.linalg.eigvalsh(c)
    return bool(np.all(eigvals > tolerance))


def sample_stiffness_gpa(rng: np.random.Generator, settings: DatasetSettings) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample a physically usable 9-parameter stiffness matrix.

    The requested ranges are applied directly. If positive-definite enforcement
    is enabled, rejected draws are retried. This is important because arbitrary
    off-diagonal C12/C13/C23 values can make the 3x3 normal stiffness block
    non-physical and numerically unstable.
    """

    for attempt in range(1, settings.max_stiffness_attempts + 1):
        vector = np.array(
            [
                rng.uniform(*settings.stiffness_ranges_gpa[name])
                for name in settings.stiffness_order
            ],
            dtype=float,
        )
        matrix = stiffness_vector_to_matrix_gpa(vector)
        if not settings.enforce_positive_definite_stiffness or is_positive_definite(matrix):
            return vector, matrix, attempt
    raise RuntimeError(
        "Could not sample a positive-definite stiffness matrix. "
        "Consider widening diagonal ranges, narrowing C12/C13/C23, or disabling enforcement."
    )


def symmetric_random_values(
    rng: np.random.Generator,
    total_layers: int,
    value_range: tuple[float, float],
) -> np.ndarray:
    first_half_count = int(math.ceil(total_layers / 2))
    first_half = rng.uniform(value_range[0], value_range[1], size=first_half_count)
    if total_layers % 2 == 0:
        values = np.concatenate([first_half, first_half[::-1]])
    else:
        values = np.concatenate([first_half, first_half[-2::-1]])
    return values.reshape(-1)


def sample_symmetric_stack(rng: np.random.Generator, settings: DatasetSettings) -> tuple[str, np.ndarray]:
    min_layers, max_layers = settings.layer_count_range
    layer_count = int(rng.integers(min_layers, max_layers + 1))
    preset_name = str(rng.choice(settings.symmetric_preset_names))
    angles = build_symmetric_angles(symmetric_preset_pattern(preset_name), layer_count)
    thickness = symmetric_random_values(rng, layer_count, settings.ply_thickness_range_mm)
    elements = np.full(layer_count, float(settings.elements_per_layer), dtype=float)
    return preset_name, np.column_stack([thickness, angles, elements])


def sample_definition(rng: np.random.Generator, sample_id: int, settings: DatasetSettings) -> SampleDefinition:
    stiffness_vector, stiffness_matrix, stiffness_attempts = sample_stiffness_gpa(rng, settings)
    preset_name, stack = sample_symmetric_stack(rng, settings)
    density = float(rng.uniform(*settings.density_range_kg_m3))
    return SampleDefinition(
        sample_id=int(sample_id),
        preset_name=preset_name,
        layer_count=int(stack.shape[0]),
        density_kg_m3=density,
        stiffness_vector_gpa=stiffness_vector,
        stiffness_matrix_gpa=stiffness_matrix,
        stack=stack,
        stiffness_attempts=int(stiffness_attempts),
    )


def build_safe_config(sample: SampleDefinition, settings: DatasetSettings) -> dict:
    config = default_config("laminate")
    config["frequency"]["stepKHz"] = float(settings.frequency_step_khz)
    config["frequency"]["endKHz"] = float(settings.frequency_end_khz)
    config["frequency"]["currentKHz"] = min(100.0, float(settings.frequency_end_khz))
    config["direction"]["mode"] = "multi"
    config["direction"]["displayDeg"] = float(settings.directions_deg[0])
    config["direction"]["scanDeg"] = np.asarray(settings.directions_deg, dtype=float)
    config["direction"]["polarFrequencyKHz"] = min(100.0, float(settings.frequency_end_khz))
    config["direction"]["polarSymmetry"] = "quadrant"
    config["solver"]["directionWorkers"] = int(settings.direction_workers)
    config["laminate"]["stiffnessGPa"] = np.asarray(sample.stiffness_matrix_gpa, dtype=float)
    config["laminate"]["density"] = float(sample.density_kg_m3)
    config["laminate"]["dampingRatio"] = 0.0
    config["laminate"]["defaultElementsPerLayer"] = int(settings.elements_per_layer)
    config["laminate"]["stack"] = np.asarray(sample.stack, dtype=float)
    return config


def frequency_filter(freq_khz: np.ndarray, settings: DatasetSettings) -> np.ndarray:
    freq = np.asarray(freq_khz, dtype=float).reshape(-1)
    return (freq >= max(float(settings.frequency_start_khz), float(settings.frequency_step_khz)) - 1e-9) & (
        freq <= float(settings.frequency_end_khz) + 1e-9
    )


def find_direction_result(result: dict, direction_deg: float) -> dict:
    directional = result.get("directional_results")
    if isinstance(directional, list) and directional:
        return min(
            directional,
            key=lambda item: abs(float(item.get("direction_deg", 0.0)) - float(direction_deg)),
        )
    return result


def extract_wavenumber_tensor(result: dict, settings: DatasetSettings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first_display = find_direction_result(result, settings.directions_deg[0])
    raw_freq_khz = np.asarray(first_display["frequency_vector_hz"], dtype=float).reshape(-1) / 1e3
    keep = frequency_filter(raw_freq_khz, settings)
    freq_khz = raw_freq_khz[keep]
    if freq_khz.size < 3:
        raise ValueError("Filtered frequency vector must contain at least three points.")

    wave = np.full(
        (len(settings.directions_deg), freq_khz.size, settings.max_modes_to_store),
        np.nan,
        dtype=np.float64,
    )
    mask = np.zeros(wave.shape, dtype=bool)

    for direction_id, direction_deg in enumerate(settings.directions_deg):
        display = find_direction_result(result, float(direction_deg))
        display_freq_khz = np.asarray(display["frequency_vector_hz"], dtype=float).reshape(-1) / 1e3
        if display_freq_khz.shape != raw_freq_khz.shape or not np.allclose(display_freq_khz, raw_freq_khz):
            raise ValueError("All direction results must share the same frequency vector.")
        direction_wave = np.real(np.asarray(display["wave_number_rad_per_m"], dtype=np.complex128))[keep, :]
        used_modes: set[int] = set()
        for target_id, target_label in enumerate(settings.target_mode_labels[: settings.max_modes_to_store]):
            source_id = select_mode_index(display, str(target_label), keep, used_modes)
            if source_id is None or source_id >= direction_wave.shape[1]:
                continue
            used_modes.add(source_id)
            wave[direction_id, :, target_id] = direction_wave[:, source_id]
            mask[direction_id, :, target_id] = np.isfinite(direction_wave[:, source_id])

        if not settings.target_mode_labels:
            mode_count = min(direction_wave.shape[1], settings.max_modes_to_store)
            if mode_count:
                wave[direction_id, :, :mode_count] = direction_wave[:, :mode_count]
                mask[direction_id, :, :mode_count] = np.isfinite(direction_wave[:, :mode_count])

    if not np.any(mask):
        raise ValueError("SAFE solve returned no finite wavenumber points.")
    return freq_khz, wave, mask


def select_mode_index(display: dict, target_label: str, keep: np.ndarray, used_modes: set[int]) -> int | None:
    """Select the numerical SAFE mode column for a target label such as A0 or S0."""

    target = normalized_mode_label(target_label)
    labels = np.asarray(display.get("mode_labels", []), dtype=object).reshape(-1)
    for mode_id, label in enumerate(labels):
        if mode_id not in used_modes and normalized_mode_label(label) == target:
            return int(mode_id)

    point_labels = display.get("mode_point_labels")
    if point_labels is not None:
        point_arr = np.asarray(point_labels, dtype=object)
        if point_arr.ndim == 2 and point_arr.shape[0] == keep.size:
            point_arr = point_arr[keep, :]
            scores = []
            for mode_id in range(point_arr.shape[1]):
                if mode_id in used_modes:
                    continue
                labels_for_mode = [normalized_mode_label(value).rstrip("B") for value in point_arr[:, mode_id]]
                scores.append((labels_for_mode.count(target), mode_id))
            if scores:
                score, mode_id = max(scores, key=lambda item: (item[0], -item[1]))
                if score > 0:
                    return int(mode_id)

    return None


def normalized_mode_label(value: Any) -> str:
    return str(value).strip().upper()


def padded_stack(stack: np.ndarray, max_layers: int) -> np.ndarray:
    out = np.full((max_layers, 3), np.nan, dtype=np.float64)
    rows = min(max_layers, int(stack.shape[0]))
    out[:rows, :] = np.asarray(stack[:rows, :], dtype=float)
    return out


def metadata_record(sample: SampleDefinition) -> dict[str, Any]:
    return {
        "sample_id": int(sample.sample_id),
        "preset_name": sample.preset_name,
        "layer_count": int(sample.layer_count),
        "density_kg_m3": float(sample.density_kg_m3),
        "stiffness_order": list(STIFFNESS_ORDER),
        "stiffness_vector_gpa": [float(v) for v in sample.stiffness_vector_gpa],
        "stiffness_matrix_gpa": np.asarray(sample.stiffness_matrix_gpa, dtype=float).tolist(),
        "stack_columns": ["thickness_mm", "angle_deg", "elements"],
        "stack": np.asarray(sample.stack, dtype=float).tolist(),
        "stiffness_sampling_attempts": int(sample.stiffness_attempts),
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_npz(
    out_path: Path,
    settings: DatasetSettings,
    frequency_khz: np.ndarray,
    wave_numbers: np.ndarray,
    valid_mask: np.ndarray,
    stiffness_vectors: np.ndarray,
    density: np.ndarray,
    layer_count: np.ndarray,
    preset_names: np.ndarray,
    stacks: np.ndarray,
    completed: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        completed=np.asarray(completed, dtype=np.int64),
        frequency_khz=np.asarray(frequency_khz, dtype=np.float64),
        directions_deg=np.asarray(settings.directions_deg, dtype=np.float64),
        wave_number_rad_per_m=np.asarray(wave_numbers[:completed], dtype=np.float64),
        valid_mask=np.asarray(valid_mask[:completed], dtype=bool),
        mode_labels=np.asarray(settings.target_mode_labels, dtype=object),
        stiffness_gpa=np.asarray(stiffness_vectors[:completed], dtype=np.float64),
        stiffness_order=np.asarray(settings.stiffness_order, dtype=object),
        density_kg_m3=np.asarray(density[:completed], dtype=np.float64),
        layer_count=np.asarray(layer_count[:completed], dtype=np.int64),
        preset_name=np.asarray(preset_names[:completed], dtype=object),
        stack=np.asarray(stacks[:completed], dtype=np.float64),
        stack_columns=np.asarray(["thickness_mm", "angle_deg", "elements"], dtype=object),
    )


def write_metadata_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(json_ready(record), ensure_ascii=False) + "\n")


def write_curves_csv(
    path: Path,
    frequency_khz: np.ndarray,
    directions_deg: tuple[float, ...],
    mode_labels: tuple[str, ...],
    wave_numbers: np.ndarray,
    valid_mask: np.ndarray,
    completed: int,
) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "direction_deg",
                "frequency_khz",
                "mode_id",
                "mode_label",
                "wave_number_rad_per_m",
                "valid",
            ],
        )
        writer.writeheader()
        for sample_id in range(completed):
            for direction_id, direction_deg in enumerate(directions_deg):
                for freq_id, freq in enumerate(frequency_khz):
                    for mode_id in range(wave_numbers.shape[3]):
                        is_valid = bool(valid_mask[sample_id, direction_id, freq_id, mode_id])
                        value = wave_numbers[sample_id, direction_id, freq_id, mode_id]
                        writer.writerow(
                            {
                                "sample_id": sample_id,
                                "direction_deg": float(direction_deg),
                                "frequency_khz": float(freq),
                                "mode_id": mode_id + 1,
                                "mode_label": str(mode_labels[mode_id]) if mode_id < len(mode_labels) else "",
                                "wave_number_rad_per_m": float(value) if np.isfinite(value) else "",
                                "valid": is_valid,
                            }
                        )


def write_dataset_info(path: Path, settings: DatasetSettings, completed: int, frequency_khz: np.ndarray) -> None:
    info = asdict(settings)
    info.update(
        {
            "completed_samples": int(completed),
            "units": {
                "stiffness": "GPa",
                "density": "kg/m^3",
                "thickness": "mm",
                "frequency": "kHz",
                "wavenumber": "rad/m",
            },
            "solver_frequency_note": (
                "The SAFE solver uses positive frequency points. "
                "For a nominal 0 kHz start, stored frequencies begin at frequency_step_khz."
            ),
            "stored_frequency_khz": [float(v) for v in np.asarray(frequency_khz, dtype=float).reshape(-1)],
        }
    )
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(info), handle, indent=2, ensure_ascii=False)


def generate_dataset(settings: DatasetSettings) -> None:
    rng = np.random.default_rng(settings.rng_seed)
    output_dir = Path(settings.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_layers = settings.layer_count_range[1]
    n_dir = len(settings.directions_deg)
    expected_freq_count = int(np.floor(settings.frequency_end_khz / settings.frequency_step_khz + 1e-12))

    wave_numbers = np.full(
        (settings.num_samples, n_dir, expected_freq_count, settings.max_modes_to_store),
        np.nan,
        dtype=np.float64,
    )
    valid_mask = np.zeros(wave_numbers.shape, dtype=bool)
    stiffness_vectors = np.full((settings.num_samples, len(settings.stiffness_order)), np.nan, dtype=np.float64)
    density = np.full(settings.num_samples, np.nan, dtype=np.float64)
    layer_count = np.zeros(settings.num_samples, dtype=np.int64)
    preset_names = np.empty(settings.num_samples, dtype=object)
    stacks = np.full((settings.num_samples, max_layers, 3), np.nan, dtype=np.float64)
    records: list[dict[str, Any]] = []
    frequency_khz: np.ndarray | None = None

    completed = 0
    sample_id = 0
    while completed < settings.num_samples:
        solver_attempt = 0
        while solver_attempt < settings.max_solver_attempts_per_sample:
            solver_attempt += 1
            sample = sample_definition(rng, sample_id, settings)
            config = build_safe_config(sample, settings)
            try:
                print(
                    f"Solving sample {sample_id:05d} -> row {completed + 1}/{settings.num_samples}: "
                    f"preset={sample.preset_name}, layers={sample.layer_count}, "
                    f"density={sample.density_kg_m3:.2f}"
                )
                result = safe_run(config, progress=ConsoleProgress(sample_id))
                freq, wave, mask = extract_wavenumber_tensor(result, settings)
                if frequency_khz is None:
                    frequency_khz = freq
                    actual_freq_count = int(frequency_khz.size)
                    if actual_freq_count != expected_freq_count:
                        wave_numbers = wave_numbers[:, :, :actual_freq_count, :]
                        valid_mask = valid_mask[:, :, :actual_freq_count, :]
                elif not np.allclose(frequency_khz, freq):
                    raise ValueError("Frequency vector changed between samples.")
                if settings.target_mode_labels:
                    required_modes = min(len(settings.target_mode_labels), settings.max_modes_to_store)
                    if not all(np.any(mask[direction_id, :, mode_id]) for direction_id in range(n_dir) for mode_id in range(required_modes)):
                        raise ValueError("At least one direction is missing finite A0/S0 wavenumber points.")
                elif not all(np.any(mask[direction_id]) for direction_id in range(n_dir)):
                    raise ValueError("At least one direction has no finite wavenumber points.")
            except Exception as exc:
                print(
                    f"Sample {sample_id:05d} failed on solver attempt {solver_attempt}/"
                    f"{settings.max_solver_attempts_per_sample}: {exc}"
                )
                sample_id += 1
                continue

            wave_numbers[completed] = wave
            valid_mask[completed] = mask
            stiffness_vectors[completed] = sample.stiffness_vector_gpa
            density[completed] = sample.density_kg_m3
            layer_count[completed] = sample.layer_count
            preset_names[completed] = sample.preset_name
            stacks[completed] = padded_stack(sample.stack, max_layers)
            records.append(metadata_record(sample))
            completed += 1
            sample_id += 1

            if settings.checkpoint_every > 0 and completed % settings.checkpoint_every == 0:
                checkpoint_path = output_dir / "random_laminate_dataset_checkpoint.npz"
                save_npz(
                    checkpoint_path,
                    settings,
                    frequency_khz,
                    wave_numbers,
                    valid_mask,
                    stiffness_vectors,
                    density,
                    layer_count,
                    preset_names,
                    stacks,
                    completed,
                )
                print(f"Checkpoint saved: {checkpoint_path}")
            break
        else:
            raise RuntimeError(
                f"Could not generate a successful sample after {settings.max_solver_attempts_per_sample} solver attempts."
            )

    assert frequency_khz is not None
    npz_path = output_dir / "random_laminate_dataset.npz"
    metadata_path = output_dir / "random_laminate_metadata.jsonl"
    info_path = output_dir / "random_laminate_dataset_info.json"
    curves_path = output_dir / "random_laminate_curves.csv"

    save_npz(
        npz_path,
        settings,
        frequency_khz,
        wave_numbers,
        valid_mask,
        stiffness_vectors,
        density,
        layer_count,
        preset_names,
        stacks,
        completed,
    )
    write_metadata_jsonl(metadata_path, records)
    write_dataset_info(info_path, settings, completed, frequency_khz)
    if settings.write_curves_csv:
        write_curves_csv(
            curves_path,
            frequency_khz,
            settings.directions_deg,
            settings.target_mode_labels,
            wave_numbers,
            valid_mask,
            completed,
        )

    print("Dataset generation complete:")
    print(f"  NPZ:      {npz_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"  Info:     {info_path}")
    if settings.write_curves_csv:
        print(f"  Curves:   {curves_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=NUM_SAMPLES, help="Number of successful samples to generate.")
    parser.add_argument("--seed", type=int, default=RNG_SEED, help="Random seed.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--freq-start-khz", type=float, default=FREQUENCY_START_KHZ, help="Stored frequency lower bound.")
    parser.add_argument("--freq-end-khz", type=float, default=FREQUENCY_END_KHZ, help="SAFE frequency upper bound.")
    parser.add_argument("--freq-step-khz", type=float, default=FREQUENCY_STEP_KHZ, help="SAFE frequency step.")
    parser.add_argument("--max-modes", type=int, default=MAX_MODES_TO_STORE, help="Maximum number of target modes stored per direction.")
    parser.add_argument("--workers", type=int, default=DIRECTION_WORKERS, help="Direction workers passed to safe_run.")
    parser.add_argument("--curves-csv", action="store_true", help="Write the optional long curves CSV.")
    parser.add_argument("--no-curves-csv", action="store_true", help="Do not write the long curves CSV.")
    parser.add_argument("--no-spd-check", action="store_true", help="Disable positive-definite stiffness rejection.")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY, help="Save NPZ checkpoint every N samples.")
    return parser


def settings_from_args(args: argparse.Namespace) -> DatasetSettings:
    if args.samples < 1:
        raise ValueError("--samples must be positive.")
    if args.freq_step_khz <= 0 or args.freq_end_khz <= args.freq_step_khz:
        raise ValueError("Frequency end must be greater than a positive frequency step.")
    if args.max_modes < 1:
        raise ValueError("--max-modes must be positive.")
    target_mode_labels = tuple(TARGET_MODE_LABELS[: min(int(args.max_modes), len(TARGET_MODE_LABELS))])
    return DatasetSettings(
        num_samples=int(args.samples),
        rng_seed=int(args.seed),
        output_dir=str(args.out_dir),
        frequency_start_khz=float(args.freq_start_khz),
        frequency_end_khz=float(args.freq_end_khz),
        frequency_step_khz=float(args.freq_step_khz),
        directions_deg=tuple(float(v) for v in DIRECTIONS_DEG),
        layer_count_range=tuple(int(v) for v in LAYER_COUNT_RANGE),
        ply_thickness_range_mm=tuple(float(v) for v in PLY_THICKNESS_RANGE_MM),
        density_range_kg_m3=tuple(float(v) for v in DENSITY_RANGE_KG_M3),
        elements_per_layer=int(ELEMENTS_PER_LAYER),
        symmetric_preset_names=tuple(SYMMETRIC_PRESET_NAMES),
        stiffness_order=tuple(STIFFNESS_ORDER),
        stiffness_ranges_gpa={name: tuple(float(x) for x in bounds) for name, bounds in STIFFNESS_RANGES_GPA.items()},
        max_modes_to_store=len(target_mode_labels),
        target_mode_labels=target_mode_labels,
        direction_workers=max(1, int(args.workers)),
        write_curves_csv=bool(args.curves_csv) and not bool(args.no_curves_csv),
        checkpoint_every=int(args.checkpoint_every),
        enforce_positive_definite_stiffness=not bool(args.no_spd_check),
        max_stiffness_attempts=int(MAX_STIFFNESS_ATTEMPTS),
        max_solver_attempts_per_sample=int(MAX_SOLVER_ATTEMPTS_PER_SAMPLE),
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    settings = settings_from_args(args)
    generate_dataset(settings)


if __name__ == "__main__":
    main()
