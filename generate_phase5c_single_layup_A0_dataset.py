"""Generate phase5c fixed-single-layup A0-only CFRP stiffness datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from generate_random_laminate_dataset import find_direction_result, select_mode_index
from phase5_a0_utils import (
    C6_ORDER,
    D6_ORDER,
    STIFFNESS_ORDER,
    bending_d6_targets,
    compute_a0_features,
    expected_frequency_khz,
    feature_quality_summary,
    lamina_constrained_c6,
    matrix_to_stiffness_vector_gpa,
    quality_summary,
    stiffness_vector_to_matrix_gpa,
    write_csv,
    write_json,
)
from safe_dispersion.config import default_config
from safe_dispersion.solver import safe_run


DEFAULT_OUT_DIR = Path("outputs") / "phase5c_single_layup_A0_C9"
DEFAULT_LAYUP = "0,45,-45,90,90,-45,45,0"
DEFAULT_DIRECTIONS = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
ENGINEERING_ORDER = ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13", "G23")
C6_FROM_C9 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
    ],
    dtype=float,
)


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


def parse_csv_floats(value: str | Sequence[float]) -> tuple[float, ...]:
    if isinstance(value, str):
        text = value.strip().strip("[]")
        text = text.replace("/", ",").replace(";", ",")
        return tuple(float(part.strip()) for part in text.split(",") if part.strip())
    return tuple(float(v) for v in value)


def parse_layup_angles(value: str | Sequence[float]) -> tuple[float, ...]:
    angles = parse_csv_floats(value)
    if not angles:
        raise ValueError("Layup must contain at least one ply angle.")
    return angles


def build_fixed_stack(layup: str | Sequence[float], ply_thickness_mm: float, elements_per_layer: int = 1) -> np.ndarray:
    angles = np.asarray(parse_layup_angles(layup), dtype=float)
    thickness = np.full(angles.shape[0], float(ply_thickness_mm), dtype=float)
    elements = np.full(angles.shape[0], float(max(1, int(elements_per_layer))), dtype=float)
    if np.any(thickness <= 0.0):
        raise ValueError("ply_thickness_mm must be positive.")
    return np.column_stack([thickness, angles, elements])


def stiffness_from_engineering_constants(values: Mapping[str, float] | Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(values, Mapping):
        vals = np.array([float(values[name]) for name in ENGINEERING_ORDER], dtype=float)
    else:
        vals = np.asarray(values, dtype=float).reshape(-1)
        if vals.size != len(ENGINEERING_ORDER):
            raise ValueError(f"Expected {len(ENGINEERING_ORDER)} engineering constants.")
    e1, e2, e3, nu12, nu13, nu23, g12, g13, g23 = vals
    if min(e1, e2, e3, g12, g13, g23) <= 0.0:
        raise ValueError("Engineering moduli must be positive.")
    compliance = np.array(
        [
            [1.0 / e1, -nu12 / e1, -nu13 / e1, 0.0, 0.0, 0.0],
            [-nu12 / e1, 1.0 / e2, -nu23 / e2, 0.0, 0.0, 0.0],
            [-nu13 / e1, -nu23 / e2, 1.0 / e3, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / g23, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0 / g13, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / g12],
        ],
        dtype=float,
    )
    stiffness = np.linalg.inv(compliance)
    stiffness = 0.5 * (stiffness + stiffness.T)
    return stiffness, matrix_to_stiffness_vector_gpa(stiffness)[0]


def stiffness_quality(matrix: np.ndarray) -> dict[str, float | bool]:
    c = np.asarray(matrix, dtype=float)
    eig = np.linalg.eigvalsh(c)
    normal = c[:3, :3]
    return {
        "symmetric": bool(np.allclose(c, c.T, atol=1e-8, rtol=1e-8)),
        "positive_definite": bool(np.all(eig > 1e-8)),
        "min_eigenvalue": float(np.min(eig)),
        "normal_condition": float(np.linalg.cond(normal)),
        "full_condition": float(np.linalg.cond(c)),
    }


def usable_stiffness(matrix: np.ndarray, max_normal_condition: float = 80.0, max_full_condition: float = 160.0) -> bool:
    q = stiffness_quality(matrix)
    return bool(q["symmetric"] and q["positive_definite"] and q["normal_condition"] <= max_normal_condition and q["full_condition"] <= max_full_condition)


def _sample_free_c9_engineering(rng: np.random.Generator) -> np.ndarray:
    e1 = rng.uniform(95.0, 175.0)
    e2 = rng.uniform(7.0, 22.0)
    e3 = rng.uniform(6.5, 24.0)
    nu12 = rng.uniform(0.20, 0.34)
    nu13 = rng.uniform(0.18, 0.36)
    nu23 = rng.uniform(0.20, 0.42)
    g12 = rng.uniform(3.2, 7.5)
    g13 = rng.uniform(2.8, 7.8)
    g23 = rng.uniform(2.2, 6.5)
    return np.array([e1, e2, e3, nu12, nu13, nu23, g12, g13, g23], dtype=float)


def _sample_lamina_c6_engineering(rng: np.random.Generator) -> np.ndarray:
    e1 = rng.uniform(95.0, 175.0)
    e2 = rng.uniform(7.0, 22.0)
    nu12 = rng.uniform(0.20, 0.34)
    nu23 = rng.uniform(0.22, 0.42)
    g12 = rng.uniform(3.2, 7.5)
    g23 = e2 / (2.0 * (1.0 + nu23))
    return np.array([e1, e2, e2, nu12, nu12, nu23, g12, g12, g23], dtype=float)


def normalized_material_space(value: str) -> str:
    name = str(value).strip()
    aliases = {
        "free_C9": "free_C9",
        "free_C9_orthotropic": "free_C9",
        "lamina_C6": "lamina_C6",
        "lamina_C6_transverse_isotropy": "lamina_C6",
    }
    if name not in aliases:
        raise ValueError("--material-space must be free_C9 or lamina_C6.")
    return aliases[name]


def build_material_plan(
    samples: int,
    material_space: str = "free_C9",
    seed: int = 20260624,
    density_kg_m3: float = 1550.0,
    max_attempts: int = 20000,
) -> dict[str, np.ndarray]:
    space = normalized_material_space(material_space)
    rng = np.random.default_rng(int(seed))
    engineering = np.zeros((int(samples), len(ENGINEERING_ORDER)), dtype=float)
    matrices = np.zeros((int(samples), 6, 6), dtype=float)
    vectors = np.zeros((int(samples), len(STIFFNESS_ORDER)), dtype=float)
    attempts = np.zeros(int(samples), dtype=int)
    for row in range(int(samples)):
        for attempt in range(1, int(max_attempts) + 1):
            constants = _sample_lamina_c6_engineering(rng) if space == "lamina_C6" else _sample_free_c9_engineering(rng)
            matrix, vector = stiffness_from_engineering_constants(constants)
            if usable_stiffness(matrix):
                engineering[row] = constants
                matrices[row] = matrix
                vectors[row] = vector
                attempts[row] = attempt
                break
        else:
            raise RuntimeError(f"Could not sample usable {space} stiffness after {max_attempts} attempts.")
    return {
        "material_space": np.asarray(space, dtype=object),
        "engineering_constants": engineering,
        "engineering_order": np.asarray(ENGINEERING_ORDER, dtype=object),
        "stiffness_matrix_gpa": matrices,
        "stiffness_gpa": vectors,
        "stiffness_order": np.asarray(STIFFNESS_ORDER, dtype=object),
        "density_kg_m3": np.full(int(samples), float(density_kg_m3), dtype=float),
        "sampling_attempts": attempts,
    }


def _save_material_plan(path: Path, plan: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **plan)


def _load_material_plan(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as npz:
        return {key: np.asarray(npz[key]) for key in npz.files}


def build_safe_config(
    stiffness_matrix_gpa: np.ndarray,
    density_kg_m3: float,
    stack: np.ndarray,
    directions: Sequence[float],
    freq_end: float,
    freq_step: float,
    workers: int,
) -> dict:
    cfg = default_config("laminate")
    cfg["frequency"]["stepKHz"] = float(freq_step)
    cfg["frequency"]["endKHz"] = float(freq_end)
    cfg["frequency"]["currentKHz"] = min(100.0, float(freq_end))
    cfg["direction"]["mode"] = "multi"
    cfg["direction"]["displayDeg"] = float(directions[0])
    cfg["direction"]["scanDeg"] = np.asarray(directions, dtype=float)
    cfg["direction"]["polarFrequencyKHz"] = min(100.0, float(freq_end))
    cfg["direction"]["polarSymmetry"] = "quadrant"
    cfg["solver"]["directionWorkers"] = int(max(1, workers))
    cfg["laminate"]["stiffnessGPa"] = np.asarray(stiffness_matrix_gpa, dtype=float)
    cfg["laminate"]["density"] = float(density_kg_m3)
    cfg["laminate"]["dampingRatio"] = 0.0
    cfg["laminate"]["defaultElementsPerLayer"] = 1
    cfg["laminate"]["stack"] = np.asarray(stack, dtype=float)
    return cfg


def _extract_a0(result: Mapping[str, Any], directions: Sequence[float], freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wave = np.full((len(directions), len(freq), 1), np.nan, dtype=float)
    mask = np.zeros_like(wave, dtype=bool)
    rounded_target = np.round(np.asarray(freq, dtype=float), 9)
    for d_id, deg in enumerate(directions):
        display = find_direction_result(dict(result), float(deg))
        raw_freq = np.asarray(display["frequency_vector_hz"], dtype=float).reshape(-1) / 1e3
        keep = np.isin(np.round(raw_freq, 9), rounded_target)
        if int(np.sum(keep)) != len(freq):
            raise ValueError(f"SAFE frequency grid does not match requested 1-200 kHz grid for direction {deg}.")
        used: set[int] = set()
        mode_id = select_mode_index(display, "A0", keep, used)
        if mode_id is None:
            raise ValueError(f"Could not identify A0 mode for direction {deg}.")
        k = np.real(np.asarray(display["wave_number_rad_per_m"], dtype=np.complex128))[keep, mode_id]
        wave[d_id, :, 0] = k[: len(freq)]
        mask[d_id, :, 0] = np.isfinite(wave[d_id, :, 0])
    return wave, mask


def mock_single_layup_a0_wave(stiffness_gpa: np.ndarray, directions: Sequence[float], freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(stiffness_gpa, dtype=float)
    theta = np.deg2rad(np.asarray(directions, dtype=float)).reshape(1, -1, 1, 1)
    f = np.asarray(freq, dtype=float).reshape(1, 1, -1, 1)
    c11 = c[:, 0].reshape(-1, 1, 1, 1)
    c12 = c[:, 1].reshape(-1, 1, 1, 1)
    c13 = c[:, 2].reshape(-1, 1, 1, 1)
    c22 = c[:, 3].reshape(-1, 1, 1, 1)
    c23 = c[:, 4].reshape(-1, 1, 1, 1)
    c33 = c[:, 5].reshape(-1, 1, 1, 1)
    c44 = c[:, 6].reshape(-1, 1, 1, 1)
    c55 = c[:, 7].reshape(-1, 1, 1, 1)
    c66 = c[:, 8].reshape(-1, 1, 1, 1)
    base = 9.0 + 0.018 * f * np.sqrt(np.maximum(180.0 / c11, 1e-6))
    anis = 0.12 * np.cos(2.0 * theta) * (c11 - c22) / np.maximum(c11 + c22, 1e-6)
    weak = 0.015 * np.sin(2.0 * theta) * (c12 - c13) + 0.012 * np.cos(4.0 * theta) * (c23 / np.maximum(c33, 1e-6))
    shear = 0.02 * np.sin(4.0 * theta) * (c55 - c66) + 0.006 * c44
    wave = base + anis + weak + shear
    return wave.astype(float), np.ones_like(wave, dtype=bool)


def make_phase5c_splits(c9: np.ndarray, seed: int = 20260624) -> dict[str, dict[str, list[int]]]:
    c = np.asarray(c9, dtype=float)
    n = c.shape[0]
    rng = np.random.default_rng(int(seed))
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    splits: dict[str, dict[str, list[int]]] = {
        "random_70_15_15": {
            "train": idx[:n_train].astype(int).tolist(),
            "val": idx[n_train : n_train + n_val].astype(int).tolist(),
            "test": idx[n_train + n_val :].astype(int).tolist(),
        }
    }

    z = (c - np.mean(c, axis=0, keepdims=True)) / np.maximum(np.std(c, axis=0, keepdims=True), 1e-9)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    pc = z @ vt[: min(2, vt.shape[0])].T
    order = np.argsort(pc[:, 0])
    splits["stiffness_grouped_70_15_15"] = {
        "train": order[:n_train].astype(int).tolist(),
        "val": order[n_train : n_train + n_val].astype(int).tolist(),
        "test": order[n_train + n_val :].astype(int).tolist(),
    }

    q_low = np.quantile(c[:, 0], 0.10)
    q_high = np.quantile(c[:, 0], 0.90)
    coupling = np.abs(c[:, 1]) + np.abs(c[:, 2]) + np.abs(c[:, 4])
    weak_low = np.quantile(coupling, 0.10)
    weak_high = np.quantile(coupling, 0.90)
    test_mask = (c[:, 0] <= q_low) | (c[:, 0] >= q_high) | (coupling <= weak_low) | (coupling >= weak_high)
    test_idx = np.where(test_mask)[0]
    rest = np.where(~test_mask)[0]
    rng.shuffle(rest)
    val_count = min(int(round(0.15 * n)), max(0, rest.size // 4))
    splits["stiffness_extreme_ood"] = {
        "train": rest[val_count:].astype(int).tolist(),
        "val": rest[:val_count].astype(int).tolist(),
        "test": test_idx.astype(int).tolist(),
    }
    return splits


def _write_splits(path: Path, splits: Mapping[str, Mapping[str, Sequence[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(splits), indent=2), encoding="utf-8")


def _save_dataset_checkpoint(
    path: Path,
    completed: int,
    freq: np.ndarray,
    directions: np.ndarray,
    wave: np.ndarray,
    mask: np.ndarray,
    plan: Mapping[str, np.ndarray],
    stack_rows: np.ndarray,
    layer_count: np.ndarray,
    total_thickness_mm: np.ndarray,
    material_space: str,
    layup_signature: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        completed=np.asarray(int(completed), dtype=int),
        frequency_khz=freq,
        directions_deg=directions,
        wave_number_rad_per_m=wave,
        valid_mask=mask,
        mode_labels=np.asarray(["A0"], dtype=object),
        stiffness_gpa=np.asarray(plan["stiffness_gpa"], dtype=float),
        stiffness_matrix_gpa=np.asarray(plan["stiffness_matrix_gpa"], dtype=float),
        stiffness_order=np.asarray(STIFFNESS_ORDER, dtype=object),
        engineering_constants=np.asarray(plan["engineering_constants"], dtype=float),
        engineering_order=np.asarray(ENGINEERING_ORDER, dtype=object),
        density_kg_m3=np.asarray(plan["density_kg_m3"], dtype=float),
        stack=stack_rows,
        layer_count=layer_count,
        total_thickness_mm=total_thickness_mm,
        material_space=np.asarray([material_space] * wave.shape[0], dtype=object),
        layup_signature=np.asarray([layup_signature] * wave.shape[0], dtype=object),
    )


def _load_partial_dataset(path: Path) -> tuple[int, np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as npz:
        completed = int(np.asarray(npz["completed"]).reshape(-1)[0])
        wave = np.asarray(npz["wave_number_rad_per_m"], dtype=float)
        mask = np.asarray(npz["valid_mask"], dtype=bool)
    return completed, wave, mask


def generate_single_layup_dataset(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    samples: int = 3000,
    layup: str | Sequence[float] = DEFAULT_LAYUP,
    ply_thickness_mm: float = 0.125,
    material_space: str = "free_C9",
    directions: Sequence[float] = DEFAULT_DIRECTIONS,
    freq_start: float = 1.0,
    freq_end: float = 200.0,
    freq_step: float = 1.0,
    workers: int = 4,
    resume: bool = False,
    mock_safe: bool = False,
    seed: int = 20260624,
    density_kg_m3: float = 1550.0,
    checkpoint_every: int = 10,
    run_finite_difference: bool = False,
    finite_difference_samples: int = 24,
    rebuild_derived: bool = False,
) -> dict[str, Any]:
    root = Path(out_dir)
    data_dir = root / "data"
    feature_dir = root / "features"
    target_dir = root / "targets"
    split_dir = root / "splits"
    ident_dir = root / "identifiability"
    for directory in (data_dir, feature_dir, target_dir, split_dir, ident_dir):
        directory.mkdir(parents=True, exist_ok=True)

    space = normalized_material_space(material_space)
    freq = expected_frequency_khz(freq_start, freq_end, freq_step)
    directions_arr = np.asarray(directions, dtype=float)
    stack = build_fixed_stack(layup, ply_thickness_mm)
    layup_angles = parse_layup_angles(layup)
    layup_signature = ",".join(f"{angle:g}" for angle in layup_angles)
    layer_count = np.full(int(samples), stack.shape[0], dtype=int)
    stack_rows = np.repeat(stack.reshape(1, stack.shape[0], 3), int(samples), axis=0)
    total_thickness_mm = np.full(int(samples), float(np.sum(stack[:, 0])), dtype=float)

    data_path = data_dir / "single_layup_A0_D7_dataset.npz"
    plan_path = data_dir / "single_layup_material_plan.npz"
    derived_paths = (
        feature_dir / "single_layup_A0_features.npz",
        target_dir / "single_layup_targets.npz",
        split_dir / "single_layup_splits.json",
        data_dir / "single_layup_A0_quality_report.json",
        feature_dir / "feature_quality_report.json",
    )
    if resume and plan_path.exists():
        plan = _load_material_plan(plan_path)
    else:
        plan = build_material_plan(int(samples), space, seed=seed, density_kg_m3=density_kg_m3)
        _save_material_plan(plan_path, plan)

    partial = _load_partial_dataset(data_path) if resume else None
    dataset_complete = False
    if partial is not None:
        completed, wave, mask = partial
        dataset_complete = bool(completed >= int(samples) and np.all(np.isfinite(wave[:samples])))
        if dataset_complete and all(path.exists() for path in derived_paths) and not bool(rebuild_derived):
            return {
                "dataset": str(data_path),
                "samples": int(samples),
                "skipped_existing": True,
                "derived_existing": True,
                "finite_difference": {"status": "not_requested"},
            }
    else:
        completed = 0
        wave = np.full((int(samples), len(directions_arr), len(freq), 1), np.nan, dtype=float)
        mask = np.zeros_like(wave, dtype=bool)

    if dataset_complete:
        completed = int(samples)
    elif mock_safe:
        wave[:, :, :, :], mask[:, :, :, :] = mock_single_layup_a0_wave(np.asarray(plan["stiffness_gpa"], dtype=float), directions_arr, freq)
        completed = int(samples)
    else:
        failed_log = data_dir / "failed_samples.jsonl"
        row = int(completed)
        while row < int(samples):
            print(f"[phase5c:A0] {row + 1}/{samples} material_space={space} layup={layup_signature}", flush=True)
            try:
                cfg = build_safe_config(
                    np.asarray(plan["stiffness_matrix_gpa"][row], dtype=float),
                    float(plan["density_kg_m3"][row]),
                    stack,
                    directions_arr,
                    float(freq_end),
                    float(freq_step),
                    int(workers),
                )
                result = safe_run(cfg)
                w, m = _extract_a0(result, directions_arr, freq)
                wave[row] = w
                mask[row] = m
                row += 1
                completed = row
                if checkpoint_every > 0 and (completed % int(checkpoint_every) == 0 or completed == int(samples)):
                    _save_dataset_checkpoint(data_path, completed, freq, directions_arr, wave, mask, plan, stack_rows, layer_count, total_thickness_mm, space, layup_signature)
            except Exception as exc:  # noqa: BLE001 - generation should keep a failure ledger for continuation.
                failed_log.parent.mkdir(parents=True, exist_ok=True)
                with failed_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"row": int(row), "error": str(exc)}, ensure_ascii=False) + "\n")
                replacement = build_material_plan(1, space, seed=int(seed) + 1009 * (row + 1) + int(np.sum(~np.isfinite(wave[row]))), density_kg_m3=density_kg_m3)
                for key in ("engineering_constants", "stiffness_matrix_gpa", "stiffness_gpa", "density_kg_m3", "sampling_attempts"):
                    plan[key][row] = replacement[key][0]
                _save_material_plan(plan_path, plan)

    _save_dataset_checkpoint(data_path, int(completed), freq, directions_arr, wave, mask, plan, stack_rows, layer_count, total_thickness_mm, space, layup_signature)

    q = quality_summary(freq, directions_arr, wave, mask)
    features = compute_a0_features(freq, directions_arr, wave, mask, np.asarray(plan["density_kg_m3"], dtype=float), stack_rows, layer_count)
    f_quality = feature_quality_summary(features, mask)
    c9 = np.asarray(plan["stiffness_gpa"], dtype=float)
    c6 = lamina_constrained_c6(c9)
    d6, bnorm = bending_d6_targets(np.asarray(plan["stiffness_matrix_gpa"], dtype=float), stack_rows, layer_count)
    splits = make_phase5c_splits(c9, seed=seed)

    np.savez_compressed(feature_dir / "single_layup_A0_features.npz", frequency_khz=freq, directions_deg=directions_arr, valid_mask=mask, **features)
    np.savez_compressed(
        target_dir / "single_layup_targets.npz",
        full_C9=c9,
        full_C9_order=np.asarray(STIFFNESS_ORDER, dtype=object),
        lamina_constrained_C6=c6,
        lamina_constrained_C6_order=np.asarray(C6_ORDER, dtype=object),
        bending_D6=d6,
        bending_D6_order=np.asarray(D6_ORDER, dtype=object),
        B_normalized=bnorm,
    )
    _write_splits(split_dir / "single_layup_splits.json", splits)
    write_json(data_dir / "single_layup_A0_quality_report.json", q)
    (data_dir / "single_layup_A0_quality_report.md").write_text("# Phase5c Single-Layup A0 Data Quality\n\n```json\n" + json.dumps(json_ready(q), indent=2) + "\n```\n", encoding="utf-8")
    write_json(feature_dir / "feature_quality_report.json", f_quality)
    (feature_dir / "feature_quality_report.md").write_text("# Phase5c Feature Quality\n\n```json\n" + json.dumps(json_ready(f_quality), indent=2) + "\n```\n", encoding="utf-8")

    fd_result: dict[str, Any] = {"status": "not_requested"}
    if run_finite_difference and int(finite_difference_samples) > 0 and not mock_safe:
        fd_result = run_finite_difference_identifiability(
            root=root,
            stiffness_gpa=c9,
            stack=stack,
            directions=directions_arr,
            freq=freq,
            density_kg_m3=np.asarray(plan["density_kg_m3"], dtype=float),
            sample_count=int(finite_difference_samples),
            workers=int(workers),
            relative_step=1e-3,
        )
    else:
        write_json(ident_dir / "finite_difference_report.json", {"status": "not_run", "reason": "mock_safe_or_disabled"})
        (ident_dir / "finite_difference_report.md").write_text("# Phase5c Finite-Difference Identifiability\n\nNot run in this invocation.\n", encoding="utf-8")

    return {
        "dataset": str(data_path),
        "features": str(feature_dir / "single_layup_A0_features.npz"),
        "targets": str(target_dir / "single_layup_targets.npz"),
        "splits": str(split_dir / "single_layup_splits.json"),
        "samples": int(samples),
        "completed": int(completed),
        "layup": layup_signature,
        "total_thickness_mm": float(np.sum(stack[:, 0])),
        "material_space": space,
        "data_quality": q,
        "feature_quality": f_quality,
        "finite_difference": fd_result,
    }


def representative_indices(c9: np.ndarray, count: int) -> np.ndarray:
    n = int(c9.shape[0])
    if count >= n:
        return np.arange(n, dtype=int)
    order = np.argsort(np.asarray(c9)[:, 0])
    positions = np.linspace(0, n - 1, int(count)).round().astype(int)
    return order[positions]


def _valid_matrix_from_vector(vector: np.ndarray) -> bool:
    return usable_stiffness(stiffness_vector_to_matrix_gpa(vector)[0], max_normal_condition=200.0, max_full_condition=500.0)


def _finite_difference_wave_jacobian(
    base_c9: np.ndarray,
    stack: np.ndarray,
    directions: np.ndarray,
    freq: np.ndarray,
    density_kg_m3: float,
    workers: int,
    rel_step: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    base = np.asarray(base_c9, dtype=float).reshape(-1)
    rows = []
    target_jac = []
    used_param_ids: list[int] = []
    for param_id in range(len(STIFFNESS_ORDER)):
        step = max(abs(float(base[param_id])) * float(rel_step), 1e-3)
        plus = base.copy()
        minus = base.copy()
        plus[param_id] += step
        minus[param_id] -= step
        if not (_valid_matrix_from_vector(plus) and _valid_matrix_from_vector(minus)):
            continue
        waves = []
        for vec in (plus, minus):
            cfg = build_safe_config(stiffness_vector_to_matrix_gpa(vec)[0], float(density_kg_m3), stack, directions, float(freq[-1]), float(freq[1] - freq[0]), int(workers))
            result = safe_run(cfg)
            w, _ = _extract_a0(result, directions, freq)
            waves.append(w.reshape(-1))
        rows.append((waves[0] - waves[1]) / (2.0 * step))
        used_param_ids.append(int(param_id))
        d_plus, _ = bending_d6_targets(stiffness_vector_to_matrix_gpa(plus), np.repeat(stack.reshape(1, stack.shape[0], 3), 1, axis=0), np.array([stack.shape[0]]))
        d_minus, _ = bending_d6_targets(stiffness_vector_to_matrix_gpa(minus), np.repeat(stack.reshape(1, stack.shape[0], 3), 1, axis=0), np.array([stack.shape[0]]))
        target_jac.append((d_plus[0] - d_minus[0]) / (2.0 * step))
    if not rows:
        raise RuntimeError("No valid finite-difference perturbations remained.")
    j_wave_c = np.column_stack(rows)
    j_d6_used = np.vstack(target_jac).T
    return j_wave_c, j_d6_used, used_param_ids


def _metrics_from_jacobian(jacobian: np.ndarray, parameter_names: Sequence[str]) -> dict[str, Any]:
    j = np.asarray(jacobian, dtype=float)
    j = np.nan_to_num(j, nan=0.0, posinf=0.0, neginf=0.0)
    row_norm = np.linalg.norm(j, axis=1, keepdims=True)
    balanced = j / np.maximum(row_norm, 1e-12)
    col_norm = np.linalg.norm(balanced, axis=0)
    normalized = balanced / np.maximum(col_norm.reshape(1, -1), 1e-12)
    s = np.linalg.svd(normalized, compute_uv=False)
    out: dict[str, Any] = {
        "effective_rank_1e-2": int(np.sum(s / max(float(s[0]), 1e-12) > 1e-2)) if s.size else 0,
        "rank_1e-3": int(np.sum(s / max(float(s[0]), 1e-12) > 1e-3)) if s.size else 0,
        "effective_rank_1e-4": int(np.sum(s / max(float(s[0]), 1e-12) > 1e-4)) if s.size else 0,
        "condition_number": float(s[0] / max(float(s[-1]), 1e-12)) if s.size else float("inf"),
        "min_singular_value": float(s[-1]) if s.size else 0.0,
    }
    for name, value in zip(parameter_names, col_norm):
        out[f"{name}_sensitivity"] = float(value)

    def cosine(left: str, right: str) -> float | None:
        if left not in parameter_names or right not in parameter_names:
            return None
        li = list(parameter_names).index(left)
        ri = list(parameter_names).index(right)
        denom = max(float(np.linalg.norm(normalized[:, li]) * np.linalg.norm(normalized[:, ri])), 1e-12)
        return float(np.dot(normalized[:, li], normalized[:, ri]) / denom)

    c12_c13 = cosine("C12", "C13")
    c23_c33 = cosine("C23", "C33")
    if c12_c13 is not None:
        out["C12_C13_cosine"] = c12_c13
    if c23_c33 is not None:
        out["C23_C33_cosine"] = c23_c33
    return out


def run_finite_difference_identifiability(
    root: str | Path,
    stiffness_gpa: np.ndarray,
    stack: np.ndarray,
    directions: np.ndarray,
    freq: np.ndarray,
    density_kg_m3: np.ndarray,
    sample_count: int = 24,
    workers: int = 4,
    relative_step: float = 1e-3,
) -> dict[str, Any]:
    base = Path(root)
    ident_dir = base / "identifiability"
    ident_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    indices = representative_indices(np.asarray(stiffness_gpa, dtype=float), int(sample_count))
    for case_id, sample_id in enumerate(indices):
        print(f"[phase5c:FD] {case_id + 1}/{len(indices)} sample={sample_id}", flush=True)
        j_wave_c, j_d6_used, used_param_ids = _finite_difference_wave_jacobian(
            np.asarray(stiffness_gpa[sample_id], dtype=float),
            np.asarray(stack, dtype=float),
            np.asarray(directions, dtype=float),
            np.asarray(freq, dtype=float),
            float(density_kg_m3[sample_id]),
            int(workers),
            rel_step=float(relative_step),
        )
        used_names = tuple(STIFFNESS_ORDER[param_id] for param_id in used_param_ids)
        c6_used = C6_FROM_C9[:, used_param_ids]
        target_spaces = {
            "full_C9": (j_wave_c, used_names),
            "lamina_constrained_C6": (j_wave_c @ np.linalg.pinv(c6_used), C6_ORDER),
            "bending_D6": (j_wave_c @ np.linalg.pinv(j_d6_used), D6_ORDER),
        }
        for target_name, (jac, names) in target_spaces.items():
            rows.append({"case_id": int(case_id), "sample_id": int(sample_id), "target": target_name, **_metrics_from_jacobian(jac, names)})
        write_csv(ident_dir / "finite_difference_summary.csv", rows)
    worst: dict[str, Any] = {}
    for target in sorted({row["target"] for row in rows}):
        target_rows = [row for row in rows if row["target"] == target]
        worst[target] = min(target_rows, key=lambda row: float(row.get("min_singular_value", 0.0)))
    payload = {"status": "complete", "sample_count": int(len(indices)), "relative_step": float(relative_step), "rows": rows, "worst_cases": worst}
    write_json(ident_dir / "finite_difference_report.json", payload)
    lines = ["# Phase5c Finite-Difference Identifiability", "", f"Representative samples: {len(indices)}", ""]
    for target, row in worst.items():
        lines.append(f"- {target}: worst sample {row['sample_id']}, rank@1e-3={row.get('rank_1e-3')}, condition={row.get('condition_number'):.6g}")
    (ident_dir / "finite_difference_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": "complete", "sample_count": int(len(indices)), "summary": str(ident_dir / "finite_difference_summary.csv")}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--layup", default=DEFAULT_LAYUP)
    parser.add_argument("--ply-thickness-mm", type=float, default=0.125)
    parser.add_argument("--material-space", default="free_C9", choices=("free_C9", "free_C9_orthotropic", "lamina_C6", "lamina_C6_transverse_isotropy"))
    parser.add_argument("--directions", default="0,15,30,45,60,75,90")
    parser.add_argument("--freq-start", type=float, default=1.0)
    parser.add_argument("--freq-end", type=float, default=200.0)
    parser.add_argument("--freq-step", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mock-safe", action="store_true")
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--density-kg-m3", type=float, default=1550.0)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--finite-difference-samples", type=int, default=24)
    parser.add_argument("--run-finite-difference", action="store_true")
    parser.add_argument("--skip-finite-difference", action="store_true")
    parser.add_argument("--no-finite-difference", action="store_true")
    parser.add_argument("--rebuild-derived", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if bool(args.run_finite_difference) and (bool(args.skip_finite_difference) or bool(args.no_finite_difference)):
        raise SystemExit("--run-finite-difference conflicts with --skip-finite-difference/--no-finite-difference.")
    result = generate_single_layup_dataset(
        out_dir=args.out_dir,
        samples=args.samples,
        layup=args.layup,
        ply_thickness_mm=args.ply_thickness_mm,
        material_space=args.material_space,
        directions=parse_csv_floats(args.directions),
        freq_start=args.freq_start,
        freq_end=args.freq_end,
        freq_step=args.freq_step,
        workers=args.workers,
        resume=args.resume,
        mock_safe=args.mock_safe,
        seed=args.seed,
        density_kg_m3=args.density_kg_m3,
        checkpoint_every=args.checkpoint_every,
        run_finite_difference=bool(args.run_finite_difference),
        finite_difference_samples=args.finite_difference_samples,
        rebuild_derived=bool(args.rebuild_derived),
    )
    print(json.dumps(json_ready(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
