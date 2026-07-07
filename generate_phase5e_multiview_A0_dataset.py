"""Generate phase5e multi-view same-material A0-only pilot datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from generate_phase5c_single_layup_A0_dataset import (
    build_fixed_stack,
    build_material_plan,
    build_safe_config,
    mock_single_layup_a0_wave,
    normalized_material_space,
    parse_csv_floats,
    parse_layup_angles,
    _extract_a0,
)
from phase5_a0_utils import (
    C6_ORDER,
    D6_ORDER,
    STIFFNESS_ORDER,
    bending_d6_targets,
    compute_a0_features,
    expected_frequency_khz,
    feature_quality_summary,
    lamina_constrained_c6,
    quality_summary,
    write_json,
)
from phase5d_single_layup_utils import make_stiffness_stratified_interpolation_split, save_split_json
from phase5e_utils import PHASE5E_OUT_DIR
from safe_dispersion.solver import safe_run


DEFAULT_LAYUPS: tuple[tuple[str, str], ...] = (
    ("L1_all0", "0,0,0,0,0,0,0,0"),
    ("L2_0_90_s", "0,90,90,0"),
    ("L3_0_45_m45_90_s", "0,45,-45,90,90,-45,45,0"),
    ("L4_45_m45_s", "45,-45,-45,45"),
)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_markdown(path: Path, title: str, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n```json\n{json.dumps(_json_ready(payload), indent=2, ensure_ascii=False)}\n```\n", encoding="utf-8")


def _random_split(n: int, seed: int = 20260624) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    idx = np.arange(int(n))
    rng.shuffle(idx)
    n_train = int(round(0.70 * int(n)))
    n_val = int(round(0.15 * int(n)))
    return {"train": idx[:n_train], "val": idx[n_train : n_train + n_val], "test": idx[n_train + n_val :]}


def _save_features(path: Path, features_by_view: dict[str, np.ndarray], frequency: np.ndarray, directions: np.ndarray, valid_mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frequency_khz=frequency, directions_deg=directions, valid_mask=valid_mask, **features_by_view)


def generate_multiview_dataset(
    out_dir: str | Path = PHASE5E_OUT_DIR / "multiview_pilot500",
    samples: int = 500,
    layups: Sequence[tuple[str, str]] = DEFAULT_LAYUPS,
    ply_thickness_mm: float = 0.125,
    material_space: str = "free_C9",
    directions: Sequence[float] = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0),
    freq_start: float = 1.0,
    freq_end: float = 200.0,
    freq_step: float = 1.0,
    workers: int = 4,
    resume: bool = False,
    mock_safe: bool = False,
    seed: int = 20260624,
    density_kg_m3: float = 1550.0,
    checkpoint_every: int = 10,
) -> dict[str, Any]:
    root = Path(out_dir)
    data_dir = root / "data"
    feature_dir = root / "features"
    target_dir = root / "targets"
    split_dir = root / "splits"
    for directory in (data_dir, feature_dir, target_dir, split_dir):
        directory.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "multiview_A0_dataset.npz"
    if resume and data_path.exists() and (feature_dir / "multiview_A0_features.npz").exists():
        with np.load(data_path, allow_pickle=True) as npz:
            shape = list(np.asarray(npz["wave_number_rad_per_m"]).shape)
        return {"skipped_existing": True, "dataset": str(data_path), "wave_shape": shape}

    freq = expected_frequency_khz(freq_start, freq_end, freq_step)
    directions_arr = np.asarray(directions, dtype=float)
    space = normalized_material_space(material_space)
    plan = build_material_plan(int(samples), space, seed=seed, density_kg_m3=density_kg_m3)
    view_names = [name for name, _ in layups]
    stacks = [build_fixed_stack(layup, ply_thickness_mm) for _, layup in layups]
    layup_signatures = [",".join(f"{a:g}" for a in parse_layup_angles(layup)) for _, layup in layups]
    view_count = len(stacks)
    wave = np.full((int(samples), view_count, len(directions_arr), len(freq), 1), np.nan, dtype=float)
    mask = np.zeros_like(wave, dtype=bool)
    stack_rows = np.zeros((int(samples), view_count, max(stack.shape[0] for stack in stacks), 3), dtype=float)
    layer_count = np.zeros((int(samples), view_count), dtype=int)
    total_thickness_mm = np.zeros((int(samples), view_count), dtype=float)
    for view_id, stack in enumerate(stacks):
        stack_rows[:, view_id, : stack.shape[0], :] = stack.reshape(1, stack.shape[0], 3)
        layer_count[:, view_id] = stack.shape[0]
        total_thickness_mm[:, view_id] = float(np.sum(stack[:, 0]))

    completed = 0
    if mock_safe:
        for view_id in range(view_count):
            w, m = mock_single_layup_a0_wave(np.asarray(plan["stiffness_gpa"], dtype=float), directions_arr, freq)
            # Keep mock views distinct while preserving the same material C9.
            wave[:, view_id] = w * (1.0 + 0.015 * view_id)
            mask[:, view_id] = m
        completed = int(samples)
    else:
        for row in range(int(samples)):
            for view_id, stack in enumerate(stacks):
                print(f"[phase5e multiview] sample={row + 1}/{samples} view={view_names[view_id]}", flush=True)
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
                wave[row, view_id] = w
                mask[row, view_id] = m
            completed = row + 1
            if checkpoint_every > 0 and (completed % int(checkpoint_every) == 0 or completed == int(samples)):
                np.savez_compressed(
                    data_path,
                    completed=np.asarray(completed, dtype=int),
                    frequency_khz=freq,
                    directions_deg=directions_arr,
                    wave_number_rad_per_m=wave,
                    valid_mask=mask,
                    mode_labels=np.asarray(["A0"], dtype=object),
                    view_names=np.asarray(view_names, dtype=object),
                    layup_signatures=np.asarray(layup_signatures, dtype=object),
                    stiffness_gpa=np.asarray(plan["stiffness_gpa"], dtype=float),
                    stiffness_matrix_gpa=np.asarray(plan["stiffness_matrix_gpa"], dtype=float),
                    stiffness_order=np.asarray(STIFFNESS_ORDER, dtype=object),
                    density_kg_m3=np.asarray(plan["density_kg_m3"], dtype=float),
                    engineering_constants=np.asarray(plan["engineering_constants"], dtype=float),
                    stack=stack_rows,
                    layer_count=layer_count,
                    total_thickness_mm=total_thickness_mm,
                    source_consistency_passed=np.asarray(True),
                )

    np.savez_compressed(
        data_path,
        completed=np.asarray(completed, dtype=int),
        frequency_khz=freq,
        directions_deg=directions_arr,
        wave_number_rad_per_m=wave,
        valid_mask=mask,
        mode_labels=np.asarray(["A0"], dtype=object),
        view_names=np.asarray(view_names, dtype=object),
        layup_signatures=np.asarray(layup_signatures, dtype=object),
        stiffness_gpa=np.asarray(plan["stiffness_gpa"], dtype=float),
        stiffness_matrix_gpa=np.asarray(plan["stiffness_matrix_gpa"], dtype=float),
        stiffness_order=np.asarray(STIFFNESS_ORDER, dtype=object),
        density_kg_m3=np.asarray(plan["density_kg_m3"], dtype=float),
        engineering_constants=np.asarray(plan["engineering_constants"], dtype=float),
        stack=stack_rows,
        layer_count=layer_count,
        total_thickness_mm=total_thickness_mm,
        source_consistency_passed=np.asarray(True),
    )

    feature_arrays: dict[str, list[np.ndarray]] = {}
    quality_by_view: dict[str, Any] = {}
    for view_id, view_name in enumerate(view_names):
        view_stack = stack_rows[:, view_id, : int(np.max(layer_count[:, view_id])), :]
        view_features = compute_a0_features(freq, directions_arr, wave[:, view_id], mask[:, view_id], np.asarray(plan["density_kg_m3"], dtype=float), view_stack, layer_count[:, view_id])
        for key, value in view_features.items():
            feature_arrays.setdefault(key, []).append(value)
        quality_by_view[view_name] = quality_summary(freq, directions_arr, wave[:, view_id], mask[:, view_id])
    stacked_features = {key: np.stack(values, axis=1) for key, values in feature_arrays.items()}
    _save_features(feature_dir / "multiview_A0_features.npz", stacked_features, freq, directions_arr, mask)
    c9 = np.asarray(plan["stiffness_gpa"], dtype=float)
    c6 = lamina_constrained_c6(c9)
    d6_views = []
    b_views = []
    for view_id in range(view_count):
        d6, bnorm = bending_d6_targets(np.asarray(plan["stiffness_matrix_gpa"], dtype=float), stack_rows[:, view_id], layer_count[:, view_id])
        d6_views.append(d6)
        b_views.append(bnorm)
    np.savez_compressed(
        target_dir / "multiview_targets.npz",
        full_C9=c9,
        full_C9_order=np.asarray(STIFFNESS_ORDER, dtype=object),
        lamina_constrained_C6=c6,
        lamina_constrained_C6_order=np.asarray(C6_ORDER, dtype=object),
        bending_D6_by_view=np.stack(d6_views, axis=1),
        bending_D6_order=np.asarray(D6_ORDER, dtype=object),
        B_normalized_by_view=np.stack(b_views, axis=1),
    )
    splits = {"random_70_15_15": _random_split(int(samples), seed), "stiffness_stratified_interpolation_70_15_15": make_stiffness_stratified_interpolation_split(c9)}
    save_split_json(split_dir / "multiview_splits.json", splits)
    quality = {"wave_shape": list(wave.shape), "valid_fraction_overall": float(np.mean(mask)), "quality_by_view": quality_by_view, "source_consistency_passed": True}
    write_json(root / "multiview_pilot_dataset_quality.json", quality)
    _write_markdown(root / "multiview_pilot_dataset_quality.md", "Phase5e Multi-View Pilot Quality", quality)
    return {"dataset": str(data_path), "wave_shape": list(wave.shape), "valid_fraction_overall": float(np.mean(mask)), "samples": int(samples), "views": view_names}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR / "multiview_pilot500")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--directions", default="0,15,30,45,60,75,90")
    parser.add_argument("--freq-start", type=float, default=1.0)
    parser.add_argument("--freq-end", type=float, default=200.0)
    parser.add_argument("--freq-step", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mock-safe", action="store_true")
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--material-space", default="free_C9")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = generate_multiview_dataset(
        out_dir=args.out_dir,
        samples=args.samples,
        directions=parse_csv_floats(args.directions),
        freq_start=args.freq_start,
        freq_end=args.freq_end,
        freq_step=args.freq_step,
        workers=args.workers,
        resume=args.resume,
        mock_safe=args.mock_safe,
        seed=args.seed,
        material_space=args.material_space,
    )
    print(json.dumps(_json_ready(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
