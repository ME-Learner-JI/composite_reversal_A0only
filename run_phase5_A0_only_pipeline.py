"""Generate phase5 A0-only 7-direction data, features, targets, and diagnostics."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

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
    parse_float_csv,
    quality_summary,
    stiffness_vector_to_matrix_gpa,
    write_csv,
    write_json,
)
from safe_dispersion.config import default_config
from safe_dispersion.solver import safe_run
from generate_random_laminate_dataset import find_direction_result, select_mode_index


@dataclass
class SourceRows:
    path: Path
    stiffness_gpa: np.ndarray
    stiffness_matrix_gpa: np.ndarray
    density_kg_m3: np.ndarray
    stack: np.ndarray
    layer_count: np.ndarray
    total_thickness_mm: np.ndarray
    material_family: np.ndarray
    layup_signature: np.ndarray
    preset_name: np.ndarray
    source_sample_id: np.ndarray


def _field(data: Mapping[str, Any], name: str, default: Any = None) -> Any:
    return data[name] if name in data else default


def load_source_rows(path: str | Path) -> SourceRows:
    p = Path(path)
    with np.load(p, allow_pickle=True) as npz:
        completed = int(np.asarray(_field(npz, "completed", npz["stiffness_gpa"].shape[0])).reshape(-1)[0])
        stiffness = np.asarray(npz["stiffness_gpa"][:completed], dtype=float)
        if "stiffness_matrix_gpa" in npz:
            matrix = np.asarray(npz["stiffness_matrix_gpa"][:completed], dtype=float)
        else:
            matrix = stiffness_vector_to_matrix_gpa(stiffness)
        stack = np.asarray(npz["stack"][:completed], dtype=float)
        layer_count = np.asarray(npz["layer_count"][:completed], dtype=int)
        density = np.asarray(npz["density_kg_m3"][:completed], dtype=float)
        total = np.asarray(_field(npz, "total_thickness_mm", np.array([np.nansum(s[: int(n), 0]) for s, n in zip(stack, layer_count)]))[:completed], dtype=float)
        source_ids = np.asarray(_field(npz, "source_sample_id", np.arange(completed))[:completed], dtype=int)
        material = np.asarray(_field(npz, "material_family", np.array(["carbon_epoxy"] * completed, dtype=object))[:completed], dtype=object)
        layup = np.asarray(_field(npz, "layup_signature", _field(npz, "angle_sequence_signature", np.array([""] * completed, dtype=object)))[:completed], dtype=object)
        preset = np.asarray(_field(npz, "preset_name", np.array([""] * completed, dtype=object))[:completed], dtype=object)
    return SourceRows(p, stiffness, matrix, density, stack, layer_count, total, material, layup, preset, source_ids)


def select_pilot_indices(source: SourceRows, samples: int, seed: int = 20260624) -> np.ndarray:
    n = source.stiffness_gpa.shape[0]
    samples = min(int(samples), n)
    rng = np.random.default_rng(int(seed))
    features = np.column_stack(
        [
            source.stiffness_gpa[:, [0, 1, 2, 3, 4, 5]],
            source.density_kg_m3.reshape(-1, 1),
            source.total_thickness_mm.reshape(-1, 1),
            source.layer_count.reshape(-1, 1),
        ]
    ).astype(float)
    features = (features - np.nanmean(features, axis=0)) / np.maximum(np.nanstd(features, axis=0), 1e-9)
    first = int(rng.integers(0, n))
    selected = [first]
    dist = np.linalg.norm(features - features[first], axis=1)
    while len(selected) < samples:
        idx = int(np.argmax(dist))
        selected.append(idx)
        dist = np.minimum(dist, np.linalg.norm(features - features[idx], axis=1))
    return np.asarray(selected, dtype=int)


def build_safe_config_from_source(source: SourceRows, row: int, directions: Sequence[float], freq_end: float, freq_step: float, workers: int) -> dict:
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
    cfg["laminate"]["stiffnessGPa"] = np.asarray(source.stiffness_matrix_gpa[row], dtype=float)
    cfg["laminate"]["density"] = float(source.density_kg_m3[row])
    cfg["laminate"]["dampingRatio"] = 0.0
    cfg["laminate"]["defaultElementsPerLayer"] = 1
    cfg["laminate"]["stack"] = np.asarray(source.stack[row, : int(source.layer_count[row])], dtype=float)
    return cfg


def _extract_a0(result: dict, directions: Sequence[float], freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wave = np.full((len(directions), len(freq), 1), np.nan, dtype=float)
    mask = np.zeros_like(wave, dtype=bool)
    for d_id, deg in enumerate(directions):
        display = find_direction_result(result, float(deg))
        raw_freq = np.asarray(display["frequency_vector_hz"], dtype=float).reshape(-1) / 1e3
        keep = np.isin(np.round(raw_freq, 9), np.round(freq, 9))
        used: set[int] = set()
        mode_id = select_mode_index(display, "A0", keep, used)
        if mode_id is None:
            continue
        k = np.real(np.asarray(display["wave_number_rad_per_m"], dtype=np.complex128))[keep, mode_id]
        wave[d_id, :, 0] = k[: len(freq)]
        mask[d_id, :, 0] = np.isfinite(wave[d_id, :, 0])
    return wave, mask


def mock_a0_wave(source: SourceRows, indices: np.ndarray, directions: Sequence[float], freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(np.asarray(directions, dtype=float)).reshape(1, -1, 1, 1)
    f = freq.reshape(1, 1, -1, 1)
    c11 = source.stiffness_gpa[indices, 0].reshape(-1, 1, 1, 1)
    c22 = source.stiffness_gpa[indices, 3].reshape(-1, 1, 1, 1)
    h = source.total_thickness_mm[indices].reshape(-1, 1, 1, 1)
    wave = 2.0 + 0.05 * f * np.sqrt(np.maximum(c11, 1.0)) / 10.0 + 0.03 * f * np.cos(2 * theta) * np.sqrt(np.maximum(c22, 1.0)) / 10.0 + 0.1 * h
    return wave.astype(float), np.ones_like(wave, dtype=bool)


def generate_a0_dataset(
    source_path: str | Path,
    out_dir: str | Path,
    samples: int = 500,
    directions: Sequence[float] = (0, 15, 30, 45, 60, 75, 90),
    freq_start: float = 1.0,
    freq_end: float = 200.0,
    freq_step: float = 1.0,
    workers: int = 4,
    resume: bool = False,
    mock_safe: bool = False,
    seed: int = 20260624,
) -> dict[str, Any]:
    root = Path(out_dir)
    data_dir = root / "data"
    feature_dir = root / "features"
    target_dir = root / "targets"
    ident_dir = root / "identifiability"
    data_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    ident_dir.mkdir(parents=True, exist_ok=True)
    source = load_source_rows(source_path)
    freq = expected_frequency_khz(freq_start, freq_end, freq_step)
    directions_arr = np.asarray(directions, dtype=float)
    indices = select_pilot_indices(source, samples, seed=seed) if samples < source.stiffness_gpa.shape[0] else np.arange(source.stiffness_gpa.shape[0], dtype=int)
    label = "pilot500" if len(indices) <= 500 else "full3000"
    npz_path = data_dir / f"A0_D7_1to200k_{label}.npz"
    if resume and npz_path.exists():
        return {"dataset": str(npz_path), "skipped_existing": True}
    if mock_safe:
        wave, mask = mock_a0_wave(source, indices, directions_arr, freq)
    else:
        wave = np.full((len(indices), len(directions_arr), len(freq), 1), np.nan, dtype=float)
        mask = np.zeros_like(wave, dtype=bool)
        for out_i, src_i in enumerate(indices):
            print(f"[phase5:A0] {out_i + 1}/{len(indices)} source={src_i}", flush=True)
            cfg = build_safe_config_from_source(source, int(src_i), directions_arr, float(freq_end), float(freq_step), int(workers))
            result = safe_run(cfg)
            w, m = _extract_a0(result, directions_arr, freq)
            wave[out_i] = w
            mask[out_i] = m
    q = quality_summary(freq, directions_arr, wave, mask)
    features = compute_a0_features(freq, directions_arr, wave, mask, source.density_kg_m3[indices], source.stack[indices], source.layer_count[indices])
    f_quality = feature_quality_summary(features, mask)
    c6 = lamina_constrained_c6(source.stiffness_gpa[indices])
    d6, bnorm = bending_d6_targets(source.stiffness_matrix_gpa[indices], source.stack[indices], source.layer_count[indices])
    np.savez_compressed(
        npz_path,
        completed=np.asarray(len(indices)),
        frequency_khz=freq,
        directions_deg=directions_arr,
        wave_number_rad_per_m=wave,
        valid_mask=mask,
        mode_labels=np.asarray(["A0"], dtype=object),
        source_sample_id=source.source_sample_id[indices],
        stiffness_gpa=source.stiffness_gpa[indices],
        stiffness_matrix_gpa=source.stiffness_matrix_gpa[indices],
        density_kg_m3=source.density_kg_m3[indices],
        stack=source.stack[indices],
        layer_count=source.layer_count[indices],
        total_thickness_mm=source.total_thickness_mm[indices],
        material_family=source.material_family[indices],
        layup_signature=source.layup_signature[indices],
        preset_name=source.preset_name[indices],
        stiffness_order=np.asarray(STIFFNESS_ORDER, dtype=object),
    )
    np.savez_compressed(feature_dir / "A0_D7_features.npz", frequency_khz=freq, directions_deg=directions_arr, valid_mask=mask, **features)
    np.savez_compressed(
        target_dir / "targets_A0_phase5.npz",
        full_C9=source.stiffness_gpa[indices],
        full_C9_order=np.asarray(STIFFNESS_ORDER, dtype=object),
        lamina_constrained_C6=c6,
        lamina_constrained_C6_order=np.asarray(C6_ORDER, dtype=object),
        bending_D6=d6,
        bending_D6_order=np.asarray(D6_ORDER, dtype=object),
        B_normalized=bnorm,
    )
    write_json(data_dir / "A0_D7_quality_report.json", q)
    (data_dir / "A0_D7_quality_report.md").write_text("# A0 Data Quality\n\n```json\n" + json.dumps(q, indent=2) + "\n```\n", encoding="utf-8")
    write_json(feature_dir / "feature_quality_report.json", f_quality)
    (feature_dir / "feature_quality_report.md").write_text("# A0 Feature Quality\n\n```json\n" + json.dumps(f_quality, indent=2) + "\n```\n", encoding="utf-8")
    rows = proxy_identifiability_rows(source.stiffness_gpa[indices], c6, d6)
    write_csv(ident_dir / "A0_identifiability_summary.csv", rows)
    write_json(ident_dir / "A0_identifiability_report.json", {"note": "Proxy target covariance diagnostics. True SAFE finite-difference should be run on server for final evidence.", "rows": rows})
    (ident_dir / "A0_identifiability_report.md").write_text("# A0 Identifiability Report\n\nProxy covariance diagnostics written to CSV. True SAFE finite-difference is reserved for server execution.\n", encoding="utf-8")
    return {"dataset": str(npz_path), "quality": q, "feature_quality": f_quality, "samples": int(len(indices))}


def proxy_identifiability_rows(c9: np.ndarray, c6: np.ndarray, d6: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for name, arr in (("full_C9", c9), ("lamina_constrained_C6", c6), ("bending_D6", d6)):
        x = np.asarray(arr, dtype=float)
        x = (x - np.mean(x, axis=0)) / np.maximum(np.std(x, axis=0), 1e-9)
        cov = x.T @ x / max(1, x.shape[0] - 1)
        s = np.linalg.svd(cov, compute_uv=False)
        rows.append(
            {
                "target": name,
                "rank_1e-3": int(np.sum(s / max(s[0], 1e-12) > 1e-3)),
                "condition_number": float(s[0] / max(s[-1], 1e-12)),
                "min_singular_value": float(s[-1]),
                "note": "proxy_target_covariance_not_SAFE_finite_difference",
            }
        )
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/phase5_A0_only"))
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--directions", default="0,15,30,45,60,75,90")
    p.add_argument("--freq-start", type=float, default=1.0)
    p.add_argument("--freq-end", type=float, default=200.0)
    p.add_argument("--freq-step", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mock-safe", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    result = generate_a0_dataset(
        args.source,
        args.out_dir,
        args.samples,
        parse_float_csv(args.directions),
        args.freq_start,
        args.freq_end,
        args.freq_step,
        args.workers,
        args.resume,
        args.mock_safe,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
