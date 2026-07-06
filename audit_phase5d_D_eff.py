"""Audit D_eff features for leakage and diagnostic value in phase5d."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv, write_json
from phase5d_validation_utils import VALIDATION_OUT_DIR, permutation_r2_diagnostics, phase5d_feature_stack, train_test_linear_r2


def _load_feature_target(root: Path) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    feature_path = root / "features" / "single_layup_A0_features.npz"
    target_path = root / "targets" / "single_layup_targets.npz"
    if not feature_path.exists() or not target_path.exists():
        raise FileNotFoundError("Missing phase5c features or targets.")
    with np.load(feature_path, allow_pickle=True) as npz:
        features = {name: np.asarray(npz[name]) for name in npz.files if name not in {"frequency_khz", "directions_deg"}}
        fourier = np.asarray(npz["fourier_coefficients"])
    with np.load(target_path, allow_pickle=True) as npz:
        targets = {"full_C9": np.asarray(npz["full_C9"]), "bending_D6": np.asarray(npz["bending_D6"])}
    return features, fourier, targets


def permutation_r2_drop(x: np.ndarray, y: np.ndarray, seed: int = 20260624) -> dict[str, float]:
    return permutation_r2_diagnostics(x, y, seed=seed)


def audit_D_eff(root: str | Path, out_dir: str | Path, include_neural: bool = False) -> dict[str, Any]:
    source = Path(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    features, fourier, targets = _load_feature_target(source)
    configs = [
        "raw_k",
        "raw_fourier_no_D_eff",
        "D_eff_only",
        "anisotropy_only",
        "raw_fourier_D_eff",
        "raw_fourier_anisotropy",
        "raw_fourier_D_eff_anisotropy",
        "k_cp_cg_derivatives",
    ]
    ablation_rows: list[dict[str, Any]] = []
    for target_name, target in targets.items():
        for config in configs:
            x, _ = phase5d_feature_stack(features, fourier, config)
            r2 = train_test_linear_r2(x, target)
            ablation_rows.append({"target": target_name, "model": "ridge_probe", "input_config": config, "macro_r2": r2})
    write_csv(out / "D_eff_ablation_results.csv", ablation_rows)

    permutation_rows: list[dict[str, Any]] = []
    for target_name, target in targets.items():
        for config in ("D_eff_only", "raw_fourier_D_eff", "raw_fourier_D_eff_anisotropy"):
            x, _ = phase5d_feature_stack(features, fourier, config)
            permutation_rows.append({"target": target_name, "input_config": config, **permutation_r2_drop(x, target)})
    write_csv(out / "D_eff_permutation_results.csv", permutation_rows)

    def best(config: str, target: str) -> float | None:
        vals = [row["macro_r2"] for row in ablation_rows if row["input_config"] == config and row["target"] == target]
        return float(max(vals)) if vals else None

    full_gain = None
    raw = best("raw_fourier_no_D_eff", "full_C9")
    with_d = best("raw_fourier_D_eff_anisotropy", "full_C9")
    if raw is not None and with_d is not None:
        full_gain = float(with_d - raw)
    potential_leakage = any(
        row["target_permutation_r2"] > row["baseline_r2"] - 0.05
        for row in permutation_rows
        if np.isfinite(row["baseline_r2"]) and np.isfinite(row["target_permutation_r2"])
    )
    payload = {
        "D_eff_source_rule": "D_eff is computed from wave_number_rad_per_m, frequency_khz, density, and laminate thickness only.",
        "forbidden_inputs_for_D_eff": ["stiffness_gpa", "stiffness_matrix_gpa", "bending_D6", "ABD", "engineering_constants"],
        "potential_leakage": bool(potential_leakage),
        "D_eff_full_C9_gain": full_gain,
        "ablation_rows": len(ablation_rows),
        "permutation_rows": len(permutation_rows),
    }
    write_json(out / "D_eff_audit_report.json", payload)
    lines = [
        "# Phase5d D_eff Audit",
        "",
        f"- potential leakage: `{payload['potential_leakage']}`",
        f"- D_eff full_C9 gain over no-D_eff: `{payload['D_eff_full_C9_gain']}`",
        "",
        "D_eff is accepted as valid only because it is derived from measured A0 k, frequency, density, and thickness. This audit does not construct D_eff from C9, ABD, or bending_D6.",
    ]
    (out / "D_eff_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    args = parser.parse_args()
    print(json.dumps(audit_D_eff(args.root, args.out_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
