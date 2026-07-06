"""Run phase5d target-parameterization experiments for full_C9 validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from generate_phase5c_single_layup_A0_dataset import stiffness_from_engineering_constants
from phase5_a0_utils import STIFFNESS_ORDER, write_csv
from phase5d_single_layup_utils import load_phase5c_splits, make_stiffness_stratified_interpolation_split, summarize_metric_rows
from phase5d_validation_utils import VALIDATION_OUT_DIR, VALIDATION_SPLIT_NAME, c9_combination_targets, phase5d_feature_stack
from run_phase5_A0_only_training import metrics_row
from run_phase5c_single_layup_training import load_phase5c_data
from run_phase5d_C9_models import _predict_model, _spd_valid_rate


def _splits(data, out: Path):
    splits = dict(data.splits)
    v2 = out / "splits" / "single_layup_splits_v2.json"
    if v2.exists():
        splits.update(load_phase5c_splits(v2))
    if VALIDATION_SPLIT_NAME not in splits:
        splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(data.targets["full_C9"])
    return {name: splits[name] for name in ("random_70_15_15", VALIDATION_SPLIT_NAME, "stiffness_grouped_70_15_15") if name in splits}


def _load_engineering(root: Path) -> np.ndarray | None:
    path = root / "data" / "single_layup_A0_D7_dataset.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as npz:
        return np.asarray(npz["engineering_constants"], dtype=np.float32) if "engineering_constants" in npz.files else None


def _engineering_to_c9_batch(values: np.ndarray) -> np.ndarray:
    rows = []
    for row in np.asarray(values, dtype=float):
        clean = row.copy()
        clean[:3] = np.maximum(clean[:3], 1e-3)
        clean[6:] = np.maximum(clean[6:], 1e-3)
        clean[3:6] = np.clip(clean[3:6], -0.49, 0.49)
        try:
            _, c9 = stiffness_from_engineering_constants(clean)
        except Exception:
            c9 = np.full(9, np.nan)
        rows.append(c9)
    return np.nan_to_num(np.vstack(rows), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def run_target_parameterization(root: str | Path, out_dir: str | Path, resume: bool = False) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "target_parameterization_results.csv"
    if resume and path.exists():
        return {"skipped_existing": True, "results": str(path)}
    splits = _splits(data, out)
    c9 = data.targets["full_C9"]
    d6 = data.targets["bending_D6"]
    combo, _ = c9_combination_targets(c9)
    engineering = _load_engineering(Path(root))
    x, fourier = phase5d_feature_stack(data.features, data.fourier, "combined_all")
    rows: list[dict[str, Any]] = []
    parameterizations: list[tuple[str, np.ndarray, float]] = [
        ("direct_C9", c9, 0.0),
        ("C9_plus_combinations_aux_0.05", np.column_stack([c9, combo * np.sqrt(0.05)]), 0.05),
        ("C9_plus_combinations_aux_0.10", np.column_stack([c9, combo * np.sqrt(0.10)]), 0.10),
    ]
    for lam in (0.01, 0.03, 0.05, 0.10):
        parameterizations.append((f"C9_plus_D6_aux_{lam:g}", np.column_stack([c9, d6 * np.sqrt(lam)]), lam))
    if engineering is not None:
        parameterizations.append(("engineering_constants_target", engineering, 0.0))
    for split_name, split in splits.items():
        for parameterization, y_aug, aux_weight in parameterizations:
            for model_name in ("ridge", "A0PolarFourierNet"):
                started = time.time()
                print(f"[phase5d target] {parameterization} | {model_name} | {split_name}", flush=True)
                pred_aug, info = _predict_model(model_name, x, fourier, y_aug, split, 20260624)
                pred_c9 = _engineering_to_c9_batch(pred_aug) if parameterization == "engineering_constants_target" else pred_aug[:, :9]
                row = {
                    "parameterization": parameterization,
                    "model": model_name,
                    "input_config": "combined_all",
                    "split": split_name,
                    "aux_weight": float(aux_weight),
                    "lambda_lamina_prior": 0.0,
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred_c9),
                    **info,
                    **metrics_row(c9[split["test"]], pred_c9, list(STIFFNESS_ORDER)),
                }
                rows.append(row)
                write_csv(path, rows)
    write_csv(out / "target_parameterization_summary.csv", summarize_metric_rows(rows, ["parameterization", "model", "input_config", "split"]))
    return {"results": str(path), "rows": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_target_parameterization(args.root, args.out_dir, args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
