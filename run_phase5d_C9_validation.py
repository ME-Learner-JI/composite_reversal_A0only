"""Validate full_C9 on phase5c data across interpolation and OOD splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv, write_json
from phase5d_single_layup_utils import load_phase5c_splits, make_stiffness_stratified_interpolation_split, summarize_metric_rows
from phase5d_validation_utils import VALIDATION_OUT_DIR, VALIDATION_SPLIT_NAME, phase5d_feature_stack
from run_phase5_A0_only_training import metrics_row
from run_phase5c_single_layup_training import load_phase5c_data
from run_phase5d_C9_models import _predict_model, _spd_valid_rate


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _validation_splits(data, out: Path) -> dict[str, dict[str, np.ndarray]]:
    splits = dict(data.splits)
    v2 = out / "splits" / "single_layup_splits_v2.json"
    if v2.exists():
        splits.update(load_phase5c_splits(v2))
    if VALIDATION_SPLIT_NAME not in splits:
        splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(data.targets["full_C9"])
    return {name: splits[name] for name in ("random_70_15_15", VALIDATION_SPLIT_NAME, "stiffness_grouped_70_15_15", "stiffness_extreme_ood") if name in splits}


def run_C9_validation(root: str | Path, out_dir: str | Path, models: Sequence[str], inputs: Sequence[str], resume: bool = False) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "C9_validation_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    splits = _validation_splits(data, out)
    y = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    rows: list[dict[str, Any]] = []
    for input_name in inputs:
        x, fourier = phase5d_feature_stack(data.features, data.fourier, input_name)
        for split_name, split in splits.items():
            for model_name in models:
                started = time.time()
                print(f"[phase5d validation] {model_name} | {input_name} | {split_name}", flush=True)
                pred, info = _predict_model(str(model_name), x, fourier, y, split, 20260624)
                row = {
                    "target": "full_C9",
                    "model": model_name,
                    "input_config": input_name,
                    "split": split_name,
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred),
                    **info,
                    **metrics_row(y[split["test"]], pred, order),
                }
                rows.append(row)
                write_csv(result_path, rows)
    summary = summarize_metric_rows(rows, ["target", "model", "input_config", "split"])
    write_csv(out / "C9_validation_summary.csv", summary)
    return {"results": str(result_path), "summary": str(out / "C9_validation_summary.csv"), "rows": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    parser.add_argument("--models", default="ridge,kernel_ridge,pls,extra_trees,A0PolarFourierNet")
    parser.add_argument("--inputs", default="raw_k,raw_fourier_no_D_eff,D_eff_only,k_cp_cg_derivatives,raw_fourier_D_eff_anisotropy,combined_all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_C9_validation(args.root, args.out_dir, _split_csv(args.models), _split_csv(args.inputs), args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
