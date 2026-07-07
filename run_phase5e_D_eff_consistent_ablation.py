"""Run D_eff ablations under the same evaluation protocol as C9 validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv
from phase5d_validation_utils import VALIDATION_SPLIT_NAME, phase5d_feature_stack
from phase5e_utils import INTERPOLATION_SPLITS, PHASE5C_ROOT, PHASE5E_OUT_DIR, best_by, load_phase5e_splits, summarize_rows, write_report_pair
from run_phase5_A0_only_training import metrics_row
from run_phase5c_single_layup_training import load_phase5c_data
from run_phase5d_C9_models import _predict_model, _spd_valid_rate


DEFAULT_INPUTS = (
    "raw_k",
    "raw_fourier_no_D_eff",
    "D_eff_only",
    "anisotropy_only",
    "raw_fourier_D_eff",
    "raw_fourier_anisotropy",
    "raw_fourier_D_eff_anisotropy",
    "k_cp_cg_derivatives",
    "combined_all",
)


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _model_name(name: str) -> str:
    return "kernel_ridge" if name == "kernel_ridge_rbf" else str(name)


def run_ablation(
    phase5c_root: str | Path = PHASE5C_ROOT,
    out_dir: str | Path = PHASE5E_OUT_DIR,
    models: Sequence[str] = ("ridge", "pls"),
    inputs: Sequence[str] = DEFAULT_INPUTS,
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5c_data(phase5c_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "D_eff_consistent_ablation_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    splits_all = load_phase5e_splits(phase5c_root, out, data.targets["full_C9"])
    splits = {name: splits_all[name] for name in INTERPOLATION_SPLITS if name in splits_all}
    y = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    rows: list[dict[str, Any]] = []
    for input_name in inputs:
        x, fourier = phase5d_feature_stack(data.features, data.fourier, input_name)
        for split_name, split in splits.items():
            for model_name in models:
                started = time.time()
                print(f"[phase5e D_eff] {model_name} | {input_name} | {split_name}", flush=True)
                pred, info = _predict_model(_model_name(model_name), x, fourier, y, split, 20260624)
                row = {
                    "target": "full_C9",
                    "model": model_name,
                    "input_config": input_name,
                    "split": split_name,
                    "split_category": "interpolation_stratified" if split_name == VALIDATION_SPLIT_NAME else "interpolation_random",
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred),
                    **info,
                    **metrics_row(y[split["test"]], pred, order),
                }
                rows.append(row)
                write_csv(result_path, rows)
    summary = summarize_rows(rows, ["target", "model", "input_config", "split", "split_category"])
    write_csv(out / "D_eff_consistent_ablation_summary.csv", summary)
    best_no_d = best_by([row for row in summary if row.get("input_config") == "raw_fourier_no_D_eff"], "macro_r2_mean")
    best_with_d = best_by([row for row in summary if row.get("input_config") == "raw_fourier_D_eff_anisotropy"], "macro_r2_mean")
    best_combined = best_by([row for row in summary if row.get("input_config") == "combined_all"], "macro_r2_mean")
    gain = None
    if best_no_d and best_with_d:
        gain = float(best_with_d.get("macro_r2_mean", 0.0)) - float(best_no_d.get("macro_r2_mean", 0.0))
    payload = {
        "rows": len(rows),
        "summary_rows": len(summary),
        "D_eff_gain_full_C9": gain,
        "best_without_D_eff": best_no_d,
        "best_with_D_eff": best_with_d,
        "best_combined_all": best_combined,
        "potential_leakage": False,
        "protocol": "same split indices, same predict_model path, same metrics_row as C9 validation",
    }
    write_report_pair(
        out,
        "D_eff_consistent_ablation_report",
        payload,
        [
            "# Phase5e D_eff Consistent Ablation",
            "",
            f"- rows: {len(rows)}",
            f"- D_eff full_C9 gain: {gain}",
            f"- best without D_eff: `{best_no_d}`",
            f"- best with D_eff: `{best_with_d}`",
            f"- best combined_all: `{best_combined}`",
        ],
    )
    return {"results": str(result_path), "summary": str(out / "D_eff_consistent_ablation_summary.csv"), **payload}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5c-root", type=Path, default=PHASE5C_ROOT)
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--models", default="ridge,pls")
    parser.add_argument("--inputs", default=",".join(DEFAULT_INPUTS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_ablation(args.phase5c_root, args.out_dir, _split_csv(args.models), _split_csv(args.inputs), args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
