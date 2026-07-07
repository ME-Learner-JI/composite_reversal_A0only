"""Run full_C9 validation over repeated stratified interpolation splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from phase5_a0_utils import write_csv
from phase5d_validation_utils import VALIDATION_SPLIT_NAME, phase5d_feature_stack
from phase5e_utils import (
    OOD_SPLITS,
    PHASE5C_ROOT,
    PHASE5E_OUT_DIR,
    REPEATED_STRATIFIED_NAMES,
    best_by,
    load_phase5e_splits,
    split_category,
    summarize_rows,
    write_report_pair,
)
from run_phase5_A0_only_training import metrics_row
from run_phase5c_single_layup_training import load_phase5c_data
from run_phase5d_C9_models import _predict_model, _spd_valid_rate


DEFAULT_INPUTS = ("raw_fourier_no_D_eff", "k_cp_cg_derivatives", "raw_fourier_D_eff_anisotropy", "combined_all")
DEFAULT_MODELS = ("ridge", "pls", "kernel_ridge", "extra_trees")


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _model_name(name: str) -> str:
    return "kernel_ridge" if str(name) == "kernel_ridge_rbf" else str(name)


def run_repeated_validation(
    phase5c_root: str | Path = PHASE5C_ROOT,
    out_dir: str | Path = PHASE5E_OUT_DIR,
    models: Sequence[str] = DEFAULT_MODELS,
    inputs: Sequence[str] = DEFAULT_INPUTS,
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5c_data(phase5c_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "repeated_C9_validation_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    splits_all = load_phase5e_splits(phase5c_root, out, data.targets["full_C9"])
    wanted = ("random_70_15_15", VALIDATION_SPLIT_NAME, *REPEATED_STRATIFIED_NAMES, *OOD_SPLITS)
    splits = {name: splits_all[name] for name in wanted if name in splits_all}
    y = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    rows: list[dict[str, Any]] = []
    for input_name in inputs:
        x, fourier = phase5d_feature_stack(data.features, data.fourier, input_name)
        for split_name, split in splits.items():
            for model_name in models:
                started = time.time()
                print(f"[phase5e repeated C9] {model_name} | {input_name} | {split_name}", flush=True)
                pred, info = _predict_model(_model_name(model_name), x, fourier, y, split, 20260624)
                row = {
                    "target": "full_C9",
                    "model": model_name,
                    "input_config": input_name,
                    "split": split_name,
                    "split_category": split_category(split_name),
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred),
                    **info,
                    **metrics_row(y[split["test"]], pred, order),
                }
                rows.append(row)
                write_csv(result_path, rows)
    summary = summarize_rows(rows, ["target", "model", "input_config", "split_category"])
    write_csv(out / "repeated_C9_validation_summary.csv", summary)
    repeated = [row for row in summary if row.get("split_category") == "interpolation_stratified_repeated"]
    best_repeated = best_by(repeated, "weak_r2_mean") or best_by(repeated, "macro_r2_mean")
    stable = bool(
        best_repeated
        and float(best_repeated.get("macro_r2_mean", 0.0)) >= 0.68
        and float(best_repeated.get("weak_r2_mean", 0.0)) >= 0.32
        and float(best_repeated.get("risk_r2_mean", 0.0)) >= 0.42
    )
    payload = {
        "rows": len(rows),
        "summary_rows": len(summary),
        "best_repeated_stratified": best_repeated,
        "repeated_stratified_meets_threshold": stable,
        "thresholds": {"macro_r2_mean": 0.68, "weak_r2_mean": 0.32, "risk_r2_mean": 0.42},
    }
    write_report_pair(
        out,
        "repeated_C9_validation_report",
        payload,
        [
            "# Phase5e Repeated C9 Validation",
            "",
            f"- rows: {len(rows)}",
            f"- best repeated stratified: `{best_repeated}`",
            f"- repeated stratified meets threshold: `{stable}`",
            "",
            "OOD grouped/extreme splits are retained as boundary analysis and are not mixed into interpolation metrics.",
        ],
    )
    return {"results": str(result_path), "summary": str(out / "repeated_C9_validation_summary.csv"), **payload}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5c-root", type=Path, default=PHASE5C_ROOT)
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--inputs", default=",".join(DEFAULT_INPUTS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_repeated_validation(args.phase5c_root, args.out_dir, _split_csv(args.models), _split_csv(args.inputs), args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
