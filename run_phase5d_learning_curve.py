"""Run phase5d learning curves on the existing phase5c 3000-sample dataset."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5d_single_layup_utils import (
    build_learning_curve_plan,
    load_phase5c_splits,
    make_stiffness_stratified_interpolation_split,
    read_json,
    summarize_metric_rows,
    write_csv,
    write_json,
)
from phase5d_validation_utils import VALIDATION_OUT_DIR, VALIDATION_SPLIT_NAME, phase5d_feature_stack
from run_phase5_A0_only_training import fit_ridge, metrics_row, train_torch_model
from run_phase5c_single_layup_training import load_phase5c_data


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _int_csv(value: str | Sequence[int]) -> list[int]:
    if isinstance(value, str):
        return [int(float(part.strip())) for part in value.split(",") if part.strip()]
    return [int(v) for v in value]


def _ensure_splits(data, phase5d_root: Path) -> dict[str, dict[str, np.ndarray]]:
    splits = dict(data.splits)
    split_path = phase5d_root / "splits" / "single_layup_splits_v2.json"
    if split_path.exists():
        splits.update(load_phase5c_splits(split_path))
    if VALIDATION_SPLIT_NAME not in splits:
        splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(data.targets["full_C9"])
    return splits


def _subset_train(split: dict[str, np.ndarray], train_size: int, seed: int = 20260624) -> dict[str, np.ndarray]:
    train = np.asarray(split["train"], dtype=int)
    rng = np.random.default_rng(int(seed) + int(train_size))
    if int(train_size) < train.size:
        train = rng.choice(train, size=int(train_size), replace=False)
    return {"train": np.asarray(train, dtype=int), "val": np.asarray(split["val"], dtype=int), "test": np.asarray(split["test"], dtype=int)}


def run_learning_curve(
    root: str | Path,
    out_dir: str | Path,
    train_sizes: Sequence[int],
    models: Sequence[str],
    target: str = "full_C9",
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "learning_curve_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    splits = _ensure_splits(data, out)
    selected_splits = {
        name: splits[name]
        for name in ("random_70_15_15", VALIDATION_SPLIT_NAME, "stiffness_grouped_70_15_15")
        if name in splits
    }
    inputs = ("raw_fourier_no_D_eff", "raw_fourier_D_eff_anisotropy", "k_cp_cg_derivatives")
    plan = build_learning_curve_plan(train_sizes, models, inputs, selected_splits.keys())
    y = data.targets[target]
    order = data.target_orders[target]
    rows: list[dict[str, Any]] = []
    for item in plan:
        split = _subset_train(selected_splits[item["split"]], int(item["train_size"]))
        x, fourier = phase5d_feature_stack(data.features, data.fourier, item["input_config"])
        started = time.time()
        print(f"[phase5d LC] {item}", flush=True)
        if item["model"].lower() == "ridge":
            pred = fit_ridge(x, y, split)
            info: dict[str, Any] = {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
        else:
            pred, info = train_torch_model(item["model"], x, fourier, y, split, 20260624, 300, 30, 64)
        row = {
            "target": target,
            **item,
            "actual_train_size": int(len(split["train"])),
            "test_size": int(len(split["test"])),
            "train_time_sec": float(time.time() - started),
            **info,
            **metrics_row(y[split["test"]], pred, order),
        }
        rows.append(row)
        write_csv(result_path, rows)
    summary = summarize_metric_rows(rows, ["target", "model", "input_config", "split", "train_size"])
    write_csv(out / "learning_curve_summary.csv", summary)
    payload = {"rows": len(rows), "train_sizes": [int(v) for v in train_sizes], "models": list(models), "target": target}
    write_json(out / "learning_curve_report.json", payload)
    (out / "learning_curve_report.md").write_text("# Phase5d Learning Curve\n\nRows written to `learning_curve_results.csv`.\n", encoding="utf-8")
    return {"results": str(result_path), "summary": str(out / "learning_curve_summary.csv"), "rows": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    parser.add_argument("--train-sizes", default="500,1000,1500,2100")
    parser.add_argument("--models", default="ridge,A0PolarFourierNet")
    parser.add_argument("--target", default="full_C9")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run_learning_curve(args.root, args.out_dir, _int_csv(args.train_sizes), _split_csv(args.models), args.target, args.resume)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
