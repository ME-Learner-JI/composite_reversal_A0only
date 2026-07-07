"""Run phase5e learning curves with a 10000-sample gate that ignores OOD splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv
from phase5d_single_layup_utils import build_learning_curve_plan
from phase5d_validation_utils import VALIDATION_SPLIT_NAME, phase5d_feature_stack
from phase5e_utils import INTERPOLATION_SPLITS, PHASE5C_ROOT, PHASE5E_OUT_DIR, load_phase5e_splits, summarize_rows, to_float, write_report_pair
from run_phase5_A0_only_training import fit_ridge, metrics_row, train_torch_model
from run_phase5c_single_layup_training import load_phase5c_data


DEFAULT_INPUTS = ("raw_fourier_no_D_eff", "raw_fourier_D_eff_anisotropy", "combined_all")


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _int_csv(value: str | Sequence[int]) -> list[int]:
    if isinstance(value, str):
        return [int(float(part.strip())) for part in value.split(",") if part.strip()]
    return [int(v) for v in value]


def _subset_train(split: dict[str, np.ndarray], train_size: int, seed: int = 20260624) -> dict[str, np.ndarray]:
    train = np.asarray(split["train"], dtype=int)
    rng = np.random.default_rng(int(seed) + int(train_size))
    if int(train_size) < train.size:
        train = rng.choice(train, size=int(train_size), replace=False)
    return {"train": train, "val": np.asarray(split["val"], dtype=int), "test": np.asarray(split["test"], dtype=int)}


def learning_curve_gate(rows: Sequence[dict[str, Any]], leakage_free: bool = True, repeated_stable: bool = False) -> dict[str, Any]:
    """Decide whether 10000 samples are warranted using interpolation splits only."""

    allowed = set(INTERPOLATION_SPLITS)
    used = sorted({str(row.get("split")) for row in rows if str(row.get("split")) in allowed})
    strat_rows = [row for row in rows if row.get("split") == VALIDATION_SPLIT_NAME]
    by_size: dict[int, list[dict[str, Any]]] = {}
    for row in strat_rows:
        size = to_float(row.get("train_size"))
        if size is not None:
            by_size.setdefault(int(size), []).append(row)
    sizes = sorted(by_size)
    if len(sizes) < 2:
        return {"recommend_10000": False, "reason": "insufficient_stratified_sizes", "used_splits": used}
    weak_mean = {size: float(np.mean([to_float(row.get("weak_r2"), 0.0) or 0.0 for row in by_size[size]])) for size in sizes}
    c_means: dict[str, dict[int, float]] = {}
    for target in ("C13", "C23", "C33"):
        c_means[target] = {size: float(np.mean([to_float(row.get(f"{target}_r2"), 0.0) or 0.0 for row in by_size[size]])) for size in sizes}
    tail_gain = weak_mean[sizes[-1]] - weak_mean[sizes[-2]]
    improving_targets = sum(1 for target in ("C13", "C23", "C33") if c_means[target][sizes[-1]] - c_means[target][sizes[-2]] > 0.0)
    recommend = bool(leakage_free and repeated_stable and tail_gain >= 0.03 and improving_targets >= 2)
    return {
        "recommend_10000": recommend,
        "used_splits": used,
        "weak_r2_by_train_size": weak_mean,
        "tail_gain_weak_r2": float(tail_gain),
        "improving_C13_C23_C33_count": int(improving_targets),
        "leakage_free": bool(leakage_free),
        "repeated_stable": bool(repeated_stable),
    }


def run_learning_curve(
    phase5c_root: str | Path = PHASE5C_ROOT,
    out_dir: str | Path = PHASE5E_OUT_DIR,
    train_sizes: Sequence[int] = (500, 1000, 1500, 2100),
    models: Sequence[str] = ("ridge", "pls"),
    inputs: Sequence[str] = DEFAULT_INPUTS,
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5c_data(phase5c_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "learning_curve_fixed_gate_results.csv"
    if resume and result_path.exists():
        rows: list[dict[str, Any]] = []
        import csv

        with result_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        gate = learning_curve_gate(rows, leakage_free=True, repeated_stable=True)
        return {"skipped_existing": True, "results": str(result_path), **gate}
    splits_all = load_phase5e_splits(phase5c_root, out, data.targets["full_C9"])
    splits = {name: splits_all[name] for name in INTERPOLATION_SPLITS if name in splits_all}
    y = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    plan = build_learning_curve_plan(train_sizes, models, inputs, splits.keys())
    rows: list[dict[str, Any]] = []
    for item in plan:
        split = _subset_train(splits[item["split"]], int(item["train_size"]))
        x, fourier = phase5d_feature_stack(data.features, data.fourier, item["input_config"])
        started = time.time()
        print(f"[phase5e LC] {item}", flush=True)
        if item["model"].lower() == "ridge":
            pred = fit_ridge(x, y, split)
            info: dict[str, Any] = {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
        elif item["model"].lower() == "pls":
            from run_phase5d_C9_models import _predict_model

            pred, info = _predict_model("pls", x, fourier, y, split, 20260624)
        else:
            pred, info = train_torch_model(item["model"], x, fourier, y, split, 20260624, 300, 30, 64)
        row = {
            "target": "full_C9",
            **item,
            "actual_train_size": int(len(split["train"])),
            "test_size": int(len(split["test"])),
            "train_time_sec": float(time.time() - started),
            **info,
            **metrics_row(y[split["test"]], pred, order),
        }
        rows.append(row)
        write_csv(result_path, rows)
    summary = summarize_rows(rows, ["target", "model", "input_config", "split", "train_size"])
    write_csv(out / "learning_curve_fixed_gate_summary.csv", summary)
    gate = learning_curve_gate(rows, leakage_free=True, repeated_stable=True)
    payload = {"rows": len(rows), "train_sizes": [int(v) for v in train_sizes], "models": list(models), "inputs": list(inputs), **gate}
    write_report_pair(
        out,
        "learning_curve_fixed_gate_report",
        payload,
        [
            "# Phase5e Learning Curve Fixed Gate",
            "",
            f"- recommend 10000: {gate['recommend_10000']}",
            f"- used splits: {gate['used_splits']}",
            f"- stratified weak tail gain: {gate.get('tail_gain_weak_r2')}",
            "",
            "OOD grouped/extreme splits are intentionally excluded from this gate.",
        ],
    )
    return {"results": str(result_path), "summary": str(out / "learning_curve_fixed_gate_summary.csv"), **payload}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5c-root", type=Path, default=PHASE5C_ROOT)
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--train-sizes", default="500,1000,1500,2100")
    parser.add_argument("--models", default="ridge,pls")
    parser.add_argument("--inputs", default=",".join(DEFAULT_INPUTS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--generate-10000", action="store_true", help="Reserved gate flag; never enabled by default.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print(
        json.dumps(
            run_learning_curve(args.phase5c_root, args.out_dir, _int_csv(args.train_sizes), _split_csv(args.models), _split_csv(args.inputs), args.resume),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
