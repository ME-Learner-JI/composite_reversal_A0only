"""Shared utilities for phase5d single-layup A0-only C9 experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from phase5_a0_utils import STIFFNESS_ORDER, json_ready, write_csv, write_json


WEAK_TARGETS = ("C12", "C13", "C23", "C33")
RISK_TARGETS = ("C12", "C13", "C22", "C23", "C33")
STRONG_TARGETS = ("C11", "C44", "C55", "C66")
PHASE5D_OUT_DIR = Path("outputs") / "phase5d_single_layup_C9_scaling_and_transfer"
PHASE5D_SPLIT_NAME = "stiffness_stratified_interpolation_70_15_15"


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def to_float(value: Any, default: float | None = None) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def _quantiles(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"min": np.nan, "q05": np.nan, "q25": np.nan, "median": np.nan, "q75": np.nan, "q95": np.nan, "max": np.nan, "mean": np.nan, "std": np.nan}
    return {
        "min": float(np.min(arr)),
        "q05": float(np.quantile(arr, 0.05)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.50)),
        "q75": float(np.quantile(arr, 0.75)),
        "q95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def audit_split_distribution(c9: np.ndarray, split: Mapping[str, Sequence[int]], order: Sequence[str] = STIFFNESS_ORDER) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Summarize Cij distributions and flag test ranges outside train ranges."""

    y = np.asarray(c9, dtype=float)
    train_idx = np.asarray(split["train"], dtype=int)
    test_idx = np.asarray(split["test"], dtype=int)
    rows: list[dict[str, Any]] = []
    outside_count = 0
    weak_outside = 0
    for j, name in enumerate(order):
        train = y[train_idx, j]
        test = y[test_idx, j]
        tq = _quantiles(train)
        vq = _quantiles(y[np.asarray(split.get("val", []), dtype=int), j])
        sq = _quantiles(test)
        outside = bool(sq["min"] < tq["min"] or sq["max"] > tq["max"])
        no_overlap = bool(sq["max"] < tq["min"] or sq["min"] > tq["max"])
        if outside:
            outside_count += 1
            if name in RISK_TARGETS:
                weak_outside += 1
        overlap_width = max(0.0, min(tq["max"], sq["max"]) - max(tq["min"], sq["min"]))
        test_width = max(sq["max"] - sq["min"], 1e-12)
        row = {
            "parameter": name,
            "is_weak": bool(name in WEAK_TARGETS),
            "is_risk": bool(name in RISK_TARGETS),
            "train_min": tq["min"],
            "train_q05": tq["q05"],
            "train_median": tq["median"],
            "train_q95": tq["q95"],
            "train_max": tq["max"],
            "val_min": vq["min"],
            "val_max": vq["max"],
            "test_min": sq["min"],
            "test_q05": sq["q05"],
            "test_median": sq["median"],
            "test_q95": sq["q95"],
            "test_max": sq["max"],
            "test_outside_train_range": outside,
            "test_no_train_overlap": no_overlap,
            "test_range_overlap_fraction": float(overlap_width / test_width),
        }
        rows.append(row)
    report = {
        "outside_train_range_parameter_count": int(outside_count),
        "risk_outside_train_range_parameter_count": int(weak_outside),
        "stiffness_grouped_is_extreme_ood": bool(outside_count >= 2 or weak_outside >= 1),
        "train_size": int(len(train_idx)),
        "val_size": int(len(split.get("val", []))),
        "test_size": int(len(test_idx)),
    }
    return rows, report


def make_stiffness_stratified_interpolation_split(c9: np.ndarray, seed: int = 20260624, bins: int = 10) -> dict[str, np.ndarray]:
    """Create a split stratified by stiffness quantiles while keeping extremes in train."""

    y = np.asarray(c9, dtype=float)
    n = y.shape[0]
    rng = np.random.default_rng(int(seed))
    score = np.mean((y[:, :6] - np.mean(y[:, :6], axis=0)) / np.maximum(np.std(y[:, :6], axis=0), 1e-9), axis=1)
    order = np.argsort(score)
    bucket_ids = np.array_split(order, max(1, int(bins)))
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for bucket in bucket_ids:
        bucket = np.asarray(bucket, dtype=int).copy()
        rng.shuffle(bucket)
        if bucket.size <= 2:
            train.extend(bucket.tolist())
            continue
        # Keep the score extremes of each bucket in train to avoid pure extrapolation.
        sorted_bucket = bucket[np.argsort(score[bucket])]
        train.extend([int(sorted_bucket[0]), int(sorted_bucket[-1])])
        middle = sorted_bucket[1:-1]
        rng.shuffle(middle)
        n_val = max(1, int(round(0.15 * bucket.size))) if bucket.size >= 7 else 0
        n_test = max(1, int(round(0.15 * bucket.size))) if bucket.size >= 7 else 0
        val.extend(middle[:n_val].tolist())
        test.extend(middle[n_val : n_val + n_test].tolist())
        train.extend(middle[n_val + n_test :].tolist())
    return {
        "train": np.asarray(sorted(set(train)), dtype=int),
        "val": np.asarray(sorted(set(val)), dtype=int),
        "test": np.asarray(sorted(set(test)), dtype=int),
    }


def c9_combination_targets(c9: np.ndarray) -> tuple[np.ndarray, list[str]]:
    y = np.asarray(c9, dtype=float)
    combo = np.column_stack([y[:, 1] + y[:, 2], y[:, 1] - y[:, 2], y[:, 4] + y[:, 5], y[:, 4] - y[:, 5]])
    return combo.astype(np.float32), ["C12_plus_C13", "C12_minus_C13", "C23_plus_C33", "C23_minus_C33"]


def standardized_auxiliary_residual(pred: np.ndarray, true: np.ndarray, train_true: np.ndarray) -> np.ndarray:
    std = np.maximum(np.std(np.asarray(train_true, dtype=float), axis=0, keepdims=True), 1e-9)
    return (np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)) / std


def build_learning_curve_plan(train_sizes: Sequence[int], models: Sequence[str], inputs: Sequence[str], splits: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {"train_size": int(size), "model": str(model), "input_config": str(input_name), "split": str(split)}
        for size in train_sizes
        for model in models
        for input_name in inputs
        for split in splits
    ]


def multi_layup_smoke_metadata(sample_count: int = 50, frequency_count: int = 200, direction_count: int = 7) -> dict[str, Any]:
    layups = {
        "L1_all0": [0, 0, 0, 0, 0, 0, 0, 0],
        "L2_0_90_s": [0, 90, 90, 0],
        "L3_0_45_m45_90_s": [0, 45, -45, 90, 90, -45, 45, 0],
        "L4_45_m45_s": [45, -45, -45, 45],
    }
    return {
        "sample_count": int(sample_count),
        "layups": layups,
        "expected_wave_shape_per_layup": [int(sample_count), int(direction_count), int(frequency_count), 1],
        "expected_multi_view_shape": [int(sample_count), len(layups), int(direction_count), int(frequency_count), 1],
        "source_consistency": "All views must share identical C9, density, and material source index.",
    }


def save_split_json(path: str | Path, splits: Mapping[str, Mapping[str, Sequence[int]]]) -> None:
    payload = {name: {part: [int(i) for i in np.asarray(indices, dtype=int)] for part, indices in split.items()} for name, split in splits.items()}
    write_json(path, payload)


def load_phase5c_splits(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    payload = read_json(path)
    return {name: {part: np.asarray(indices, dtype=int) for part, indices in split.items()} for name, split in payload.items()}


def write_markdown_table(path: str | Path, title: str, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(columns or (list(rows[0].keys()) if rows else []))
    lines = [f"# {title}", ""]
    if rows and cols:
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(col, "")) for col in cols) + " |")
    else:
        lines.append("No rows available.")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_metric_rows(rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k, "") for k in group_keys), []).append(row)
    metric_keys = sorted({key for row in rows for key in row if str(key).endswith("_r2") or str(key).endswith("_mae") or key in {"macro_r2", "weak_r2", "risk_r2", "strong_r2", "macro_relative_mae"}})
    summary: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        out = {key: value for key, value in zip(group_keys, group)}
        out["runs"] = len(group_rows)
        for metric in metric_keys:
            vals = [to_float(row.get(metric)) for row in group_rows]
            vals = [float(v) for v in vals if v is not None]
            if vals:
                out[f"{metric}_mean"] = float(np.mean(vals))
                out[f"{metric}_std"] = float(np.std(vals))
        summary.append(out)
    return summary


def best_row(rows: Sequence[Mapping[str, Any]], metric: str = "macro_r2_mean") -> Mapping[str, Any] | None:
    scored = [(row, to_float(row.get(metric))) for row in rows]
    scored = [(row, score) for row, score in scored if score is not None]
    if not scored:
        return None
    return max(scored, key=lambda item: item[1])[0]


def write_report_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
