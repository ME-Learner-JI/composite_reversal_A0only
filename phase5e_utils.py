"""Shared helpers for phase5e A0-only C9 robustness and multi-view studies."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from phase5_a0_utils import STIFFNESS_ORDER, json_ready, write_csv, write_json
from phase5d_single_layup_utils import load_phase5c_splits, make_stiffness_stratified_interpolation_split, save_split_json
from phase5d_validation_utils import VALIDATION_SPLIT_NAME


PHASE5E_OUT_DIR = Path("outputs") / "phase5e_A0_C9_robustness_and_multiview"
PHASE5C_ROOT = Path("outputs") / "phase5c_single_layup_A0_C9"
REPEATED_STRATIFIED_NAMES = tuple(f"stiffness_stratified_seed_{i}" for i in range(1, 6))
INTERPOLATION_SPLITS = ("random_70_15_15", VALIDATION_SPLIT_NAME)
OOD_SPLITS = ("stiffness_grouped_70_15_15", "stiffness_extreme_ood")
RISK_TARGETS = ("C12", "C13", "C22", "C23", "C33")
WEAK_TARGETS = ("C12", "C13", "C23", "C33")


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
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def split_category(name: str) -> str:
    if name == "random_70_15_15":
        return "interpolation_random"
    if name == VALIDATION_SPLIT_NAME:
        return "interpolation_stratified"
    if name in REPEATED_STRATIFIED_NAMES:
        return "interpolation_stratified_repeated"
    if name in OOD_SPLITS:
        return "OOD_grouped_or_extreme"
    return "other"


def split_hull_fraction(c9: np.ndarray, split: Mapping[str, Sequence[int]]) -> float:
    y = np.asarray(c9, dtype=float)
    train = y[np.asarray(split["train"], dtype=int)]
    test = y[np.asarray(split["test"], dtype=int)]
    lower = np.min(train, axis=0)
    upper = np.max(train, axis=0)
    return float(np.mean(np.any((test < lower) | (test > upper), axis=1)))


def split_distribution_rows(c9: np.ndarray, splits: Mapping[str, Mapping[str, Sequence[int]]], order: Sequence[str] = STIFFNESS_ORDER) -> list[dict[str, Any]]:
    y = np.asarray(c9, dtype=float)
    rows: list[dict[str, Any]] = []
    for split_name, split in splits.items():
        for part in ("train", "val", "test"):
            idx = np.asarray(split[part], dtype=int)
            for j, target in enumerate(order):
                vals = y[idx, j]
                rows.append(
                    {
                        "split": split_name,
                        "split_category": split_category(split_name),
                        "part": part,
                        "target": str(target),
                        "count": int(idx.size),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                        "min": float(np.min(vals)),
                        "q05": float(np.quantile(vals, 0.05)),
                        "median": float(np.median(vals)),
                        "q95": float(np.quantile(vals, 0.95)),
                        "max": float(np.max(vals)),
                    }
                )
    return rows


def load_phase5e_splits(phase5c_root: str | Path, out_dir: str | Path, c9: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    from run_phase5c_single_layup_training import load_phase5c_data

    splits = dict(load_phase5c_data(phase5c_root).splits)
    phase5d_v2 = Path("outputs") / "phase5d_single_layup_A0_C9_validation" / "splits" / "single_layup_splits_v2.json"
    phase5e_repeated = Path(out_dir) / "splits" / "phase5e_repeated_stratified_splits.json"
    for path in (phase5d_v2, phase5e_repeated):
        if path.exists():
            splits.update(load_phase5c_splits(path))
    if VALIDATION_SPLIT_NAME not in splits:
        splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(c9)
    return splits


def write_split_bundle(out_dir: str | Path, splits: Mapping[str, Mapping[str, Sequence[int]]]) -> Path:
    path = Path(out_dir) / "splits" / "phase5e_repeated_stratified_splits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_split_json(path, splits)
    return path


def summarize_rows(rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key, "") for key in group_keys), []).append(row)
    metrics = sorted({key for row in rows for key in row if key.endswith("_r2") or key.endswith("_mae") or key in {"macro_r2", "weak_r2", "risk_r2", "macro_relative_mae", "SPD_valid_rate"}})
    out: list[dict[str, Any]] = []
    for group, items in groups.items():
        summary = {key: value for key, value in zip(group_keys, group)}
        summary["runs"] = len(items)
        for metric in metrics:
            vals = [to_float(item.get(metric)) for item in items]
            vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
            if vals:
                summary[f"{metric}_mean"] = float(np.mean(vals))
                summary[f"{metric}_std"] = float(np.std(vals))
        out.append(summary)
    return out


def best_by(rows: Sequence[Mapping[str, Any]], metric: str) -> dict[str, Any] | None:
    scored = [(row, to_float(row.get(metric))) for row in rows]
    scored = [(row, score) for row, score in scored if score is not None and np.isfinite(score)]
    if not scored:
        return None
    return dict(max(scored, key=lambda item: item[1])[0])


def write_report_pair(root: str | Path, stem: str, payload: Mapping[str, Any], markdown_lines: Sequence[str]) -> None:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    write_json(base / f"{stem}.json", payload)
    (base / f"{stem}.md").write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

