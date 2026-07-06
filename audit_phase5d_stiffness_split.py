"""Audit phase5c stiffness splits and write phase5d split v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phase5_a0_utils import write_csv, write_json
from phase5d_single_layup_utils import audit_split_distribution, make_stiffness_stratified_interpolation_split, save_split_json
from phase5d_validation_utils import VALIDATION_OUT_DIR, VALIDATION_SPLIT_NAME
from run_phase5c_single_layup_training import load_phase5c_data


def _convex_hull_proxy(c9: np.ndarray, split: dict[str, np.ndarray]) -> dict[str, float | bool]:
    train = c9[np.asarray(split["train"], dtype=int)]
    test = c9[np.asarray(split["test"], dtype=int)]
    train_min = np.min(train, axis=0)
    train_max = np.max(train, axis=0)
    outside = np.any((test < train_min) | (test > train_max), axis=1)
    return {"test_outside_axis_aligned_hull_fraction": float(np.mean(outside)), "any_test_outside_axis_aligned_hull": bool(np.any(outside))}


def audit_stiffness_splits(root: str | Path, out_dir: str | Path) -> dict:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    c9 = data.targets["full_C9"]
    splits = dict(data.splits)
    splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(c9)
    rows = []
    reports = {}
    for name in ("random_70_15_15", "stiffness_grouped_70_15_15", "stiffness_extreme_ood", VALIDATION_SPLIT_NAME):
        if name not in splits:
            continue
        split_rows, report = audit_split_distribution(c9, splits[name], data.target_orders["full_C9"])
        hull = _convex_hull_proxy(c9, splits[name])
        report.update(hull)
        reports[name] = report
        rows.extend([{**row, "split": name} for row in split_rows])
    write_csv(out / "split_distribution.csv", rows)
    write_json(out / "split_audit_report.json", reports)
    save_split_json(out / "splits" / "single_layup_splits_v2.json", splits)
    lines = ["# Phase5d Stiffness Split Audit", ""]
    for name, report in reports.items():
        lines.append(f"- {name}: outside parameters={report.get('outside_train_range_parameter_count')}, hull outside fraction={report.get('test_outside_axis_aligned_hull_fraction')}")
    (out / "split_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    args = parser.parse_args()
    print(json.dumps(audit_stiffness_splits(args.root, args.out_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
