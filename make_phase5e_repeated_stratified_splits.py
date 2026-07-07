"""Create repeated stiffness-stratified interpolation splits for phase5e."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase5_a0_utils import write_csv, write_json
from phase5d_single_layup_utils import make_stiffness_stratified_interpolation_split
from phase5e_utils import PHASE5C_ROOT, PHASE5E_OUT_DIR, REPEATED_STRATIFIED_NAMES, split_distribution_rows, split_hull_fraction, write_split_bundle
from run_phase5c_single_layup_training import load_phase5c_data


def make_repeated_stratified_splits(c9: np.ndarray, repeat_count: int = 5, seed: int = 20260624) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Return repeated interpolation splits and a compact quality report."""

    y = np.asarray(c9, dtype=float)
    splits: dict[str, dict[str, np.ndarray]] = {}
    report: dict[str, Any] = {}
    for offset, name in enumerate(REPEATED_STRATIFIED_NAMES[: int(repeat_count)], start=1):
        split = make_stiffness_stratified_interpolation_split(y, seed=int(seed) + offset * 101)
        splits[name] = split
        all_ids = np.concatenate([np.asarray(split[key], dtype=int) for key in ("train", "val", "test")])
        report[name] = {
            "train_size": int(len(split["train"])),
            "val_size": int(len(split["val"])),
            "test_size": int(len(split["test"])),
            "disjoint": bool(len(set(map(int, all_ids))) == int(all_ids.size)),
            "test_outside_axis_aligned_hull_fraction": split_hull_fraction(y, split),
        }
    return splits, report


def run(phase5c_root: str | Path = PHASE5C_ROOT, out_dir: str | Path = PHASE5E_OUT_DIR, repeat_count: int = 5, seed: int = 20260624) -> dict[str, Any]:
    data = load_phase5c_data(phase5c_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits, report = make_repeated_stratified_splits(data.targets["full_C9"], repeat_count=repeat_count, seed=seed)
    path = write_split_bundle(out, splits)
    write_csv(out / "splits" / "repeated_stratified_split_distribution.csv", split_distribution_rows(data.targets["full_C9"], splits, data.target_orders["full_C9"]))
    payload = {"split_file": str(path), "repeat_count": int(repeat_count), "report": report}
    write_json(out / "splits" / "repeated_stratified_split_report.json", payload)
    lines = ["# Phase5e Repeated Stratified Split Report", ""]
    for name, item in report.items():
        lines.append(f"- {name}: train={item['train_size']}, val={item['val_size']}, test={item['test_size']}, hull_outside={item['test_outside_axis_aligned_hull_fraction']:.6g}")
    (out / "splits" / "repeated_stratified_split_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5c-root", type=Path, default=PHASE5C_ROOT)
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--repeat-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()
    print(json.dumps(run(args.phase5c_root, args.out_dir, args.repeat_count, args.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
