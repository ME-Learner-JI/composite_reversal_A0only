"""Audit phase5c stiffness_grouped split and create an interpolation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phase5d_single_layup_utils import (
    PHASE5D_OUT_DIR,
    PHASE5D_SPLIT_NAME,
    audit_split_distribution,
    make_stiffness_stratified_interpolation_split,
    save_split_json,
    write_csv,
    write_json,
)
from run_phase5c_single_layup_training import load_phase5c_data


def _write_distribution_plots(out: Path, c9: np.ndarray, split: dict[str, np.ndarray], order: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    plot_dir = out / "split_distribution_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for j, name in enumerate(order):
        plt.figure(figsize=(6, 4))
        for part, color in (("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:green")):
            values = c9[np.asarray(split[part], dtype=int), j]
            plt.hist(values, bins=24, alpha=0.45, label=part, color=color)
        plt.title(f"{name} distribution")
        plt.xlabel(f"{name} (GPa)")
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / f"{name}_distribution.png", dpi=160)
        plt.close()


def audit_phase5c_split(root: str | Path, out_dir: str | Path) -> dict:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c9 = data.targets["full_C9"]
    grouped = data.splits.get("stiffness_grouped_70_15_15")
    if grouped is None:
        raise KeyError("phase5c split file does not contain stiffness_grouped_70_15_15.")
    rows, report = audit_split_distribution(c9, grouped, data.target_orders["full_C9"])
    new_split = make_stiffness_stratified_interpolation_split(c9)
    new_rows, new_report = audit_split_distribution(c9, new_split, data.target_orders["full_C9"])
    _write_distribution_plots(out, c9, grouped, data.target_orders["full_C9"])
    all_splits = dict(data.splits)
    all_splits[PHASE5D_SPLIT_NAME] = new_split
    write_csv(out / "split_distribution.csv", rows + [{**row, "split_name": PHASE5D_SPLIT_NAME} for row in new_rows])
    report_payload = {
        "source_root": str(root),
        "audited_split": "stiffness_grouped_70_15_15",
        **report,
        "interpolation_split": new_report,
        "new_split_name": PHASE5D_SPLIT_NAME,
    }
    write_json(out / "split_audit_report.json", report_payload)
    save_split_json(out / "phase5d_splits.json", all_splits)
    lines = [
        "# Phase5d Stiffness Grouped Split Audit",
        "",
        f"- source: `{root}`",
        f"- stiffness_grouped extreme OOD: `{report_payload['stiffness_grouped_is_extreme_ood']}`",
        f"- parameters outside train range: `{report_payload['outside_train_range_parameter_count']}`",
        f"- risk parameters outside train range: `{report_payload['risk_outside_train_range_parameter_count']}`",
        f"- new split: `{PHASE5D_SPLIT_NAME}`",
        f"- new split outside count: `{new_report['outside_train_range_parameter_count']}`",
        "",
        "The original stiffness_grouped split should be treated as OOD if test ranges fall outside train ranges. The new interpolation split is stratified by stiffness while retaining bin extremes in train.",
    ]
    (out / "split_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=PHASE5D_OUT_DIR / "split_audit")
    args = parser.parse_args()
    payload = audit_phase5c_split(args.root, args.out_dir)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
