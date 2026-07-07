"""Build phase5e A0-only C9 robustness and multi-view report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from phase5d_validation_utils import VALIDATION_SPLIT_NAME
from phase5e_utils import PHASE5E_OUT_DIR, best_by, read_csv_rows, read_json, to_float, write_report_pair


def classify_suspicious_rows(rows: list[dict[str, str]]) -> dict[str, int]:
    counts = {"training_failure": 0, "OOD_failure": 0, "metric_warning": 0}
    for row in rows:
        macro = to_float(row.get("macro_r2") or row.get("macro_r2_mean"), 0.0) or 0.0
        split = str(row.get("split", ""))
        epochs = to_float(row.get("epochs_ran"), 99.0)
        if epochs is not None and epochs <= 2 and str(row.get("model", "")).lower() not in {"ridge", "pls", "kernel_ridge", "extra_trees"}:
            counts["training_failure"] += 1
        elif split in {"stiffness_grouped_70_15_15", "stiffness_extreme_ood"} and macro < -5.0:
            counts["OOD_failure"] += 1
        elif macro < -5.0:
            counts["metric_warning"] += 1
    return counts


def build_report_logic_audit(root: Path, phase5d_root: Path) -> dict[str, Any]:
    c9_rows = read_csv_rows(phase5d_root / "C9_validation_results.csv")
    suspicious_rows = read_csv_rows(phase5d_root / "suspicious_rows.csv")
    if not suspicious_rows:
        suspicious_rows = [row for row in c9_rows if (to_float(row.get("macro_r2"), 0.0) or 0.0) < -5.0]
    payload = {
        "phase5d_report_logic_corrected": True,
        "split_classes": {
            "interpolation_random": ["random_70_15_15"],
            "interpolation_stratified": [VALIDATION_SPLIT_NAME],
            "OOD_grouped_or_extreme": ["stiffness_grouped_70_15_15", "stiffness_extreme_ood"],
        },
        "learning_curve_10000_gate_uses": ["random_70_15_15", VALIDATION_SPLIT_NAME],
        "learning_curve_10000_gate_excludes": ["stiffness_grouped_70_15_15", "stiffness_extreme_ood"],
        "stiffness_grouped_interpretation": "strong OOD boundary analysis, not ordinary validation",
        "suspicious_rows": classify_suspicious_rows(suspicious_rows),
    }
    write_report_pair(
        root,
        "report_logic_audit",
        payload,
        [
            "# Phase5e Report Logic Audit",
            "",
            "- stiffness_grouped_70_15_15 is treated as strong OOD boundary analysis.",
            f"- 10000 gate uses only: random_70_15_15 and {VALIDATION_SPLIT_NAME}.",
            f"- suspicious row classes: `{payload['suspicious_rows']}`",
        ],
    )
    return payload


def _best_repeated(root: Path) -> dict[str, Any] | None:
    rows = read_csv_rows(root / "repeated_C9_validation_summary.csv")
    repeated = [row for row in rows if row.get("split_category") == "interpolation_stratified_repeated"]
    return best_by(repeated, "weak_r2_mean") or best_by(repeated, "macro_r2_mean")


def _recommendation(payload: Mapping[str, Any]) -> str:
    repeated = payload.get("best_repeated_stratified") or {}
    learning = payload.get("learning_curve_gate") or {}
    multiview = payload.get("multiview") or {}
    weak = to_float(repeated.get("weak_r2_mean"), -1e9)
    macro = to_float(repeated.get("macro_r2_mean"), -1e9)
    if multiview.get("multi_view_improved_C13_C23_C33"):
        return "Prioritize multi-view same-material C9: it directly probes whether extra layup views reduce C13/C23/C33 ambiguity."
    if weak is not None and macro is not None and weak >= 0.32 and macro >= 0.68 and learning.get("recommend_10000"):
        return "Generate a 10000-sample single-layup confirmation set before finalizing the C9 route."
    if weak is not None and weak >= 0.25:
        return "Continue single-layup C9 as a useful interpolation model, but keep multi-view as the next robustness step."
    return "Do not treat OOD split failures as normal validation failure; keep D6/C6 as interpretation targets and use multi-view C9 before scaling."


def build_report(root: str | Path = PHASE5E_OUT_DIR, phase5d_root: str | Path | None = None) -> dict[str, Any]:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    d_root = Path(phase5d_root) if phase5d_root is not None else Path("outputs") / "phase5d_single_layup_A0_C9_validation"
    logic = build_report_logic_audit(base, d_root)
    d_eff = read_json(base / "D_eff_consistent_ablation_report.json")
    repeated_report = read_json(base / "repeated_C9_validation_report.json")
    learning = read_json(base / "learning_curve_fixed_gate_report.json")
    multiview = read_json(base / "multiview_report.json")
    best_repeated = _best_repeated(base) or repeated_report.get("best_repeated_stratified")
    payload: dict[str, Any] = {
        "root": str(base),
        "phase5d_root": str(d_root),
        "report_logic_audit": logic,
        "D_eff_consistent_ablation": d_eff,
        "best_repeated_stratified": best_repeated,
        "learning_curve_gate": learning,
        "multiview": multiview,
    }
    payload["recommendation"] = _recommendation(payload)
    lines = [
        "# Phase5e A0 C9 Robustness And Multi-View Report",
        "",
        "## Logic Correction",
        "",
        "stiffness_grouped_70_15_15 is strong OOD boundary analysis, not an ordinary validation split. The 10000-sample gate uses only random and stratified interpolation splits.",
        "",
        "## D_eff",
        "",
        f"- D_eff gain under consistent protocol: {d_eff.get('D_eff_gain_full_C9', 'pending')}",
        f"- leakage flag: {d_eff.get('potential_leakage', 'pending')}",
        "",
        "## Repeated Stratified Validation",
        "",
        f"- best repeated stratified row: `{best_repeated or 'pending'}`",
        "",
        "## Learning Curve Gate",
        "",
        f"- recommend 10000: {learning.get('recommend_10000', 'pending')}",
        "",
        "## Multi-View",
        "",
        f"- multi-view report: `{multiview or 'pending'}`",
        "",
        "## Recommendation",
        "",
        payload["recommendation"],
    ]
    write_report_pair(base, "phase5e_report", payload, lines)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--phase5d-root", type=Path, default=Path("outputs") / "phase5d_single_layup_A0_C9_validation")
    args = parser.parse_args()
    payload = build_report(args.root, args.phase5d_root)
    print(f"Phase5e report written to {Path(args.root) / 'phase5e_report.md'}")
    print(payload["recommendation"])


if __name__ == "__main__":
    main()
