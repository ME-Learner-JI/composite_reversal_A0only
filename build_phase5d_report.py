"""Aggregate phase5d single-layup C9 scaling and transfer diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from phase5d_single_layup_utils import (
    best_row,
    multi_layup_smoke_metadata,
    read_csv_rows,
    read_json,
    to_float,
    write_json,
)
from phase5d_validation_utils import VALIDATION_OUT_DIR


def _pick_best(rows: list[dict[str, str]], metric: str) -> dict[str, str] | None:
    return dict(best_row(rows, metric) or {}) or None


def _learning_curve_trend(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {"status": "missing", "recommend_10000": False}
    by_size: dict[int, list[float]] = {}
    for row in rows:
        if row.get("target") != "full_C9":
            continue
        size = to_float(row.get("train_size"))
        weak = to_float(row.get("weak_r2"))
        if size is not None and weak is not None:
            by_size.setdefault(int(size), []).append(float(weak))
    if len(by_size) < 2:
        return {"status": "insufficient_sizes", "recommend_10000": False, "weak_by_size": by_size}
    sizes = sorted(by_size)
    means = {size: float(sum(by_size[size]) / len(by_size[size])) for size in sizes}
    gain = means[sizes[-1]] - means[sizes[0]]
    tail_gain = means[sizes[-1]] - means[sizes[-2]] if len(sizes) >= 2 else 0.0
    return {
        "status": "complete",
        "weak_by_size": means,
        "weak_gain_first_to_last": float(gain),
        "weak_tail_gain": float(tail_gain),
        "recommend_10000": bool(gain >= 0.05 and tail_gain >= 0.02),
    }


def _target_parameterization_verdict(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {"status": "missing"}
    direct = _pick_best([row for row in rows if row.get("parameterization") == "direct_C9"], "weak_r2")
    combo = _pick_best([row for row in rows if row.get("parameterization", "").startswith("C9_plus_combinations")], "weak_r2")
    hybrid = _pick_best([row for row in rows if row.get("parameterization", "").startswith("C9_plus_D6_aux")], "weak_r2")
    direct_weak = to_float((direct or {}).get("weak_r2"), -1e9)
    best = max([row for row in (direct, combo, hybrid) if row], key=lambda row: to_float(row.get("weak_r2"), -1e9), default=None)
    return {
        "direct_C9": direct,
        "C9_plus_combinations": combo,
        "hybrid_physics_C9": hybrid,
        "best": best,
        "combination_helped": bool(combo and to_float(combo.get("weak_r2"), -1e9) > float(direct_weak)),
    }


def _recommendation(payload: Mapping[str, Any]) -> str:
    model_best = payload.get("best_C9_model") or {}
    learning = payload.get("learning_curve", {})
    weak = to_float(model_best.get("weak_r2_mean"))
    strat = str(model_best.get("split", "")) == "stiffness_stratified_interpolation_70_15_15"
    c13 = to_float(model_best.get("C13_r2_mean"), -1e9)
    c23 = to_float(model_best.get("C23_r2_mean"), -1e9)
    c33 = to_float(model_best.get("C33_r2_mean"), -1e9)
    c22 = to_float(model_best.get("C22_r2_mean"), -1e9)
    good_weak_count = sum(1 for v in (c13, c23, c33) if float(v) >= 0.20)
    if weak is not None and weak >= 0.20 and strat and good_weak_count >= 2 and float(c22) >= 0.50:
        return "Continue single-layup A0-only full_C9, and generate 10000 samples if the learning curve still rises."
    if learning.get("recommend_10000"):
        return "Generate a 10000-sample single-layup confirmation set before deciding whether full_C9 is stable."
    return "Keep full_C9 as exploratory, but make bending_D6 plus C9 boundary analysis the safer main line unless stratified weak metrics improve."


def _write_transfer_design(root: Path) -> dict[str, Any]:
    payload = multi_layup_smoke_metadata(sample_count=50, frequency_count=200, direction_count=7)
    (root / "multi_layup_transfer_design.md").write_text(
        "\n".join(
            [
                "# Phase5d Multi-Layup Transfer Design",
                "",
                "## Candidate Layups",
                "",
                "- L1: [0]8",
                "- L2: [0/90]s",
                "- L3: [0/45/-45/90]s",
                "- L4: [45/-45]s",
                "",
                "## Recommended Next Step",
                "",
                "Use multi-view same-material first: generate the four fixed-layup A0 views for identical material C9 rows, concatenate the four view tensors, and predict the same C9. This directly tests whether additional layup views remove the C13/C23/C33 ambiguity. Per-layup experts are useful controls; layup-conditioned models are second-stage once multi-view value is confirmed.",
                "",
                "Random single-layup generalization is not the same problem as same-material multi-layup joint inversion: in the latter, all views share the same C9 and each layup probes a different stiffness projection.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_json(root / "multi_layup_smoke_report.json", payload)
    return payload


def build_report(root: str | Path = VALIDATION_OUT_DIR) -> dict[str, Any]:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    code_audit = read_json(base / "code_output_audit.json")
    d_eff_audit = read_json(base / "D_eff_audit_report.json")
    split_report = read_json(base / "split_audit_report.json")
    if not split_report:
        split_report = read_json(base / "split_audit" / "split_audit_report.json")
    learning_rows = read_csv_rows(base / "learning_curve_results.csv")
    c9_rows = read_csv_rows(base / "C9_validation_summary.csv") or read_csv_rows(base / "C9_model_summary.csv")
    probe_rows = read_csv_rows(base / "single_target_probe_summary.csv")
    param_rows = read_csv_rows(base / "target_parameterization_results.csv")
    best_model = _pick_best(c9_rows, "weak_r2_mean") or _pick_best(c9_rows, "macro_r2_mean")
    learning = _learning_curve_trend(learning_rows)
    param = _target_parameterization_verdict(param_rows)
    transfer = _write_transfer_design(base)
    payload: dict[str, Any] = {
        "root": str(base),
        "code_output_audit": code_audit,
        "D_eff_audit": d_eff_audit,
        "split_audit": split_report,
        "learning_curve": learning,
        "best_C9_model": best_model,
        "single_target_probe_best": _pick_best(probe_rows, "macro_r2_mean"),
        "target_parameterization": param,
        "multi_layup_transfer": transfer,
    }
    payload["recommendation"] = _recommendation(payload)
    lines = [
        "# Phase5d Single-Layup C9 Scaling And Transfer Report",
        "",
        "## Summary",
        "",
        f"- code feasible: {code_audit.get('code_feasible', 'unknown')}",
        f"- D_eff potential leakage: {d_eff_audit.get('potential_leakage', 'unknown')}",
        f"- D_eff full_C9 gain: {d_eff_audit.get('D_eff_full_C9_gain', 'unknown')}",
        f"- stiffness_grouped extreme OOD: {(split_report.get('stiffness_grouped_70_15_15') or split_report).get('stiffness_grouped_is_extreme_ood', 'unknown')}",
        f"- learning curve recommends 10000: {learning.get('recommend_10000')}",
        f"- best C9 model row: `{best_model or 'not available'}`",
        f"- best single-target probe row: `{payload['single_target_probe_best'] or 'not available'}`",
        f"- target parameterization verdict: `{param}`",
        "",
        "## Recommendation",
        "",
        payload["recommendation"],
        "",
        "## Multi-Layup Transfer",
        "",
        "Recommended design: multi-view same-material first, with per-layup expert as control and layup-conditioned model as second-stage.",
    ]
    (base / "phase5d_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(base / "phase5d_report.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=VALIDATION_OUT_DIR)
    args = parser.parse_args()
    payload = build_report(args.root)
    print(f"Phase5d report written to {Path(args.root) / 'phase5d_report.md'}")
    print(payload["recommendation"])


if __name__ == "__main__":
    main()
