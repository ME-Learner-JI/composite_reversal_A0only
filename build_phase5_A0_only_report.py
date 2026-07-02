"""Build the phase5 A0-only summary report.

The report builder is intentionally tolerant of partial outputs: the SAFE
generation, finite-difference, and training runs are expensive, so the server
should still be able to return a useful report if only part of the pipeline
completed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from phase5_a0_utils import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: Any, default: float | None = None) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def _best_row(rows: list[dict[str, str]], metric: str) -> dict[str, str] | None:
    scored = [(row, _to_float(row.get(metric))) for row in rows]
    scored = [(row, score) for row, score in scored if score is not None]
    if not scored:
        return None
    return max(scored, key=lambda item: item[1])[0]


def _metric(row: dict[str, str] | None, key: str) -> float | None:
    return _to_float(row.get(key) if row else None)


def _answer_questions(payload: dict[str, Any]) -> list[str]:
    best_full = payload.get("best_full_C9") or {}
    best_c6 = payload.get("best_lamina_constrained_C6") or {}
    best_d6 = payload.get("best_bending_D6") or {}
    ident = {row.get("target"): row for row in payload.get("identifiability_rows", [])}

    full_r2 = _metric(best_full, "macro_r2_mean")
    c6_r2 = _metric(best_c6, "macro_r2_mean") or _metric(best_c6, "C6_mean_r2")
    d6_r2 = _metric(best_d6, "macro_r2_mean") or _metric(best_d6, "D6_mean_r2")
    full_rank = _to_float((ident.get("full_C9") or {}).get("rank_1e-3"))
    c6_rank = _to_float((ident.get("lamina_constrained_C6") or {}).get("rank_1e-3"))
    d6_rank = _to_float((ident.get("bending_D6") or {}).get("rank_1e-3"))

    def verdict(value: float | None, threshold: float) -> str:
        if value is None:
            return "not yet evaluated"
        return "promising" if value >= threshold else "weak"

    return [
        f"full_C9: {verdict(full_r2, 0.10)}; best macro R2 = {full_r2 if full_r2 is not None else 'NA'}, proxy/FD rank@1e-3 = {full_rank if full_rank is not None else 'NA'}.",
        f"lamina_constrained_C6: {verdict(c6_r2, 0.20)}; best mean R2 = {c6_r2 if c6_r2 is not None else 'NA'}, rank@1e-3 = {c6_rank if c6_rank is not None else 'NA'}.",
        f"bending_D6: {verdict(d6_r2, 0.30)}; best mean R2 = {d6_r2 if d6_r2 is not None else 'NA'}, rank@1e-3 = {d6_rank if d6_rank is not None else 'NA'}.",
        "cp/cg, derivatives, Fourier coefficients, D_eff, and physics losses should be judged by their rows in A0_model_summary.csv and A0_physics_constraint_results.csv.",
        "If full_C9 risk R2 remains low while C6 or D6 improves, the evidence favors constrained lamina or laminate bending targets instead of forcing all 9 Cij from A0 only.",
    ]


def _recommendation(payload: dict[str, Any]) -> str:
    best_full = payload.get("best_full_C9") or {}
    best_c6 = payload.get("best_lamina_constrained_C6") or {}
    best_d6 = payload.get("best_bending_D6") or {}
    risk = _metric(best_full, "risk_r2_mean")
    weak = _metric(best_full, "weak_r2_mean")
    c6 = _metric(best_c6, "macro_r2_mean") or _metric(best_c6, "C6_mean_r2")
    d6 = _metric(best_d6, "macro_r2_mean") or _metric(best_d6, "D6_mean_r2")
    if risk is not None and risk >= 0.10 and weak is not None and weak >= 0.05:
        return "Continue full_C9 A0-only route, but confirm with true finite-difference and repeated grouped splits."
    if d6 is not None and (c6 is None or d6 >= c6) and (risk is None or d6 >= risk + 0.10):
        return "A0-only appears better suited to bending_D6 than full_C9; prioritize laminate bending stiffness targets."
    if c6 is not None and (risk is None or c6 >= risk + 0.10):
        return "A0-only appears better suited to lamina_constrained_C6 than full_C9; use constrained targets before returning to 9 Cij."
    return "Insufficient completed evidence; finish pilot generation, identifiability, and lightweight model baselines before selecting a phase5 route."


def build_report(root: str | Path) -> dict[str, Any]:
    base = Path(root)
    training_rows = _read_csv(base / "training" / "A0_model_summary.csv")
    physics_rows = _read_csv(base / "training" / "A0_physics_constraint_results.csv")
    ident_rows = _read_csv(base / "identifiability" / "A0_identifiability_summary.csv")
    quality_json = base / "data" / "A0_D7_quality_report.json"
    feature_quality_json = base / "features" / "feature_quality_report.json"

    best_full = _best_row([r for r in training_rows if r.get("target") == "full_C9"], "macro_r2_mean")
    best_c6 = _best_row([r for r in training_rows if r.get("target") == "lamina_constrained_C6"], "macro_r2_mean")
    best_d6 = _best_row([r for r in training_rows if r.get("target") == "bending_D6"], "macro_r2_mean")
    if best_c6 is None:
        best_c6 = _best_row([r for r in training_rows if r.get("target") == "lamina_constrained_C6"], "C6_mean_r2")
    if best_d6 is None:
        best_d6 = _best_row([r for r in training_rows if r.get("target") == "bending_D6"], "D6_mean_r2")

    payload: dict[str, Any] = {
        "root": str(base),
        "training_summary_rows": len(training_rows),
        "physics_constraint_rows": len(physics_rows),
        "identifiability_rows": ident_rows,
        "best_full_C9": best_full,
        "best_lamina_constrained_C6": best_c6,
        "best_bending_D6": best_d6,
        "data_quality_report": str(quality_json) if quality_json.exists() else None,
        "feature_quality_report": str(feature_quality_json) if feature_quality_json.exists() else None,
    }
    payload["answers"] = _answer_questions(payload)
    payload["recommendation"] = _recommendation(payload)

    lines = [
        "# Phase5 A0-only Report",
        "",
        "## Scope",
        "",
        "A0 only, 0/15/30/45/60/75/90 directions, 1-200 kHz. This report aggregates whatever phase5 outputs are currently present.",
        "",
        "## Key Answers",
        "",
    ]
    lines.extend(f"- {answer}" for answer in payload["answers"])
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            payload["recommendation"],
            "",
            "## Best Rows",
            "",
            f"- full_C9: `{best_full or 'not available'}`",
            f"- lamina_constrained_C6: `{best_c6 or 'not available'}`",
            f"- bending_D6: `{best_d6 or 'not available'}`",
            "",
            "## Files",
            "",
            f"- Training rows: {len(training_rows)}",
            f"- Physics constraint rows: {len(physics_rows)}",
            f"- Identifiability rows: {len(ident_rows)}",
        ]
    )
    (base / "phase5_A0_only_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(base / "phase5_A0_only_report.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5_A0_only"))
    args = parser.parse_args()
    payload = build_report(args.root)
    print(f"Phase5 A0-only report written to {Path(args.root) / 'phase5_A0_only_report.md'}")
    print(payload["recommendation"])


if __name__ == "__main__":
    main()
