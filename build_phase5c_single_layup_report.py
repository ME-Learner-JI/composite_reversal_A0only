"""Build the phase5c fixed-single-layup A0-only C9 report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from phase5_a0_utils import write_json


WEAK_NAMES = ("C12", "C13", "C22", "C23", "C33")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _to_float(value: Any, default: float | None = None) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def _metric(row: dict[str, Any] | None, *keys: str) -> float | None:
    if not row:
        return None
    for key in keys:
        value = _to_float(row.get(key))
        if value is not None:
            return value
    return None


def _best_row(rows: list[dict[str, str]], metric_keys: tuple[str, ...] = ("macro_r2_mean", "macro_r2")) -> dict[str, str] | None:
    scored: list[tuple[dict[str, str], float]] = []
    for row in rows:
        value = _metric(row, *metric_keys)
        if value is not None:
            scored.append((row, float(value)))
    if not scored:
        return None
    return max(scored, key=lambda item: item[1])[0]


def _best_for(rows: list[dict[str, str]], target: str, split: str | None = None) -> dict[str, str] | None:
    selected = [row for row in rows if row.get("target") == target]
    if split is not None:
        selected = [row for row in selected if row.get("split") == split]
    return _best_row(selected)


def _weak_parameter_summary(row: dict[str, str] | None) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name in WEAK_NAMES:
        out[name] = _metric(row, f"{name}_r2_mean", f"{name}_r2")
    return out


def _feature_help(rows: list[dict[str, str]], target: str) -> dict[str, Any]:
    by_feature: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("target") != target:
            continue
        feature = row.get("input_config", "")
        current = by_feature.get(feature)
        if current is None or (_metric(row, "macro_r2_mean", "macro_r2") or -1e9) > (_metric(current, "macro_r2_mean", "macro_r2") or -1e9):
            by_feature[feature] = row
    best = _best_row(list(by_feature.values()))
    return {"best_input_config": best.get("input_config") if best else None, "best_row": best, "feature_rows": by_feature}


def _physics_help(standard: dict[str, str] | None, physics_rows: list[dict[str, str]]) -> dict[str, Any]:
    best_physics = _best_row(physics_rows)
    base = _metric(standard, "macro_r2_mean", "macro_r2")
    physics = _metric(best_physics, "macro_r2_mean", "macro_r2")
    return {
        "best_physics_row": best_physics,
        "standard_macro_r2": base,
        "physics_macro_r2": physics,
        "helped": None if base is None or physics is None else bool(physics > base),
    }


def _probe_help(probe_rows: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target in WEAK_NAMES:
        row = _best_row([item for item in probe_rows if item.get("target") == target])
        out[target] = {"best_r2": _metric(row, "macro_r2", f"{target}_r2"), "best_row": row}
    return out


def _rank_row(ident_rows: list[dict[str, str]], target: str) -> dict[str, str] | None:
    selected = [row for row in ident_rows if row.get("target") == target]
    if not selected:
        return None
    return min(selected, key=lambda row: _to_float(row.get("condition_number"), float("inf")) or float("inf"))


def _full_c9_success(best_random: dict[str, str] | None, best_grouped: dict[str, str] | None, ident: dict[str, str] | None) -> dict[str, Any]:
    weak = _metric(best_random, "weak_r2_mean", "weak_r2")
    weak_params = _weak_parameter_summary(best_random)
    count_weak_ok = sum(1 for name in ("C12", "C13", "C23", "C33") if (weak_params.get(name) is not None and float(weak_params[name]) >= 0.15))
    criteria = {
        "random_macro_r2_ge_0_70": (_metric(best_random, "macro_r2_mean", "macro_r2") or -1e9) >= 0.70,
        "grouped_macro_r2_ge_0_50": (_metric(best_grouped, "macro_r2_mean", "macro_r2") or -1e9) >= 0.50,
        "weak_r2_ge_0_25": (weak or -1e9) >= 0.25,
        "three_of_C12_C13_C23_C33_ge_0_15": count_weak_ok >= 3,
        "C22_r2_ge_0_25": (weak_params.get("C22") or -1e9) >= 0.25,
        "fd_rank_1e_3_eq_9": (_metric(ident, "rank_1e-3", "effective_rank_1e-3") or -1) >= 9,
        "C23_C33_not_collinear": abs(_metric(ident, "C23_C33_cosine") or 1.0) < 0.95,
    }
    return {"criteria": criteria, "passed": bool(all(criteria.values()))}


def _answers(payload: dict[str, Any]) -> list[str]:
    best_full_random = payload.get("best_full_C9_random")
    best_full_grouped = payload.get("best_full_C9_grouped")
    best_c6 = payload.get("best_lamina_constrained_C6")
    best_d6 = payload.get("best_bending_D6")
    full_success = payload.get("full_C9_success", {})
    weak = payload.get("full_C9_weak_parameters", {})
    ident = payload.get("full_C9_identifiability") or {}
    feature = payload.get("feature_effects", {}).get("full_C9", {})
    physics = payload.get("physics_effect", {})
    probes = payload.get("single_target_probes", {})

    return [
        "固定单一铺层后，full_C9 " + ("达到稳定反演标准。" if full_success.get("passed") else "尚未达到稳定反演标准或证据不完整。"),
        f"full_C9 最弱参数当前为: {weak}.",
        f"C12/C13 cosine={ident.get('C12_C13_cosine', 'NA')}；C23/C33 cosine={ident.get('C23_C33_cosine', 'NA')}.",
        f"lamina_C6 best macro/mean R2={_metric(best_c6, 'macro_r2_mean', 'macro_r2', 'C6_mean_r2_mean', 'C6_mean_r2')}.",
        f"bending_D6 best macro/mean R2={_metric(best_d6, 'macro_r2_mean', 'macro_r2', 'D6_mean_r2_mean', 'D6_mean_r2')}.",
        f"cp/cg/导数和其它输入的最佳 full_C9 配置为 {feature.get('best_input_config')}.",
        "Fourier/D_eff/anisotropy " + (f"最佳配置为 {feature.get('best_input_config')}." if feature.get("best_input_config") else "尚无足够训练结果判断。"),
        f"物理约束 best macro R2={physics.get('physics_macro_r2')}；是否优于普通训练={physics.get('helped')}.",
        f"单目标 probe 结果: { {name: data.get('best_r2') for name, data in probes.items()} }.",
        "最终建议：" + str(payload.get("recommendation")),
    ]


def _recommendation(payload: dict[str, Any]) -> str:
    success = payload.get("full_C9_success", {}).get("passed")
    c6 = _metric(payload.get("best_lamina_constrained_C6"), "macro_r2_mean", "macro_r2", "C6_mean_r2_mean", "C6_mean_r2")
    d6 = _metric(payload.get("best_bending_D6"), "macro_r2_mean", "macro_r2", "D6_mean_r2_mean", "D6_mean_r2")
    full = _metric(payload.get("best_full_C9_random"), "macro_r2_mean", "macro_r2")
    if success:
        return "继续 A0-only full_C9，但用 stiffness_grouped 和 extreme OOD 作为主要验收。"
    if d6 is not None and (full is None or d6 >= full + 0.20) and (c6 is None or d6 >= c6):
        return "优先改用 bending_D6；A0-only 对弯曲刚度最直接。"
    if c6 is not None and (full is None or c6 >= full + 0.10):
        return "优先改用 lamina_constrained_C6；若要 full_C9，需要增加其它物理观测。"
    return "先补齐真实 finite-difference、physics loss 和 probe 结果，再决定是否继续 full_C9。"


def build_report(root: str | Path) -> dict[str, Any]:
    base = Path(root)
    training_rows = _read_csv(base / "training" / "model_summary.csv")
    physics_rows = _read_csv(base / "training" / "physics_constraint_results.csv")
    probe_rows = _read_csv(base / "training" / "single_target_probe_results.csv")
    ident_rows = _read_csv(base / "identifiability" / "finite_difference_summary.csv")
    data_quality = _read_json(base / "data" / "single_layup_A0_quality_report.json")
    feature_quality = _read_json(base / "features" / "feature_quality_report.json")

    best_full_random = _best_for(training_rows, "full_C9", "random_70_15_15")
    best_full_grouped = _best_for(training_rows, "full_C9", "stiffness_grouped_70_15_15")
    best_c6 = _best_for(training_rows, "lamina_constrained_C6")
    best_d6 = _best_for(training_rows, "bending_D6")
    full_ident = _rank_row(ident_rows, "full_C9")
    feature_effects = {target: _feature_help(training_rows, target) for target in ("full_C9", "lamina_constrained_C6", "bending_D6")}

    payload: dict[str, Any] = {
        "root": str(base),
        "training_summary_rows": len(training_rows),
        "physics_constraint_rows": len(physics_rows),
        "single_target_probe_rows": len(probe_rows),
        "identifiability_rows": len(ident_rows),
        "data_quality": data_quality,
        "feature_quality": feature_quality,
        "best_full_C9_random": best_full_random,
        "best_full_C9_grouped": best_full_grouped,
        "best_lamina_constrained_C6": best_c6,
        "best_bending_D6": best_d6,
        "full_C9_weak_parameters": _weak_parameter_summary(best_full_random),
        "full_C9_identifiability": full_ident,
        "feature_effects": feature_effects,
        "physics_effect": _physics_help(best_full_random, physics_rows),
        "single_target_probes": _probe_help(probe_rows),
    }
    payload["full_C9_success"] = _full_c9_success(best_full_random, best_full_grouped, full_ident)
    payload["recommendation"] = _recommendation(payload)
    payload["answers"] = _answers(payload)

    lines = [
        "# Phase5c Single-Layup A0 C9 Report",
        "",
        "## Scope",
        "",
        "Fixed single layup [0/45/-45/90]s, A0 only, 0/15/30/45/60/75/90 deg, 1-200 kHz.",
        "",
        "## Key Answers",
        "",
    ]
    lines.extend(f"- {answer}" for answer in payload["answers"])
    lines.extend(
        [
            "",
            "## Success Criteria",
            "",
            "```json",
            json.dumps(payload["full_C9_success"], indent=2, ensure_ascii=False),
            "```",
            "",
            "## Best Rows",
            "",
            f"- full_C9 random: `{best_full_random or 'not available'}`",
            f"- full_C9 stiffness_grouped: `{best_full_grouped or 'not available'}`",
            f"- lamina_C6: `{best_c6 or 'not available'}`",
            f"- bending_D6: `{best_d6 or 'not available'}`",
            "",
            "## Recommendation",
            "",
            payload["recommendation"],
            "",
        ]
    )
    (base / "phase5c_single_layup_A0_C9_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(base / "phase5c_single_layup_A0_C9_report.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    args = parser.parse_args()
    payload = build_report(args.root)
    print(f"Phase5c report written to {Path(args.root) / 'phase5c_single_layup_A0_C9_report.md'}")
    print(payload["recommendation"])


if __name__ == "__main__":
    main()
