"""Audit phase5c/phase5d code presence and phase5c output completeness."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from phase5_a0_utils import write_csv, write_json
from phase5d_validation_utils import VALIDATION_OUT_DIR


PHASE5C_REQUIRED_SCRIPTS = [
    "generate_phase5c_single_layup_A0_dataset.py",
    "run_phase5c_single_layup_training.py",
    "phase5_a0_utils.py",
    "phase5_a0_models.py",
    "build_phase5c_single_layup_report.py",
]

PHASE5D_EXPECTED_SCRIPTS = [
    "audit_phase5d_code_and_outputs.py",
    "audit_phase5d_D_eff.py",
    "audit_phase5d_stiffness_split.py",
    "run_phase5d_C9_validation.py",
    "run_phase5d_single_target_probe.py",
    "run_phase5d_target_parameterization.py",
    "run_phase5d_learning_curve.py",
    "build_phase5d_report.py",
]


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    import csv

    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _split_disjoint(split: dict[str, list[int]]) -> bool:
    train = set(split.get("train", []))
    val = set(split.get("val", []))
    test = set(split.get("test", []))
    return not (train & val or train & test or val & test)


def audit_code_and_outputs(root: str | Path, out_dir: str | Path) -> dict[str, Any]:
    base = Path(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    script_status = {name: (repo / name).exists() for name in PHASE5C_REQUIRED_SCRIPTS + PHASE5D_EXPECTED_SCRIPTS}
    output_paths = {
        "dataset": base / "data" / "single_layup_A0_D7_dataset.npz",
        "features": base / "features" / "single_layup_A0_features.npz",
        "targets": base / "targets" / "single_layup_targets.npz",
        "splits": base / "splits" / "single_layup_splits.json",
        "training_results": base / "training" / "model_results.csv",
        "training_summary": base / "training" / "model_summary.csv",
        "phase5c_report": base / "phase5c_single_layup_A0_C9_report.json",
    }
    output_status = {name: path.exists() for name, path in output_paths.items()}
    dataset_checks: dict[str, Any] = {}
    if output_paths["dataset"].exists():
        with np.load(output_paths["dataset"], allow_pickle=True) as npz:
            wave = np.asarray(npz["wave_number_rad_per_m"])
            dataset_checks["wave_shape"] = list(wave.shape)
            dataset_checks["shape_is_A0_D7_200"] = bool(wave.ndim == 4 and wave.shape[1:] == (7, 200, 1))
            dataset_checks["frequency_is_1_to_200"] = bool(np.allclose(np.asarray(npz["frequency_khz"]), np.arange(1.0, 201.0)))
            dataset_checks["mode_labels_A0_only"] = [str(x) for x in np.asarray(npz["mode_labels"], dtype=object)] == ["A0"]
            stack = np.asarray(npz["stack"], dtype=float)
            dataset_checks["all_stack_identical"] = bool(np.allclose(stack, stack[0], equal_nan=True))
    if output_paths["features"].exists():
        with np.load(output_paths["features"], allow_pickle=True) as npz:
            finite = {name: float(np.mean(np.isfinite(np.asarray(npz[name])))) for name in npz.files if name not in {"frequency_khz", "directions_deg"}}
            dataset_checks["feature_finite_fraction"] = finite
            dataset_checks["all_feature_finite_fraction_1"] = bool(all(v >= 0.999999 for v in finite.values()))
    if output_paths["targets"].exists():
        with np.load(output_paths["targets"], allow_pickle=True) as npz:
            dataset_checks["target_fields_present"] = all(name in npz.files for name in ("full_C9", "lamina_constrained_C6", "bending_D6"))
    if output_paths["splits"].exists():
        splits = json.loads(output_paths["splits"].read_text(encoding="utf-8"))
        dataset_checks["splits_disjoint"] = {name: _split_disjoint(split) for name, split in splits.items()}

    suspicious: list[dict[str, Any]] = []
    for row_id, row in enumerate(_csv_rows(output_paths["training_results"])):
        epochs = float(row.get("epochs_ran", 999) or 999)
        macro = float(row.get("macro_r2", 0) or 0)
        weak = float(row.get("weak_r2", 0) or 0)
        if epochs <= 2 or macro < -5 or weak < -5:
            suspicious.append({"row_id": row_id, **row})
    write_csv(out / "suspicious_rows.csv", suspicious)

    absolute_path_hits: list[dict[str, str]] = []
    pattern = re.compile(r"[A-Za-z]:\\\\")
    for path in repo.glob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            absolute_path_hits.append({"file": str(path), "issue": "absolute_windows_path_literal"})

    payload = {
        "phase5c_required_scripts": {name: script_status[name] for name in PHASE5C_REQUIRED_SCRIPTS},
        "phase5d_scripts": {name: script_status[name] for name in PHASE5D_EXPECTED_SCRIPTS},
        "phase5c_outputs": output_status,
        "dataset_checks": dataset_checks,
        "suspicious_row_count": len(suspicious),
        "absolute_path_hits": absolute_path_hits,
        "code_feasible": bool(all(script_status[name] for name in PHASE5C_REQUIRED_SCRIPTS) and output_status["dataset"]),
    }
    write_json(out / "code_output_audit.json", payload)
    lines = [
        "# Phase5d Code And Output Audit",
        "",
        f"- code feasible: `{payload['code_feasible']}`",
        f"- missing phase5c scripts: `{[k for k, v in payload['phase5c_required_scripts'].items() if not v]}`",
        f"- missing phase5c outputs: `{[k for k, v in payload['phase5c_outputs'].items() if not v]}`",
        f"- suspicious training rows: `{len(suspicious)}`",
        f"- absolute Windows path hits: `{len(absolute_path_hits)}`",
    ]
    (out / "code_output_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    args = parser.parse_args()
    print(json.dumps(audit_code_and_outputs(args.root, args.out_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
