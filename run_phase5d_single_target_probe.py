"""Run strengthened phase5d single-target probes for risk Cij parameters."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv
from phase5d_single_layup_utils import load_phase5c_splits, make_stiffness_stratified_interpolation_split, summarize_metric_rows
from phase5d_validation_utils import VALIDATION_OUT_DIR, VALIDATION_SPLIT_NAME, phase5d_feature_stack
from run_phase5_A0_only_training import r2_per_target
from run_phase5c_single_layup_training import load_phase5c_data
from run_phase5d_C9_models import _predict_model


TARGETS = ("C12", "C13", "C22", "C23", "C33")


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _splits(data, out: Path):
    splits = dict(data.splits)
    v2 = out / "splits" / "single_layup_splits_v2.json"
    if v2.exists():
        splits.update(load_phase5c_splits(v2))
    if VALIDATION_SPLIT_NAME not in splits:
        splits[VALIDATION_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(data.targets["full_C9"])
    return {name: splits[name] for name in ("random_70_15_15", VALIDATION_SPLIT_NAME, "stiffness_grouped_70_15_15") if name in splits}


def run_single_target_probe(root: str | Path, out_dir: str | Path, models: Sequence[str], inputs: Sequence[str], resume: bool = False) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "single_target_probe_results.csv"
    if resume and path.exists():
        return {"skipped_existing": True, "results": str(path)}
    splits = _splits(data, out)
    c9 = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    rows: list[dict[str, Any]] = []
    for target_name in TARGETS:
        target_id = order.index(target_name)
        y = c9[:, [target_id]]
        for input_name in inputs:
            x, fourier = phase5d_feature_stack(data.features, data.fourier, input_name)
            for split_name, split in splits.items():
                for model_name in models:
                    started = time.time()
                    print(f"[phase5d single] {target_name} | {model_name} | {input_name} | {split_name}", flush=True)
                    pred, info = _predict_model(str(model_name), x, fourier, y, split, 20260624)
                    r2 = float(r2_per_target(y[split["test"]], pred)[0])
                    rows.append(
                        {
                            "target": target_name,
                            "model": model_name,
                            "input_config": input_name,
                            "split": split_name,
                            "macro_r2": r2,
                            f"{target_name}_r2": r2,
                            "mae": float(np.mean(np.abs(y[split["test"]] - pred))),
                            "train_time_sec": float(time.time() - started),
                            **info,
                        }
                    )
                    write_csv(path, rows)
    write_csv(out / "single_target_probe_summary.csv", summarize_metric_rows(rows, ["target", "model", "input_config", "split"]))
    return {"results": str(path), "rows": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR))
    parser.add_argument("--models", default="ridge,kernel_ridge,A0PolarFourierNet")
    parser.add_argument("--inputs", default="raw_fourier_no_D_eff,D_eff_only,raw_fourier_D_eff_anisotropy,k_cp_cg_derivatives,combined_all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_single_target_probe(args.root, args.out_dir, _split_csv(args.models), _split_csv(args.inputs), args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
