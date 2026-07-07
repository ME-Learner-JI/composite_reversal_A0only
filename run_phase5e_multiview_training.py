"""Train lightweight phase5e multi-view same-material baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import write_csv
from phase5e_utils import PHASE5E_OUT_DIR, best_by, summarize_rows, write_report_pair
from run_phase5_A0_only_training import fit_ridge, metrics_row


def _load_splits(path: Path) -> dict[str, dict[str, np.ndarray]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {name: {part: np.asarray(indices, dtype=int) for part, indices in split.items()} for name, split in payload.items()}


def _sanitize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)


def load_multiview(root: str | Path) -> dict[str, Any]:
    base = Path(root)
    with np.load(base / "data" / "multiview_A0_dataset.npz", allow_pickle=True) as data:
        wave = _sanitize(data["wave_number_rad_per_m"])
        view_names = [str(x) for x in np.asarray(data["view_names"], dtype=object)]
    with np.load(base / "features" / "multiview_A0_features.npz", allow_pickle=True) as feat:
        features = {key: _sanitize(feat[key]) for key in feat.files if key not in {"frequency_khz", "directions_deg", "valid_mask"}}
    with np.load(base / "targets" / "multiview_targets.npz", allow_pickle=True) as target:
        y = np.asarray(target["full_C9"], dtype=np.float32)
        order = [str(x) for x in np.asarray(target["full_C9_order"], dtype=object)]
    splits = _load_splits(base / "splits" / "multiview_splits.json")
    return {"wave": wave, "features": features, "target": y, "order": order, "splits": splits, "view_names": view_names}


def _feature_stack(features: dict[str, np.ndarray], config: str, view_id: int | None = None) -> np.ndarray:
    keys = {
        "raw_k": ("k",),
        "combined_all": ("k", "cp", "cg", "dk_df", "d2k_df2", "D_eff"),
    }.get(str(config), ("k",))
    arrays = []
    for key in keys:
        arr = features[key]
        if view_id is not None:
            arr = arr[:, view_id : view_id + 1]
        arrays.append(arr[..., 0])
    return np.stack(arrays, axis=1).astype(np.float32)


def run_training(
    root: str | Path = PHASE5E_OUT_DIR / "multiview_pilot500",
    out_dir: str | Path = PHASE5E_OUT_DIR,
    inputs: Sequence[str] = ("raw_k", "combined_all"),
    resume: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "multiview_training_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    data = load_multiview(root)
    y = data["target"]
    order = data["order"]
    splits = {name: split for name, split in data["splits"].items() if name in {"random_70_15_15", "stiffness_stratified_interpolation_70_15_15"}}
    rows: list[dict[str, Any]] = []
    l3_id = data["view_names"].index("L3_0_45_m45_90_s") if "L3_0_45_m45_90_s" in data["view_names"] else 0
    for input_name in inputs:
        x_multi = _feature_stack(data["features"], input_name, None)
        x_l3 = _feature_stack(data["features"], input_name, l3_id)
        for split_name, split in splits.items():
            for model_name, x in (("ridge_multi_view_flatten", x_multi), ("ridge_single_view_L3", x_l3)):
                print(f"[phase5e multiview train] {model_name} | {input_name} | {split_name}", flush=True)
                pred = fit_ridge(x, y, split)
                rows.append(
                    {
                        "target": "full_C9",
                        "model": model_name,
                        "input_config": input_name,
                        "split": split_name,
                        "epochs_ran": 0,
                        "best_val_epoch": 0,
                        "device": "cpu",
                        **metrics_row(y[split["test"]], pred, order),
                    }
                )
                write_csv(result_path, rows)
    summary = summarize_rows(rows, ["target", "model", "input_config", "split"])
    write_csv(out / "multiview_training_summary.csv", summary)
    best_multi = best_by([row for row in summary if row.get("model") == "ridge_multi_view_flatten"], "weak_r2_mean")
    best_single = best_by([row for row in summary if row.get("model") == "ridge_single_view_L3"], "weak_r2_mean")
    improved = False
    if best_multi and best_single:
        improved = float(best_multi.get("weak_r2_mean", -1e9)) > float(best_single.get("weak_r2_mean", -1e9))
    payload = {"rows": len(rows), "best_multi_view": best_multi, "best_single_L3": best_single, "multi_view_improved_C13_C23_C33": improved}
    write_report_pair(
        out,
        "multiview_report",
        payload,
        [
            "# Phase5e Multi-View Pilot Report",
            "",
            f"- best multi-view: `{best_multi}`",
            f"- best single L3: `{best_single}`",
            f"- multi-view improved weak targets: {improved}",
        ],
    )
    return {"results": str(result_path), "summary": str(out / "multiview_training_summary.csv"), **payload}


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE5E_OUT_DIR / "multiview_pilot500")
    parser.add_argument("--out-dir", type=Path, default=PHASE5E_OUT_DIR)
    parser.add_argument("--inputs", default="raw_k,combined_all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_training(args.root, args.out_dir, _split_csv(args.inputs), args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
