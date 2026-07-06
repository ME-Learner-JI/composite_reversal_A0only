"""Run phase5d C9 models, single-target probes, and target parameterizations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from phase5_a0_utils import STIFFNESS_ORDER, stiffness_vector_to_matrix_gpa
from phase5d_single_layup_utils import (
    PHASE5D_OUT_DIR,
    PHASE5D_SPLIT_NAME,
    c9_combination_targets,
    load_phase5c_splits,
    make_stiffness_stratified_interpolation_split,
    summarize_metric_rows,
    write_csv,
    write_json,
)
from run_phase5_A0_only_training import fit_ridge, metrics_row, r2_per_target, train_torch_model
from run_phase5c_single_layup_training import load_phase5c_data, stack_feature_config


PROBE_TARGETS = ("C12", "C13", "C22", "C23", "C33")


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _ensure_splits(data, phase5d_root: Path) -> dict[str, dict[str, np.ndarray]]:
    splits = dict(data.splits)
    split_path = phase5d_root / "split_audit" / "phase5d_splits.json"
    if split_path.exists():
        splits.update(load_phase5c_splits(split_path))
    if PHASE5D_SPLIT_NAME not in splits:
        splits[PHASE5D_SPLIT_NAME] = make_stiffness_stratified_interpolation_split(data.targets["full_C9"])
    return {
        name: splits[name]
        for name in ("random_70_15_15", PHASE5D_SPLIT_NAME, "stiffness_grouped_70_15_15")
        if name in splits
    }


def _flatten_standardize(x: np.ndarray, split: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train = x[split["train"]].reshape(len(split["train"]), -1).astype(np.float64)
    test = x[split["test"]].reshape(len(split["test"]), -1).astype(np.float64)
    mean = np.mean(train, axis=0, keepdims=True)
    std = np.maximum(np.std(train, axis=0, keepdims=True), 1e-6)
    return (train - mean) / std, (test - mean) / std, mean, std


def _target_standardize(y: np.ndarray, split: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(y[split["train"]], axis=0, keepdims=True)
    std = np.maximum(np.std(y[split["train"]], axis=0, keepdims=True), 1e-6)
    return mean, std


def _feature_stack(data, name: str) -> tuple[np.ndarray, np.ndarray]:
    if name != "combined_all":
        return stack_feature_config(data, name)
    x1, fourier = stack_feature_config(data, "k_cp_cg_derivatives")
    x2, _ = stack_feature_config(data, "raw_fourier_D_eff_anisotropy")
    # Keep k only once; append D_eff and anisotropy channels from x2.
    x = np.concatenate([x1, x2[:, 1:]], axis=1)
    return x.astype(np.float32), fourier


def _predict_sklearn(model_name: str, x: np.ndarray, y: np.ndarray, split: dict[str, np.ndarray]) -> np.ndarray:
    x_train, x_test, _, _ = _flatten_standardize(x, split)
    y_mean, y_std = _target_standardize(y, split)
    y_train = (y[split["train"]] - y_mean) / y_std
    name = model_name.lower()
    if name == "ridge":
        return fit_ridge(x, y, split)
    if name == "kernel_ridge":
        from sklearn.kernel_ridge import KernelRidge

        model = KernelRidge(kernel="rbf", alpha=1.0, gamma=1.0 / max(1, min(512, x_train.shape[1])))
        model.fit(x_train, y_train)
        return (model.predict(x_test) * y_std + y_mean).astype(np.float32)
    if name == "pls":
        from sklearn.cross_decomposition import PLSRegression

        n_comp = int(min(16, max(1, y.shape[1]), max(1, len(split["train"]) - 1)))
        model = PLSRegression(n_components=n_comp, scale=False)
        model.fit(x_train, y_train)
        return (model.predict(x_test) * y_std + y_mean).astype(np.float32)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        model = ExtraTreesRegressor(n_estimators=200, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=20260624)
        model.fit(x_train, y_train)
        return (model.predict(x_test) * y_std + y_mean).astype(np.float32)
    raise KeyError(f"Unsupported sklearn model: {model_name}")


def _predict_model(model_name: str, x: np.ndarray, fourier: np.ndarray, y: np.ndarray, split: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    if model_name in {"ridge", "kernel_ridge", "pls", "extra_trees"}:
        return _predict_sklearn(model_name, x, y, split), {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
    pred, info = train_torch_model(model_name, x, fourier, y, split, int(seed), 300, 30, 64)
    return pred, info


def _spd_valid_rate(c9: np.ndarray) -> float:
    mats = stiffness_vector_to_matrix_gpa(np.asarray(c9, dtype=float))
    return float(np.mean([np.all(np.linalg.eigvalsh(mat) > 1e-8) for mat in mats]))


def run_c9_models(
    root: str | Path,
    out_dir: str | Path,
    models: Sequence[str],
    inputs: Sequence[str],
    target: str = "full_C9",
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "C9_model_results.csv"
    if resume and result_path.exists():
        return {"skipped_existing": True, "results": str(result_path)}
    splits = _ensure_splits(data, out)
    y = data.targets[target]
    order = data.target_orders[target]
    rows: list[dict[str, Any]] = []
    for input_name in inputs:
        x, fourier = _feature_stack(data, input_name)
        for split_name, split in splits.items():
            for model_name in models:
                started = time.time()
                print(f"[phase5d C9] {model_name} | {input_name} | {split_name}", flush=True)
                pred, info = _predict_model(model_name, x, fourier, y, split, 20260624)
                row = {
                    "target": target,
                    "model": model_name,
                    "input_config": input_name,
                    "split": split_name,
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred) if target == "full_C9" else "",
                    **info,
                    **metrics_row(y[split["test"]], pred, order),
                }
                rows.append(row)
                write_csv(result_path, rows)
    write_csv(out / "C9_model_summary.csv", summarize_metric_rows(rows, ["target", "model", "input_config", "split"]))
    return {"results": str(result_path), "rows": len(rows)}


def run_single_target_probes(data, out: Path, models: Sequence[str], inputs: Sequence[str], splits: dict[str, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    path = out / "single_target_probe_results.csv"
    c9 = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    rows: list[dict[str, Any]] = []
    for target_name in PROBE_TARGETS:
        target_id = order.index(target_name)
        y = c9[:, [target_id]]
        for input_name in inputs:
            x, fourier = _feature_stack(data, input_name)
            for split_name, split in splits.items():
                for model_name in models:
                    started = time.time()
                    print(f"[phase5d probe] {target_name} | {model_name} | {input_name} | {split_name}", flush=True)
                    pred, info = _predict_model(model_name, x, fourier, y, split, 20260624)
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
    return rows


def run_target_parameterizations(data, out: Path, splits: dict[str, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    path = out / "target_parameterization_results.csv"
    c9 = data.targets["full_C9"]
    d6 = data.targets["bending_D6"]
    combo, combo_names = c9_combination_targets(c9)
    x, fourier = _feature_stack(data, "combined_all")
    rows: list[dict[str, Any]] = []
    for split_name, split in splits.items():
        for parameterization, y_aug, aux_weight in (
            ("direct_C9", c9, 0.0),
            ("C9_plus_combinations", np.column_stack([c9, combo * np.sqrt(0.1)]), 0.1),
            ("hybrid_physics_C9_lambdaD_0.05", np.column_stack([c9, d6 * np.sqrt(0.05)]), 0.05),
            ("hybrid_physics_C9_lambdaD_0.10", np.column_stack([c9, d6 * np.sqrt(0.10)]), 0.10),
        ):
            for model_name in ("ridge", "A0PolarFourierNet"):
                started = time.time()
                print(f"[phase5d param] {parameterization} | {model_name} | {split_name}", flush=True)
                pred_aug, info = _predict_model(model_name, x, fourier, y_aug, split, 20260624)
                pred = pred_aug[:, :9]
                row = {
                    "parameterization": parameterization,
                    "model": model_name,
                    "input_config": "combined_all",
                    "split": split_name,
                    "aux_weight": float(aux_weight),
                    "train_time_sec": float(time.time() - started),
                    "SPD_valid_rate": _spd_valid_rate(pred),
                    **info,
                    **metrics_row(c9[split["test"]], pred, list(STIFFNESS_ORDER)),
                }
                rows.append(row)
                write_csv(path, rows)
    return rows


def run_phase5d_all(root: str | Path, out_dir: str | Path, models: Sequence[str], inputs: Sequence[str], resume: bool = False) -> dict[str, Any]:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c9_result = run_c9_models(root, out, models, inputs, "full_C9", resume=resume)
    splits = _ensure_splits(data, out)
    probe_rows = run_single_target_probes(data, out, [m for m in models if m in {"ridge", "kernel_ridge", "A0PolarFourierNet"}], [i for i in inputs if i != "raw_k"], splits)
    param_rows = run_target_parameterizations(data, out, splits)
    write_json(out / "phase5d_C9_model_config.json", {"models": list(models), "inputs": list(inputs), "root": str(root)})
    return {"C9": c9_result, "probe_rows": len(probe_rows), "parameterization_rows": len(param_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--out-dir", type=Path, default=PHASE5D_OUT_DIR)
    parser.add_argument("--target", default="full_C9")
    parser.add_argument("--models", default="ridge,kernel_ridge,pls,extra_trees,A0PolarFourierNet")
    parser.add_argument("--inputs", default="raw_k,k_cp_cg_derivatives,raw_fourier_D_eff_anisotropy,combined_all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run_phase5d_all(args.root, args.out_dir, _split_csv(args.models), _split_csv(args.inputs), args.resume)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
