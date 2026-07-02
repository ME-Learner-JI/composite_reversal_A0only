"""Train lightweight phase5 A0-only baselines.

This script is deliberately smaller than the phase3/phase4 model stack. The
goal of phase5 is to decide whether A0-only observations are informative for
full C9, constrained C6, or laminate bending D6 targets before spending time on
larger architectures.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from phase5_a0_models import create_phase5_model
from phase5_a0_utils import parse_float_csv, write_csv, write_json


WEAK_NAMES = ("C12", "C13", "C23", "C33")
RISK_NAMES = ("C12", "C13", "C22", "C23", "C33")
STRONG_NAMES = ("C11", "C44", "C55", "C66")


@dataclass
class Phase5Data:
    root: Path
    wave: np.ndarray
    valid_mask: np.ndarray
    features: dict[str, np.ndarray]
    fourier: np.ndarray
    targets: dict[str, np.ndarray]
    target_orders: dict[str, list[str]]
    layup_signature: np.ndarray
    source_sample_id: np.ndarray
    frequency_khz: np.ndarray
    directions_deg: np.ndarray


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of the expected files exist: " + ", ".join(str(p) for p in paths))


def _sanitize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)


def load_phase5_data(root: str | Path) -> Phase5Data:
    base = Path(root)
    data_path = _first_existing(
        [
            base / "data" / "A0_D7_1to200k_full3000.npz",
            base / "data" / "A0_D7_1to200k_pilot500.npz",
        ]
    )
    feature_path = base / "features" / "A0_D7_features.npz"
    target_path = base / "targets" / "targets_A0_phase5.npz"
    if not feature_path.exists() or not target_path.exists():
        raise FileNotFoundError("Phase5 features/targets are missing. Run run_phase5_A0_only_pipeline.py first.")

    with np.load(data_path, allow_pickle=True) as data_npz:
        wave = np.asarray(data_npz["wave_number_rad_per_m"], dtype=np.float32)
        valid_mask = np.asarray(data_npz["valid_mask"], dtype=bool)
        layup = np.asarray(data_npz.get("layup_signature", np.array([""] * wave.shape[0], dtype=object)), dtype=object)
        source_ids = np.asarray(data_npz.get("source_sample_id", np.arange(wave.shape[0])), dtype=int)
        frequency = np.asarray(data_npz["frequency_khz"], dtype=float)
        directions = np.asarray(data_npz["directions_deg"], dtype=float)
    with np.load(feature_path, allow_pickle=True) as feat_npz:
        features = {name: _sanitize(feat_npz[name]) for name in ("k", "cp", "cg", "dk_df", "d2k_df2", "direction_residual", "D_eff") if name in feat_npz}
        fourier = _sanitize(feat_npz["fourier_coefficients"])
    with np.load(target_path, allow_pickle=True) as tgt_npz:
        targets = {
            "full_C9": np.asarray(tgt_npz["full_C9"], dtype=np.float32),
            "lamina_constrained_C6": np.asarray(tgt_npz["lamina_constrained_C6"], dtype=np.float32),
            "bending_D6": np.asarray(tgt_npz["bending_D6"], dtype=np.float32),
        }
        target_orders = {
            "full_C9": [str(x) for x in np.asarray(tgt_npz["full_C9_order"], dtype=object)],
            "lamina_constrained_C6": [str(x) for x in np.asarray(tgt_npz["lamina_constrained_C6_order"], dtype=object)],
            "bending_D6": [str(x) for x in np.asarray(tgt_npz["bending_D6_order"], dtype=object)],
        }
    return Phase5Data(base, wave, valid_mask, features, fourier, targets, target_orders, layup, source_ids, frequency, directions)


def make_grouped_split(groups: np.ndarray, seed: int, fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    groups = np.asarray(groups, dtype=object)
    if not np.any(groups != ""):
        groups = np.arange(groups.shape[0], dtype=object)
    unique = np.unique(groups)
    rng.shuffle(unique)
    target = np.asarray(fractions) * groups.shape[0]
    buckets: list[list[Any]] = [[], [], []]
    counts = np.zeros(3, dtype=int)
    group_sizes = {g: int(np.sum(groups == g)) for g in unique}
    for group in sorted(unique, key=lambda g: group_sizes[g], reverse=True):
        score = counts / np.maximum(target, 1.0)
        idx = int(np.argmin(score))
        buckets[idx].append(group)
        counts[idx] += group_sizes[group]
    out: dict[str, np.ndarray] = {}
    for name, bucket in zip(("train", "val", "test"), buckets):
        out[name] = np.where(np.isin(groups, np.asarray(bucket, dtype=object)))[0]
    return out


def make_random_split(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    return {"train": idx[:n_train], "val": idx[n_train : n_train + n_val], "test": idx[n_train + n_val :]}


def build_splits(data: Phase5Data, names: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    splits: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        if name == "random_70_15_15":
            splits[name] = make_random_split(data.wave.shape[0], 20260624)
        elif name == "grouped_by_angle_sequence_70_15_15":
            splits[name] = make_grouped_split(data.layup_signature, 20260624)
        elif name.startswith("repeated_grouped_seed_"):
            seed = 20260624 + int(name.rsplit("_", 1)[-1])
            splits[name] = make_grouped_split(data.layup_signature, seed)
        else:
            splits[name] = make_grouped_split(data.layup_signature, 20260624)
    return splits


def stack_feature_config(data: Phase5Data, config_name: str) -> tuple[np.ndarray, np.ndarray]:
    configs: dict[str, list[str]] = {
        "raw_k": ["k"],
        "k_cp_cg": ["k", "cp", "cg"],
        "k_cp_cg_derivatives": ["k", "cp", "cg", "dk_df", "d2k_df2"],
        "raw_fourier": ["k"],
        "raw_fourier_D_eff": ["k", "D_eff"],
    }
    names = configs.get(config_name, configs["raw_k"])
    channels = [data.features[name][..., 0] for name in names]
    x = np.stack(channels, axis=1).astype(np.float32)  # [N, C, D, F]
    return x, data.fourier.astype(np.float32)


def _fit_normalizer(x: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = tuple(i for i in range(x.ndim) if i != 1)
    mean = np.mean(x[idx], axis=axes, keepdims=True)
    std = np.std(x[idx], axis=axes, keepdims=True)
    return mean.astype(np.float32), np.maximum(std.astype(np.float32), 1e-6)


def _normalize_targets(y: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(y[idx], axis=0, keepdims=True)
    std = np.std(y[idx], axis=0, keepdims=True)
    return mean.astype(np.float32), np.maximum(std.astype(np.float32), 1e-6)


def r2_per_target(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def metrics_row(y_true: np.ndarray, y_pred: np.ndarray, order: Sequence[str]) -> dict[str, Any]:
    r2 = r2_per_target(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred), axis=0)
    rel = mae / np.maximum(np.mean(np.abs(y_true), axis=0), 1e-12)
    row: dict[str, Any] = {
        "macro_r2": float(np.mean(r2)),
        "macro_relative_mae": float(np.mean(rel)),
    }
    for name, val in zip(order, r2):
        row[f"{name}_r2"] = float(val)
    for name, val in zip(order, mae):
        row[f"{name}_mae"] = float(val)
    weak_idx = [i for i, name in enumerate(order) if name in WEAK_NAMES]
    risk_idx = [i for i, name in enumerate(order) if name in RISK_NAMES]
    strong_idx = [i for i, name in enumerate(order) if name in STRONG_NAMES]
    if weak_idx:
        row["weak_r2"] = float(np.mean(r2[weak_idx]))
        row["weak_relative_mae"] = float(np.mean(rel[weak_idx]))
    if risk_idx:
        row["risk_r2"] = float(np.mean(r2[risk_idx]))
        row["risk_relative_mae"] = float(np.mean(rel[risk_idx]))
    if strong_idx:
        row["strong_r2"] = float(np.mean(r2[strong_idx]))
    if len(order) == 6 and str(order[0]).startswith("C"):
        row["C6_mean_r2"] = float(np.mean(r2))
    if len(order) == 6 and str(order[0]).startswith("D"):
        row["D6_mean_r2"] = float(np.mean(r2))
    return row


def fit_ridge(x: np.ndarray, y: np.ndarray, split: dict[str, np.ndarray], alpha: float = 10.0) -> np.ndarray:
    x_train = x[split["train"]].reshape(len(split["train"]), -1).astype(np.float64)
    x_test = x[split["test"]].reshape(len(split["test"]), -1).astype(np.float64)
    y_train = y[split["train"]].astype(np.float64)
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    x_std = np.maximum(np.std(x_train, axis=0, keepdims=True), 1e-6)
    y_mean, y_std = _normalize_targets(y, split["train"])
    xt = (x_train - x_mean) / x_std
    yt = (y_train - y_mean) / y_std
    # Use the dual form because flattened A0 features can have more columns
    # than samples, especially for derivative/Fourier/D_eff configurations.
    kernel = xt @ xt.T
    dual = np.linalg.solve(kernel + float(alpha) * np.eye(kernel.shape[0]), yt)
    pred = ((x_test - x_mean) / x_std) @ xt.T @ dual * y_std + y_mean
    return pred.astype(np.float32)


def train_torch_model(
    model_name: str,
    x: np.ndarray,
    fourier: np.ndarray,
    y: np.ndarray,
    split: dict[str, np.ndarray],
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lr: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_mean, x_std = _fit_normalizer(x, split["train"])
    fourier_mean = np.mean(fourier[split["train"]], axis=(0, 1), keepdims=True)
    fourier_std = np.maximum(np.std(fourier[split["train"]], axis=(0, 1), keepdims=True), 1e-6)
    y_mean, y_std = _normalize_targets(y, split["train"])

    x_norm = (x - x_mean) / x_std
    fourier_norm = (fourier - fourier_mean) / fourier_std
    y_norm = (y - y_mean) / y_std

    train_ds = TensorDataset(
        torch.tensor(x_norm[split["train"]], dtype=torch.float32),
        torch.tensor(fourier_norm[split["train"]], dtype=torch.float32),
        torch.tensor(y_norm[split["train"]], dtype=torch.float32),
    )
    val_x = torch.tensor(x_norm[split["val"]], dtype=torch.float32, device=device)
    val_f = torch.tensor(fourier_norm[split["val"]], dtype=torch.float32, device=device)
    val_y = torch.tensor(y_norm[split["val"]], dtype=torch.float32, device=device)
    test_x = torch.tensor(x_norm[split["test"]], dtype=torch.float32, device=device)
    test_f = torch.tensor(fourier_norm[split["test"]], dtype=torch.float32, device=device)

    model = create_phase5_model(model_name, x.shape[1], y.shape[1], x.shape[2], x.shape[3]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    loss_fn = torch.nn.SmoothL1Loss()
    loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        for xb, fb, yb in loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb, fb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x, val_f), val_y).detach().cpu())
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= int(patience):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_norm = model(test_x, test_f).detach().cpu().numpy()
    pred = pred_norm * y_std + y_mean
    info = {"epochs_ran": epoch, "best_val_epoch": best_epoch, "best_val_loss": best_val, "device": str(device)}
    return pred.astype(np.float32), info


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ["target", "model", "input_config", "split"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k, "") for k in keys), []).append(row)
    summary = []
    metric_keys = sorted({k for row in rows for k in row if k.endswith("_r2") or k.endswith("_mae") or k in {"macro_r2", "weak_r2", "risk_r2", "C6_mean_r2", "D6_mean_r2", "macro_relative_mae"}})
    for group, group_rows in groups.items():
        out = {k: v for k, v in zip(keys, group)}
        out["runs"] = len(group_rows)
        for metric in metric_keys:
            vals = [float(r[metric]) for r in group_rows if metric in r and str(r[metric]) != ""]
            if vals:
                out[f"{metric}_mean"] = float(np.mean(vals))
                out[f"{metric}_std"] = float(np.std(vals))
        summary.append(out)
    return summary


def run_training(
    root: str | Path,
    models: Sequence[str],
    targets: Sequence[str],
    max_epochs: int,
    patience: int,
    batch_size: int,
    seeds: Sequence[int],
    resume: bool = False,
) -> dict[str, Any]:
    data = load_phase5_data(root)
    out_dir = data.root / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "A0_model_results.csv"
    summary_path = out_dir / "A0_model_summary.csv"
    if resume and result_path.exists() and summary_path.exists():
        return {"skipped_existing": True, "results": str(result_path), "summary": str(summary_path)}

    feature_configs = ("raw_k", "k_cp_cg", "k_cp_cg_derivatives", "raw_fourier", "raw_fourier_D_eff")
    split_names = ("grouped_by_angle_sequence_70_15_15", "repeated_grouped_seed_1", "repeated_grouped_seed_2", "repeated_grouped_seed_3")
    splits = build_splits(data, split_names)
    rows: list[dict[str, Any]] = []
    for target_name in targets:
        y = data.targets[target_name]
        order = data.target_orders[target_name]
        for feature_name in feature_configs:
            x, fourier = stack_feature_config(data, feature_name)
            for split_name, split in splits.items():
                for model_name in models:
                    for seed in seeds:
                        started = time.time()
                        print(f"[phase5 train] {target_name} | {feature_name} | {split_name} | {model_name} | seed={seed}", flush=True)
                        if model_name.lower() == "ridge":
                            pred = fit_ridge(x, y, split)
                            info: dict[str, Any] = {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
                        else:
                            pred, info = train_torch_model(model_name, x, fourier, y, split, int(seed), max_epochs, patience, batch_size)
                        row = {
                            "target": target_name,
                            "model": model_name,
                            "input_config": feature_name,
                            "split": split_name,
                            "seed": int(seed),
                            "train_size": int(len(split["train"])),
                            "val_size": int(len(split["val"])),
                            "test_size": int(len(split["test"])),
                            "train_time_sec": float(time.time() - started),
                            **info,
                            **metrics_row(y[split["test"]], pred, order),
                        }
                        rows.append(row)
                        write_csv(result_path, rows)
                        write_csv(summary_path, summarize_rows(rows))
    write_json(out_dir / "phase5_training_config.json", {"models": list(models), "targets": list(targets), "seeds": list(seeds), "max_epochs": max_epochs, "patience": patience, "batch_size": batch_size})
    return {"results": str(result_path), "summary": str(summary_path), "rows": len(rows)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/phase5_A0_only"))
    p.add_argument("--models", default="ridge,M2_A0_CNN_embeddings,A0PolarFourierNet")
    p.add_argument("--targets", default="full_C9,lamina_constrained_C6,bending_D6")
    p.add_argument("--max-epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seeds", default="20260624,20260625,20260626")
    p.add_argument("--resume", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_training(
        args.root,
        _split_csv(args.models),
        _split_csv(args.targets),
        args.max_epochs,
        args.patience,
        args.batch_size,
        [int(x) for x in parse_float_csv(args.seeds)],
        args.resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
