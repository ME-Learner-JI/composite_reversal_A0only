"""Train phase5c fixed-single-layup A0-only baselines and physics losses."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from phase5_a0_models import create_phase5_model
from phase5_a0_utils import D6_ORDER, STIFFNESS_ORDER, write_csv, write_json
from run_phase5_A0_only_training import fit_ridge, metrics_row, r2_per_target, summarize_rows, train_torch_model


WEAK_PROBE_TARGETS = ("C12", "C13", "C22", "C23", "C33")
FEATURE_CONFIGS = (
    "raw_k",
    "k_cp_cg",
    "k_cp_cg_derivatives",
    "raw_fourier",
    "raw_fourier_D_eff",
    "raw_fourier_D_eff_anisotropy",
)


@dataclass
class Phase5CData:
    root: Path
    wave: np.ndarray
    valid_mask: np.ndarray
    features: dict[str, np.ndarray]
    fourier: np.ndarray
    targets: dict[str, np.ndarray]
    target_orders: dict[str, list[str]]
    splits: dict[str, dict[str, np.ndarray]]
    stack: np.ndarray
    layer_count: np.ndarray
    frequency_khz: np.ndarray
    directions_deg: np.ndarray


def _split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _parse_int_csv(value: str | Sequence[int]) -> list[int]:
    if isinstance(value, str):
        return [int(float(part.strip())) for part in value.split(",") if part.strip()]
    return [int(v) for v in value]


def _sanitize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)


def _load_splits(path: Path) -> dict[str, dict[str, np.ndarray]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: {part: np.asarray(indices, dtype=int) for part, indices in split.items()}
        for name, split in payload.items()
    }


def load_phase5c_data(root: str | Path) -> Phase5CData:
    base = Path(root)
    data_path = base / "data" / "single_layup_A0_D7_dataset.npz"
    feature_path = base / "features" / "single_layup_A0_features.npz"
    target_path = base / "targets" / "single_layup_targets.npz"
    split_path = base / "splits" / "single_layup_splits.json"
    for path in (data_path, feature_path, target_path, split_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing phase5c input file: {path}")

    with np.load(data_path, allow_pickle=True) as data_npz:
        wave = _sanitize(data_npz["wave_number_rad_per_m"])
        valid_mask = np.asarray(data_npz["valid_mask"], dtype=bool)
        stack = np.asarray(data_npz["stack"], dtype=np.float32)
        layer_count = np.asarray(data_npz["layer_count"], dtype=int)
        frequency = np.asarray(data_npz["frequency_khz"], dtype=float)
        directions = np.asarray(data_npz["directions_deg"], dtype=float)
    with np.load(feature_path, allow_pickle=True) as feat_npz:
        feature_names = ("k", "cp", "cg", "dk_df", "d2k_df2", "direction_residual", "D_eff", "angular_anisotropy_stats")
        features = {name: _sanitize(feat_npz[name]) for name in feature_names if name in feat_npz}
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
    return Phase5CData(base, wave, valid_mask, features, fourier, targets, target_orders, _load_splits(split_path), stack, layer_count, frequency, directions)


def _anisotropy_channels(data: Phase5CData) -> np.ndarray:
    aniso = data.features["angular_anisotropy_stats"]  # [N, F, 5]
    channels = np.transpose(aniso, (0, 2, 1))[:, :, None, :]
    return np.repeat(channels, data.wave.shape[1], axis=2)


def stack_feature_config(data: Phase5CData, config_name: str) -> tuple[np.ndarray, np.ndarray]:
    base_configs: dict[str, list[str]] = {
        "raw_k": ["k"],
        "k_cp_cg": ["k", "cp", "cg"],
        "k_cp_cg_derivatives": ["k", "cp", "cg", "dk_df", "d2k_df2"],
        "raw_fourier": ["k"],
        "raw_fourier_D_eff": ["k", "D_eff"],
        "raw_fourier_D_eff_anisotropy": ["k", "D_eff"],
    }
    names = base_configs.get(str(config_name), base_configs["raw_k"])
    channels = [data.features[name][..., 0] for name in names]
    x = np.stack(channels, axis=1).astype(np.float32)
    if str(config_name) == "raw_fourier_D_eff_anisotropy":
        x = np.concatenate([x, _anisotropy_channels(data).astype(np.float32)], axis=1)
    return x, data.fourier.astype(np.float32)


def _fit_normalizer(x: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = tuple(axis for axis in range(x.ndim) if axis != 1)
    mean = np.mean(x[idx], axis=axes, keepdims=True)
    std = np.std(x[idx], axis=axes, keepdims=True)
    return mean.astype(np.float32), np.maximum(std.astype(np.float32), 1e-6)


def _target_normalizer(y: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(y[idx], axis=0, keepdims=True)
    std = np.std(y[idx], axis=0, keepdims=True)
    return mean.astype(np.float32), np.maximum(std.astype(np.float32), 1e-6)


def c9_vector_to_torch_matrix(c9: torch.Tensor) -> torch.Tensor:
    vec = c9.float()
    matrix = torch.zeros(vec.shape[0], 6, 6, dtype=vec.dtype, device=vec.device)
    matrix[:, 0, 0] = vec[:, 0]
    matrix[:, 0, 1] = matrix[:, 1, 0] = vec[:, 1]
    matrix[:, 0, 2] = matrix[:, 2, 0] = vec[:, 2]
    matrix[:, 1, 1] = vec[:, 3]
    matrix[:, 1, 2] = matrix[:, 2, 1] = vec[:, 4]
    matrix[:, 2, 2] = vec[:, 5]
    matrix[:, 3, 3] = vec[:, 6]
    matrix[:, 4, 4] = vec[:, 7]
    matrix[:, 5, 5] = vec[:, 8]
    return matrix


def _torch_reduced_q(cmat: torch.Tensor) -> torch.Tensor:
    idx_in = torch.tensor([0, 1, 5], dtype=torch.long, device=cmat.device)
    idx_out = torch.tensor([2, 3, 4], dtype=torch.long, device=cmat.device)
    cii = cmat.index_select(1, idx_in).index_select(2, idx_in)
    cio = cmat.index_select(1, idx_in).index_select(2, idx_out)
    coo = cmat.index_select(1, idx_out).index_select(2, idx_out)
    coi = cmat.index_select(1, idx_out).index_select(2, idx_in)
    return cii - cio @ torch.linalg.pinv(coo) @ coi


def _torch_transform_qbar(q: torch.Tensor, angle_deg: torch.Tensor) -> torch.Tensor:
    theta = torch.deg2rad(angle_deg.to(dtype=q.dtype, device=q.device))
    m = torch.cos(theta)
    n = torch.sin(theta)
    m2, n2 = m * m, n * n
    m3, n3 = m2 * m, n2 * n
    m4, n4 = m2 * m2, n2 * n2
    q11, q12, q22, q66 = q[:, 0, 0], q[:, 0, 1], q[:, 1, 1], q[:, 2, 2]
    qbar = torch.zeros(q.shape[0], 3, 3, dtype=q.dtype, device=q.device)
    qbar[:, 0, 0] = q11 * m4 + 2.0 * (q12 + 2.0 * q66) * m2 * n2 + q22 * n4
    qbar[:, 1, 1] = q11 * n4 + 2.0 * (q12 + 2.0 * q66) * m2 * n2 + q22 * m4
    qbar[:, 0, 1] = qbar[:, 1, 0] = (q11 + q22 - 4.0 * q66) * m2 * n2 + q12 * (m4 + n4)
    qbar[:, 0, 2] = qbar[:, 2, 0] = (q11 - q12 - 2.0 * q66) * m3 * n - (q22 - q12 - 2.0 * q66) * m * n3
    qbar[:, 1, 2] = qbar[:, 2, 1] = (q11 - q12 - 2.0 * q66) * m * n3 - (q22 - q12 - 2.0 * q66) * m3 * n
    qbar[:, 2, 2] = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * m2 * n2 + q66 * (m4 + n4)
    return qbar


def torch_bending_d6_from_c9(c9: torch.Tensor, stack: torch.Tensor) -> torch.Tensor:
    cmat = c9_vector_to_torch_matrix(c9)
    q = _torch_reduced_q(cmat)
    active = stack.to(dtype=c9.dtype, device=c9.device)
    thickness = active[:, 0]
    angles = active[:, 1]
    h = torch.sum(thickness)
    z_prev = -0.5 * h
    d = torch.zeros(c9.shape[0], 3, 3, dtype=c9.dtype, device=c9.device)
    for ply_id in range(active.shape[0]):
        t = thickness[ply_id]
        z_next = z_prev + t
        qbar = _torch_transform_qbar(q, angles[ply_id])
        d = d + (1.0 / 3.0) * qbar * (z_next**3 - z_prev**3)
        z_prev = z_next
    return torch.stack([d[:, 0, 0], d[:, 0, 1], d[:, 1, 1], d[:, 0, 2], d[:, 1, 2], d[:, 2, 2]], dim=1)


def spd_penalty_from_c9(c9: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    eig = torch.linalg.eigvalsh(c9_vector_to_torch_matrix(c9))
    return torch.relu(float(eps) - eig).pow(2).mean()


def phase5c_physics_loss(
    pred_c9_gpa: torch.Tensor,
    true_c9_gpa: torch.Tensor,
    true_d6: torch.Tensor,
    stack: torch.Tensor,
    lambda_d: float = 0.1,
    lambda_spd: float = 0.01,
    lambda_lamina_prior: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred = pred_c9_gpa.float()
    true = true_c9_gpa.float()
    c_scale = torch.mean(torch.abs(true), dim=0, keepdim=True).clamp_min(1e-6)
    c9_loss = nn.functional.smooth_l1_loss(pred / c_scale, true / c_scale)
    d_pred = torch_bending_d6_from_c9(pred, stack)
    d_true = true_d6.to(dtype=pred.dtype, device=pred.device)
    d_scale = torch.mean(torch.abs(d_true), dim=0, keepdim=True).clamp_min(1e-6)
    d_loss = nn.functional.smooth_l1_loss(d_pred / d_scale, d_true / d_scale)
    spd = spd_penalty_from_c9(pred)
    lamina_prior = torch.mean(torch.abs(pred[:, 1] - pred[:, 2]) / c_scale[:, 1]) + torch.mean(torch.abs(pred[:, 7] - pred[:, 8]) / c_scale[:, 7])
    loss = c9_loss + float(lambda_d) * d_loss + float(lambda_spd) * spd + float(lambda_lamina_prior) * lamina_prior
    return loss, {"c9_loss": c9_loss.detach(), "d_loss": d_loss.detach(), "spd_penalty": spd.detach(), "lamina_prior": lamina_prior.detach()}


def train_physics_model(
    x: np.ndarray,
    fourier: np.ndarray,
    c9: np.ndarray,
    d6: np.ndarray,
    split: Mapping[str, np.ndarray],
    stack: np.ndarray,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lambda_d: float,
    lambda_spd: float,
    lambda_lamina_prior: float,
    lr: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_mean, x_std = _fit_normalizer(x, split["train"])
    fourier_mean = np.mean(fourier[split["train"]], axis=(0, 1), keepdims=True)
    fourier_std = np.maximum(np.std(fourier[split["train"]], axis=(0, 1), keepdims=True), 1e-6)
    y_mean, y_std = _target_normalizer(c9, split["train"])

    x_norm = (x - x_mean) / x_std
    fourier_norm = (fourier - fourier_mean) / fourier_std
    y_norm = (c9 - y_mean) / y_std
    train_ds = TensorDataset(
        torch.tensor(x_norm[split["train"]], dtype=torch.float32),
        torch.tensor(fourier_norm[split["train"]], dtype=torch.float32),
        torch.tensor(y_norm[split["train"]], dtype=torch.float32),
        torch.tensor(c9[split["train"]], dtype=torch.float32),
        torch.tensor(d6[split["train"]], dtype=torch.float32),
    )
    val_x = torch.tensor(x_norm[split["val"]], dtype=torch.float32, device=device)
    val_f = torch.tensor(fourier_norm[split["val"]], dtype=torch.float32, device=device)
    val_c = torch.tensor(c9[split["val"]], dtype=torch.float32, device=device)
    val_d = torch.tensor(d6[split["val"]], dtype=torch.float32, device=device)
    test_x = torch.tensor(x_norm[split["test"]], dtype=torch.float32, device=device)
    test_f = torch.tensor(fourier_norm[split["test"]], dtype=torch.float32, device=device)
    mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(y_std, dtype=torch.float32, device=device)
    stack_t = torch.tensor(np.asarray(stack, dtype=np.float32), dtype=torch.float32, device=device)

    model = create_phase5_model("A0PolarFourierNet", x.shape[1], 9, x.shape[2], x.shape[3]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True)
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        for xb, fb, _, cb, db in loader:
            xb, fb, cb, db = xb.to(device), fb.to(device), cb.to(device), db.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_c = model(xb, fb) * std_t + mean_t
            loss, _ = phase5c_physics_loss(pred_c, cb, db, stack_t, lambda_d, lambda_spd, lambda_lamina_prior)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(val_x, val_f) * std_t + mean_t
            val_loss, _ = phase5c_physics_loss(val_pred, val_c, val_d, stack_t, lambda_d, lambda_spd, lambda_lamina_prior)
            val_value = float(val_loss.detach().cpu())
        if val_value < best_val - 1e-5:
            best_val = val_value
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= int(patience):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = (model(test_x, test_f) * std_t + mean_t).detach().cpu().numpy()
    return pred.astype(np.float32), {"epochs_ran": int(epoch), "best_val_epoch": int(best_epoch), "best_val_loss": float(best_val), "device": str(device)}


def _selected_splits(data: Phase5CData) -> dict[str, dict[str, np.ndarray]]:
    return {name: split for name, split in data.splits.items() if name in {"random_70_15_15", "stiffness_grouped_70_15_15", "stiffness_extreme_ood"}}


def run_standard_training(
    data: Phase5CData,
    models: Sequence[str],
    targets: Sequence[str],
    max_epochs: int,
    patience: int,
    batch_size: int,
    seeds: Sequence[int],
    resume: bool = False,
) -> list[dict[str, Any]]:
    out_dir = data.root / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "model_results.csv"
    summary_path = out_dir / "model_summary.csv"
    if resume and result_path.exists() and summary_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for target_name in targets:
        y = data.targets[target_name]
        order = data.target_orders[target_name]
        for feature_name in FEATURE_CONFIGS:
            x, fourier = stack_feature_config(data, feature_name)
            for split_name, split in _selected_splits(data).items():
                for model_name in models:
                    for seed in seeds:
                        started = time.time()
                        print(f"[phase5c train] {target_name} | {feature_name} | {split_name} | {model_name} | seed={seed}", flush=True)
                        if str(model_name).lower() == "ridge":
                            pred = fit_ridge(x, y, split)
                            info: dict[str, Any] = {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
                        else:
                            pred, info = train_torch_model(str(model_name), x, fourier, y, split, int(seed), int(max_epochs), int(patience), int(batch_size))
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
    return rows


def run_physics_constraints(
    data: Phase5CData,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seeds: Sequence[int],
    resume: bool = False,
) -> list[dict[str, Any]]:
    out_dir = data.root / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "physics_constraint_results.csv"
    if resume and path.exists():
        return []
    rows: list[dict[str, Any]] = []
    c9 = data.targets["full_C9"]
    d6 = data.targets["bending_D6"]
    order = data.target_orders["full_C9"]
    stack = data.stack[0, : int(data.layer_count[0])]
    for feature_name in ("k_cp_cg_derivatives", "raw_fourier_D_eff_anisotropy"):
        x, fourier = stack_feature_config(data, feature_name)
        for split_name, split in _selected_splits(data).items():
            for lambda_d in (0.1, 0.3):
                for lambda_lamina in (0.0, 0.01):
                    for seed in seeds:
                        started = time.time()
                        print(f"[phase5c physics] {feature_name} | {split_name} | lambda_D={lambda_d} | prior={lambda_lamina} | seed={seed}", flush=True)
                        pred, info = train_physics_model(
                            x,
                            fourier,
                            c9,
                            d6,
                            split,
                            stack,
                            int(seed),
                            int(max_epochs),
                            int(patience),
                            int(batch_size),
                            float(lambda_d),
                            0.01,
                            float(lambda_lamina),
                        )
                        row = {
                            "target": "full_C9",
                            "model": "A0PolarFourierNet_physics",
                            "input_config": feature_name,
                            "split": split_name,
                            "seed": int(seed),
                            "lambda_D": float(lambda_d),
                            "lambda_SPD": 0.01,
                            "lambda_lamina_prior": float(lambda_lamina),
                            "train_time_sec": float(time.time() - started),
                            **info,
                            **metrics_row(c9[split["test"]], pred, order),
                        }
                        rows.append(row)
                        write_csv(path, rows)
    return rows


def run_single_target_probes(
    data: Phase5CData,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seeds: Sequence[int],
    resume: bool = False,
) -> list[dict[str, Any]]:
    out_dir = data.root / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "single_target_probe_results.csv"
    if resume and path.exists():
        return []
    rows: list[dict[str, Any]] = []
    c9 = data.targets["full_C9"]
    order = data.target_orders["full_C9"]
    for target_name in WEAK_PROBE_TARGETS:
        target_id = order.index(target_name)
        y = c9[:, [target_id]]
        for feature_name in ("k_cp_cg_derivatives", "raw_fourier_D_eff_anisotropy"):
            x, fourier = stack_feature_config(data, feature_name)
            for split_name, split in _selected_splits(data).items():
                for model_name in ("ridge", "A0PolarFourierNet"):
                    for seed in seeds:
                        started = time.time()
                        print(f"[phase5c probe] {target_name} | {feature_name} | {split_name} | {model_name} | seed={seed}", flush=True)
                        if model_name == "ridge":
                            pred = fit_ridge(x, y, split)
                            info: dict[str, Any] = {"epochs_ran": 0, "best_val_epoch": 0, "device": "cpu"}
                        else:
                            pred, info = train_torch_model(model_name, x, fourier, y, split, int(seed), int(max_epochs), int(patience), int(batch_size))
                        r2 = r2_per_target(y[split["test"]], pred)
                        row = {
                            "target": target_name,
                            "model": model_name,
                            "input_config": feature_name,
                            "split": split_name,
                            "seed": int(seed),
                            "macro_r2": float(np.mean(r2)),
                            f"{target_name}_r2": float(r2[0]),
                            "mae": float(np.mean(np.abs(y[split["test"]] - pred))),
                            "train_time_sec": float(time.time() - started),
                            **info,
                        }
                        rows.append(row)
                        write_csv(path, rows)
    return rows


def run_training(
    root: str | Path,
    models: Sequence[str],
    targets: Sequence[str],
    max_epochs: int,
    patience: int,
    batch_size: int,
    seeds: Sequence[int],
    resume: bool = False,
    run_physics: bool = True,
    run_probes: bool = True,
) -> dict[str, Any]:
    data = load_phase5c_data(root)
    standard_rows = run_standard_training(data, models, targets, max_epochs, patience, batch_size, seeds, resume=resume)
    physics_rows = run_physics_constraints(data, max_epochs, patience, batch_size, seeds, resume=resume) if run_physics and "full_C9" in data.targets else []
    probe_rows = run_single_target_probes(data, max_epochs, patience, batch_size, seeds, resume=resume) if run_probes else []
    write_json(
        data.root / "training" / "phase5c_training_config.json",
        {
            "models": list(models),
            "targets": list(targets),
            "seeds": list(seeds),
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "physics_constraints": bool(run_physics),
            "single_target_probes": bool(run_probes),
        },
    )
    return {
        "results": str(data.root / "training" / "model_results.csv"),
        "summary": str(data.root / "training" / "model_summary.csv"),
        "physics": str(data.root / "training" / "physics_constraint_results.csv"),
        "single_target_probes": str(data.root / "training" / "single_target_probe_results.csv"),
        "standard_rows": len(standard_rows),
        "physics_rows": len(physics_rows),
        "probe_rows": len(probe_rows),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--models", default="ridge,M2_A0_CNN_embeddings,A0PolarFourierNet")
    parser.add_argument("--targets", default="full_C9,lamina_constrained_C6,bending_D6")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", default="20260624,20260625,20260626")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-physics", action="store_true")
    parser.add_argument("--skip-single-target-probes", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_training(
        root=args.root,
        models=_split_csv(args.models),
        targets=_split_csv(args.targets),
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        seeds=_parse_int_csv(args.seeds),
        resume=args.resume,
        run_physics=not bool(args.skip_physics),
        run_probes=not bool(args.skip_single_target_probes),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
