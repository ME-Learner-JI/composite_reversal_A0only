"""Utilities for phase5d A0 single-layup C9 validation."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


VALIDATION_OUT_DIR = "outputs/phase5d_single_layup_A0_C9_validation"
VALIDATION_SPLIT_NAME = "stiffness_stratified_interpolation_70_15_15"


def sanitize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)


def anisotropy_channels(features: Mapping[str, np.ndarray], direction_count: int = 7) -> np.ndarray:
    aniso = sanitize(np.asarray(features["angular_anisotropy_stats"], dtype=np.float32))
    channels = np.transpose(aniso, (0, 2, 1))[:, :, None, :]
    return np.repeat(channels, int(direction_count), axis=2)


def phase5d_feature_stack(features: Mapping[str, np.ndarray], fourier: np.ndarray, config_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Build [N,C,D,F] model features without reading targets.

    D_eff is accepted only as a precomputed feature. This helper never touches
    C9, stiffness matrices, engineering constants, ABD, or bending_D6.
    """

    name = str(config_name)
    direction_count = int(np.asarray(features["k"]).shape[1])
    base = {
        "raw_k": ["k"],
        "raw_fourier_no_D_eff": ["k"],
        "D_eff_only": ["D_eff"],
        "raw_fourier_D_eff": ["k", "D_eff"],
        "raw_fourier_anisotropy": ["k"],
        "raw_fourier_D_eff_anisotropy": ["k", "D_eff"],
        "k_cp_cg_derivatives": ["k", "cp", "cg", "dk_df", "d2k_df2"],
        "combined_all": ["k", "cp", "cg", "dk_df", "d2k_df2", "D_eff"],
    }
    if name == "anisotropy_only":
        x = anisotropy_channels(features, direction_count)
    else:
        keys = base.get(name)
        if keys is None:
            raise KeyError(f"Unknown phase5d feature config: {config_name}")
        x = np.stack([sanitize(features[key])[..., 0] for key in keys], axis=1)
        if name in {"raw_fourier_anisotropy", "raw_fourier_D_eff_anisotropy", "combined_all"}:
            x = np.concatenate([x, anisotropy_channels(features, direction_count)], axis=1)
    return x.astype(np.float32), sanitize(np.asarray(fourier, dtype=np.float32))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y - p) ** 2, axis=0)
    ss_tot = np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def train_test_linear_r2(x: np.ndarray, y: np.ndarray, seed: int = 20260624, alpha: float = 1e-6) -> float:
    rng = np.random.default_rng(int(seed))
    n = int(np.asarray(x).shape[0])
    idx = np.arange(n)
    rng.shuffle(idx)
    train_count = max(2, int(round(0.7 * n)))
    train = idx[:train_count]
    test = idx[train_count:]
    if test.size == 0:
        test = train
    xf = np.asarray(x, dtype=float).reshape(n, -1)
    yf = np.asarray(y, dtype=float).reshape(n, -1)
    xm = np.mean(xf[train], axis=0, keepdims=True)
    xs = np.maximum(np.std(xf[train], axis=0, keepdims=True), 1e-9)
    ym = np.mean(yf[train], axis=0, keepdims=True)
    ys = np.maximum(np.std(yf[train], axis=0, keepdims=True), 1e-9)
    xt = (xf[train] - xm) / xs
    yt = (yf[train] - ym) / ys
    kernel = xt @ xt.T
    dual = np.linalg.solve(kernel + float(alpha) * np.eye(kernel.shape[0]), yt)
    pred = ((xf[test] - xm) / xs) @ xt.T @ dual * ys + ym
    return float(np.mean(r2_score_np(yf[test], pred)))


def permutation_r2_diagnostics(x: np.ndarray, y: np.ndarray, seed: int = 20260624) -> dict[str, float]:
    rng = np.random.default_rng(int(seed))
    baseline = train_test_linear_r2(x, y, seed=seed)
    y_perm = np.asarray(y).copy()
    rng.shuffle(y_perm, axis=0)
    x_perm = np.asarray(x).copy()
    rng.shuffle(x_perm, axis=0)
    if np.asarray(x).ndim >= 3:
        freq_perm = np.asarray(x).copy()
        perm = rng.permutation(freq_perm.shape[-1])
        freq_perm = freq_perm[..., perm]
    else:
        freq_perm = x_perm
    return {
        "baseline_r2": float(baseline),
        "target_permutation_r2": float(train_test_linear_r2(x, y_perm, seed=seed + 1)),
        "wave_permutation_r2": float(train_test_linear_r2(x_perm, y, seed=seed + 2)),
        "frequency_shuffle_r2": float(train_test_linear_r2(freq_perm, y, seed=seed + 3)),
    }


def standardized_auxiliary_residual(pred: np.ndarray, true: np.ndarray, train_true: np.ndarray) -> np.ndarray:
    scale = np.maximum(np.std(np.asarray(train_true, dtype=float), axis=0, keepdims=True), 1e-9)
    return (np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)) / scale


def c9_combination_targets(c9: np.ndarray) -> tuple[np.ndarray, list[str]]:
    arr = np.asarray(c9, dtype=float)
    return (
        np.column_stack([arr[:, 1] + arr[:, 2], arr[:, 1] - arr[:, 2], arr[:, 4] + arr[:, 5], arr[:, 4] - arr[:, 5]]).astype(np.float32),
        ["C12_plus_C13", "C12_minus_C13", "C23_plus_C33", "C23_minus_C33"],
    )
