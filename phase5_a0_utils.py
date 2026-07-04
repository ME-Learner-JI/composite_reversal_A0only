"""Utilities for phase5 A0-only CFRP inversion experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


STIFFNESS_ORDER = ("C11", "C12", "C13", "C22", "C23", "C33", "C44", "C55", "C66")
C6_ORDER = ("C11", "C12eq", "C22eq", "C23", "C44", "C55eq")
D6_ORDER = ("D11", "D12", "D22", "D16", "D26", "D66")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def parse_float_csv(value: str | Sequence[float]) -> tuple[float, ...]:
    if isinstance(value, str):
        return tuple(float(part.strip()) for part in value.split(",") if part.strip())
    return tuple(float(v) for v in value)


def expected_frequency_khz(start: float = 1.0, end: float = 200.0, step: float = 1.0) -> np.ndarray:
    return np.arange(float(start), float(end) + 0.5 * float(step), float(step), dtype=float)


def stiffness_vector_to_matrix_gpa(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    out = np.zeros((arr.shape[0], 6, 6), dtype=float)
    out[:, 0, 0] = arr[:, 0]
    out[:, 0, 1] = out[:, 1, 0] = arr[:, 1]
    out[:, 0, 2] = out[:, 2, 0] = arr[:, 2]
    out[:, 1, 1] = arr[:, 3]
    out[:, 1, 2] = out[:, 2, 1] = arr[:, 4]
    out[:, 2, 2] = arr[:, 5]
    out[:, 3, 3] = arr[:, 6]
    out[:, 4, 4] = arr[:, 7]
    out[:, 5, 5] = arr[:, 8]
    return out


def matrix_to_stiffness_vector_gpa(matrix: np.ndarray) -> np.ndarray:
    c = np.asarray(matrix, dtype=float)
    if c.ndim == 2:
        c = c.reshape(1, 6, 6)
    return np.column_stack([c[:, 0, 0], c[:, 0, 1], c[:, 0, 2], c[:, 1, 1], c[:, 1, 2], c[:, 2, 2], c[:, 3, 3], c[:, 4, 4], c[:, 5, 5]])


def total_thickness_m(stack: np.ndarray, layer_count: np.ndarray | Sequence[int]) -> np.ndarray:
    arr = np.asarray(stack, dtype=float)
    counts = np.asarray(layer_count, dtype=int).reshape(-1)
    out = np.zeros(arr.shape[0], dtype=float)
    for i, n in enumerate(counts):
        active = arr[i, : int(n), 0]
        out[i] = float(np.nansum(active)) * 1e-3
    return np.maximum(out, 1e-12)


def _safe_gradient(values: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    return np.gradient(values, x, axis=axis, edge_order=1)


def angular_fourier_coefficients(k_values: np.ndarray, directions_deg: Sequence[float]) -> np.ndarray:
    """Fit [a0, a2, b2, a4, b4] to each sample/frequency A0 angular curve."""

    k = np.asarray(k_values, dtype=float)
    if k.ndim != 4:
        raise ValueError("k_values must have shape [N, D, F, M].")
    if k.shape[3] != 1:
        k = k[..., :1]
    theta = np.deg2rad(np.asarray(directions_deg, dtype=float))
    basis = np.column_stack([np.ones_like(theta), np.cos(2 * theta), np.sin(2 * theta), np.cos(4 * theta), np.sin(4 * theta)])
    pinv = np.linalg.pinv(basis)
    values = k[:, :, :, 0]
    coeff = np.einsum("cd,ndf->nfc", pinv, values)
    return coeff.astype(float)


def angular_anisotropy_stats(k_values: np.ndarray, directions_deg: Sequence[float]) -> np.ndarray:
    """Summarize directional A0 anisotropy as [N, F, 5] statistics.

    Columns are range over theta, std over theta, k0-k90, k15-k75, and
    k30-k60. Missing requested direction pairs are returned as NaN columns.
    """

    k = np.asarray(k_values, dtype=float)
    if k.ndim != 4:
        raise ValueError("k_values must have shape [N, D, F, M].")
    values = k[..., 0]
    directions = np.asarray(directions_deg, dtype=float).reshape(-1)
    stats = np.full((values.shape[0], values.shape[2], 5), np.nan, dtype=float)
    stats[:, :, 0] = np.nanmax(values, axis=1) - np.nanmin(values, axis=1)
    stats[:, :, 1] = np.nanstd(values, axis=1)

    def find_dir(target: float) -> int | None:
        hits = np.where(np.isclose(directions, float(target), atol=1e-9, rtol=0.0))[0]
        return int(hits[0]) if hits.size else None

    for col, (left, right) in enumerate(((0.0, 90.0), (15.0, 75.0), (30.0, 60.0)), start=2):
        left_id = find_dir(left)
        right_id = find_dir(right)
        if left_id is not None and right_id is not None:
            stats[:, :, col] = values[:, left_id, :] - values[:, right_id, :]
    return stats.astype(float)


def compute_a0_features(
    frequency_khz: Sequence[float],
    directions_deg: Sequence[float],
    wave_number_rad_per_m: np.ndarray,
    valid_mask: np.ndarray,
    density_kg_m3: np.ndarray,
    stack: np.ndarray,
    layer_count: np.ndarray | Sequence[int],
    cg_clip: tuple[float, float] = (-20000.0, 20000.0),
) -> dict[str, np.ndarray]:
    """Compute A0-only raw and physics-inspired features.

    The input wave convention is [N, D, F, 1]. Frequencies are kHz, k is rad/m.
    """

    freq_khz = np.asarray(frequency_khz, dtype=float).reshape(-1)
    freq_hz = freq_khz * 1000.0
    omega = 2.0 * np.pi * freq_hz.reshape(1, 1, -1, 1)
    k = np.asarray(wave_number_rad_per_m, dtype=float)
    mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(k) & (np.abs(k) > 1e-12)
    clean = np.where(mask, k, np.nan)
    cp = omega / clean
    dk_df = _safe_gradient(np.where(np.isfinite(clean), clean, np.nanmean(clean, axis=2, keepdims=True)), freq_hz, axis=2)
    d2k_df2 = _safe_gradient(dk_df, freq_hz, axis=2)
    denom = np.where(np.abs(dk_df) > 1e-16, dk_df, np.nan)
    cg = np.clip(2.0 * np.pi / denom, cg_clip[0], cg_clip[1])
    direction_mean = np.nanmean(clean, axis=1, keepdims=True)
    direction_residual = clean - direction_mean
    coeff = angular_fourier_coefficients(np.where(np.isfinite(clean), clean, direction_mean), directions_deg)
    anisotropy = angular_anisotropy_stats(np.where(np.isfinite(clean), clean, direction_mean), directions_deg)
    rho = np.asarray(density_kg_m3, dtype=float).reshape(-1, 1, 1, 1)
    h = total_thickness_m(stack, layer_count).reshape(-1, 1, 1, 1)
    d_eff = rho * h * omega**2 / np.maximum(np.abs(clean) ** 4, 1e-24)
    outputs = {
        "k": clean,
        "cp": np.nan_to_num(cp, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "cg": np.nan_to_num(cg, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "dk_df": np.nan_to_num(dk_df, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "d2k_df2": np.nan_to_num(d2k_df2, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "direction_residual": np.nan_to_num(direction_residual, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "fourier_coefficients": coeff,
        "D_eff": np.nan_to_num(d_eff, nan=np.nan, posinf=np.nan, neginf=np.nan),
        "angular_anisotropy_stats": np.nan_to_num(anisotropy, nan=np.nan, posinf=np.nan, neginf=np.nan),
    }
    return outputs


def feature_quality_summary(features: Mapping[str, np.ndarray], valid_mask: np.ndarray) -> dict[str, Any]:
    mask = np.asarray(valid_mask, dtype=bool)
    summary: dict[str, Any] = {"valid_fraction": float(np.mean(mask))}
    for name, values in features.items():
        arr = np.asarray(values)
        summary[f"{name}_finite_fraction"] = float(np.mean(np.isfinite(arr)))
        finite = arr[np.isfinite(arr)]
        if finite.size:
            summary[f"{name}_min"] = float(np.min(finite))
            summary[f"{name}_mean"] = float(np.mean(finite))
            summary[f"{name}_max"] = float(np.max(finite))
    return summary


def lamina_constrained_c6(stiffness_gpa: np.ndarray) -> np.ndarray:
    c = np.asarray(stiffness_gpa, dtype=float)
    if c.ndim == 1:
        c = c.reshape(1, -1)
    return np.column_stack([c[:, 0], 0.5 * (c[:, 1] + c[:, 2]), 0.5 * (c[:, 3] + c[:, 5]), c[:, 4], c[:, 6], 0.5 * (c[:, 7] + c[:, 8])])


def _reduced_q_from_stiffness(cmat: np.ndarray) -> np.ndarray:
    c = np.asarray(cmat, dtype=float)
    idx_in = np.array([0, 1, 5])
    idx_out = np.array([2, 3, 4])
    cii = c[np.ix_(idx_in, idx_in)]
    cio = c[np.ix_(idx_in, idx_out)]
    coo = c[np.ix_(idx_out, idx_out)]
    coi = c[np.ix_(idx_out, idx_in)]
    try:
        return cii - cio @ np.linalg.pinv(coo) @ coi
    except np.linalg.LinAlgError:
        return cii


def transform_qbar(q: np.ndarray, angle_deg: float) -> np.ndarray:
    q11, q12, q22, q66 = float(q[0, 0]), float(q[0, 1]), float(q[1, 1]), float(q[2, 2])
    theta = np.deg2rad(float(angle_deg))
    m = np.cos(theta)
    n = np.sin(theta)
    m2, n2 = m * m, n * n
    m4, n4 = m2 * m2, n2 * n2
    qbar11 = q11 * m4 + 2 * (q12 + 2 * q66) * m2 * n2 + q22 * n4
    qbar22 = q11 * n4 + 2 * (q12 + 2 * q66) * m2 * n2 + q22 * m4
    qbar12 = (q11 + q22 - 4 * q66) * m2 * n2 + q12 * (m4 + n4)
    qbar16 = (q11 - q12 - 2 * q66) * m**3 * n - (q22 - q12 - 2 * q66) * m * n**3
    qbar26 = (q11 - q12 - 2 * q66) * m * n**3 - (q22 - q12 - 2 * q66) * m**3 * n
    qbar66 = (q11 + q22 - 2 * q12 - 2 * q66) * m2 * n2 + q66 * (m4 + n4)
    return np.array([[qbar11, qbar12, qbar16], [qbar12, qbar22, qbar26], [qbar16, qbar26, qbar66]], dtype=float)


def compute_abd_from_stiffness(cmat: np.ndarray, stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active = np.asarray(stack, dtype=float)
    active = active[np.isfinite(active[:, 0])]
    thickness = active[:, 0]
    angles = active[:, 1]
    h = float(np.sum(thickness))
    z_prev = -0.5 * h
    q = _reduced_q_from_stiffness(cmat)
    a = np.zeros((3, 3), dtype=float)
    b = np.zeros((3, 3), dtype=float)
    d = np.zeros((3, 3), dtype=float)
    for t, angle in zip(thickness, angles):
        z_next = z_prev + float(t)
        qbar = transform_qbar(q, float(angle))
        a += qbar * (z_next - z_prev)
        b += 0.5 * qbar * (z_next**2 - z_prev**2)
        d += (1.0 / 3.0) * qbar * (z_next**3 - z_prev**3)
        z_prev = z_next
    return a, b, d


def bending_d6_targets(stiffness_matrix_gpa: np.ndarray, stack: np.ndarray, layer_count: np.ndarray | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    mats = np.asarray(stiffness_matrix_gpa, dtype=float)
    if mats.ndim == 2:
        mats = mats.reshape(1, 6, 6)
    stacks = np.asarray(stack, dtype=float)
    counts = np.asarray(layer_count, dtype=int).reshape(-1)
    d6 = np.zeros((mats.shape[0], 6), dtype=float)
    bnorm = np.zeros(mats.shape[0], dtype=float)
    for i in range(mats.shape[0]):
        active = stacks[i, : int(counts[i])]
        a, b, d = compute_abd_from_stiffness(mats[i], active)
        d6[i] = [d[0, 0], d[0, 1], d[1, 1], d[0, 2], d[1, 2], d[2, 2]]
        h = max(float(np.nansum(active[:, 0])), 1e-12)
        bnorm[i] = float(np.linalg.norm(b, "fro") / (h * np.linalg.norm(a, "fro") + 1e-12))
    return d6, bnorm


def quality_summary(frequency_khz: np.ndarray, directions_deg: np.ndarray, wave: np.ndarray, valid_mask: np.ndarray) -> dict[str, Any]:
    mask = np.asarray(valid_mask, dtype=bool)
    w = np.asarray(wave, dtype=float)
    diff = np.diff(w[..., 0], axis=2)
    med = np.nanmedian(np.abs(diff), axis=2, keepdims=True)
    jump = np.abs(diff) / np.maximum(med, 1e-12)
    return {
        "wave_shape": list(w.shape),
        "frequency_start_khz": float(np.asarray(frequency_khz)[0]),
        "frequency_end_khz": float(np.asarray(frequency_khz)[-1]),
        "direction_count": int(len(directions_deg)),
        "valid_fraction_overall": float(np.mean(mask)),
        "valid_fraction_by_direction": [float(np.mean(mask[:, i])) for i in range(mask.shape[1])],
        "jump_ratio_gt20_fraction": float(np.mean(jump > 20.0)),
        "negative_wavenumber_count": int(np.sum(w < 0.0)),
        "non_finite_count": int(np.sum(~np.isfinite(w))),
    }
