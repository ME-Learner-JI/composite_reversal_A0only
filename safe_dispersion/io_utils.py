"""Export helpers for SAFE GUI results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def save_mat(path: str | Path, result: dict, config: dict) -> None:
    try:
        from scipy.io import savemat
    except ModuleNotFoundError as exc:
        raise RuntimeError("scipy is required to save MATLAB .mat files.") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        path,
        {"result": to_matlab_safe(result), "config": to_matlab_safe(config)},
        do_compression=True,
        long_field_names=True,
    )


def save_csv(path: str | Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = displayed_result_rows(result)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else _csv_fields())
        writer.writeheader()
        writer.writerows(rows)


def displayed_result_rows(result: dict) -> list[dict[str, Any]]:
    rows = []
    for display in _iter_csv_results(result):
        freq_khz = np.asarray(display["frequency_vector_hz"], dtype=float).reshape(-1) / 1e3
        wave = np.asarray(display["wave_number_rad_per_m"])
        phase = np.asarray(display["phase_velocity_m_per_s"])
        group = np.asarray(display["group_velocity_m_per_s"])
        num_freq, num_modes = wave.shape
        labels = np.asarray(display.get("mode_labels", np.full(num_modes, "", dtype=object)), dtype=object)
        families = np.asarray(display.get("mode_families", np.full(num_modes, "", dtype=object)), dtype=object)
        point_labels = np.asarray(display.get("mode_point_labels", np.tile(labels, (num_freq, 1))), dtype=object)
        point_orders = np.asarray(display.get("mode_point_orders", np.full((num_freq, num_modes), np.nan)))
        backward = np.asarray(display.get("mode_backward_mask", np.zeros((num_freq, num_modes), dtype=bool)))
        for mode in range(num_modes):
            for freq in range(num_freq):
                rows.append(
                    {
                        "direction_deg": float(display.get("direction_deg", display.get("display_direction_deg", 0.0))),
                        "mode_id": mode + 1,
                        "mode_label": str(point_labels[freq, mode]) if point_labels.size else str(labels[mode]),
                        "mode_family": str(families[mode]) if mode < families.size else "",
                        "mode_order": point_orders[freq, mode] if point_orders.shape == wave.shape else np.nan,
                        "backward_branch": bool(backward[freq, mode]) if backward.shape == wave.shape else False,
                        "frequency_khz": float(freq_khz[freq]),
                        "wave_number_rad_per_m": _real_or_nan(wave[freq, mode]),
                        "phase_velocity_km_per_s": _real_or_nan(phase[freq, mode]) / 1e3,
                        "group_velocity_km_per_s": _real_or_nan(group[freq, mode]) / 1e3,
                    }
                )
    return rows


def _iter_csv_results(result: dict) -> list[dict]:
    directional = result.get("directional_results")
    if isinstance(directional, list) and len(directional) > 1:
        return directional
    return [result]


def _csv_fields() -> list[str]:
    return [
        "direction_deg",
        "mode_id",
        "mode_label",
        "mode_family",
        "mode_order",
        "backward_branch",
        "frequency_khz",
        "wave_number_rad_per_m",
        "phase_velocity_km_per_s",
        "group_velocity_km_per_s",
    ]


def _real_or_nan(value: complex) -> float:
    return float(np.real(value)) if np.isfinite(value) else float("nan")


def to_matlab_safe(value: Any):
    if value is None:
        return np.array([])
    if isinstance(value, dict):
        return {str(k): to_matlab_safe(v) for k, v in value.items() if _mat_can_store(k, v)}
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            return np.array([to_matlab_safe(item) for item in value], dtype=object)
        return np.array(value, dtype=object)
    if isinstance(value, tuple):
        return np.array(value, dtype=object)
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, complex, bool, np.ndarray)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _mat_can_store(key: Any, value: Any) -> bool:
    del key
    return not callable(value)
