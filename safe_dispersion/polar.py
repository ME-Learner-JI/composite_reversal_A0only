"""Directivity data builder for polar plots."""

from __future__ import annotations

import numpy as np


def build_polar_data(
    directional_results: list[dict],
    direction_scan_deg: np.ndarray,
    polar_frequency_khz: float,
    polar_mode_ids=None,
    use_abs_group_velocity: bool = True,
    polar_symmetry: str = "periodic",
) -> dict:
    polar_symmetry = normalize_polar_symmetry(polar_symmetry)
    direction_scan_deg = np.asarray(direction_scan_deg, dtype=float).reshape(-1)
    max_modes = 0
    for result in directional_results:
        wave = result.get("wave_number_rad_per_m")
        if wave is not None:
            max_modes = max(max_modes, np.asarray(wave).shape[1])

    phase_q = np.full((len(directional_results), max_modes), np.nan)
    group_q = np.full((len(directional_results), max_modes), np.nan)
    wave_q = np.full((len(directional_results), max_modes), np.nan)
    frequency_used = np.full(len(directional_results), np.nan)

    for direction_id, result in enumerate(directional_results):
        freq = np.asarray(result.get("frequency_vector_hz", []), dtype=float).reshape(-1)
        if freq.size == 0:
            continue
        freq_id = int(np.argmin(np.abs(freq / 1e3 - polar_frequency_khz)))
        frequency_used[direction_id] = freq[freq_id] / 1e3
        wave = np.asarray(result["wave_number_rad_per_m"])
        phase = np.asarray(result["phase_velocity_m_per_s"])
        group = np.asarray(result["group_velocity_m_per_s"])
        modes = wave.shape[1]
        wave_row = np.real(wave[freq_id, :modes])
        phase_row = np.real(phase[freq_id, :modes]) / 1e3
        group_row = np.real(group[freq_id, :modes]) / 1e3
        wave_row[(~np.isfinite(wave_row)) | (wave_row <= 0)] = np.nan
        phase_row[(~np.isfinite(phase_row)) | (phase_row <= 0)] = np.nan
        group_row[~np.isfinite(group_row)] = np.nan
        if use_abs_group_velocity:
            group_row = np.abs(group_row)
        wave_q[direction_id, :modes] = wave_row
        phase_q[direction_id, :modes] = phase_row
        group_q[direction_id, :modes] = group_row

    wave_q, phase_q, group_q = align_polar_modes_by_angle(direction_scan_deg, wave_q, phase_q, group_q)
    with np.errstate(divide="ignore", invalid="ignore"):
        slowness_q = 1.0 / phase_q

    if polar_mode_ids is None or len(polar_mode_ids) == 0:
        mode_ids = np.where(np.any(np.isfinite(phase_q), axis=0))[0] + 1
        mode_ids = sort_modes_for_polar_plot(mode_ids, direction_scan_deg, phase_q)
    else:
        mode_ids = np.asarray(polar_mode_ids, dtype=int).reshape(-1)
        mode_ids = mode_ids[(mode_ids >= 1) & (mode_ids <= max_modes)]
    selected = mode_ids - 1
    full_angle = np.arange(0.0, 361.0, 1.0)

    if polar_symmetry == "quadrant":
        folded = fold_quadrant_angle(full_angle)
        wave_full = mirror_values(direction_scan_deg, wave_q[:, selected], folded)
        phase_full = mirror_values(direction_scan_deg, phase_q[:, selected], folded)
        group_radial = mirror_values(direction_scan_deg, group_q[:, selected], folded)
        slowness_full = mirror_values(direction_scan_deg, slowness_q[:, selected], folded)
    elif polar_symmetry == "central":
        folded = fold_central_angle(full_angle)
        wave_full = mirror_values(direction_scan_deg, wave_q[:, selected], folded)
        phase_full = mirror_values(direction_scan_deg, phase_q[:, selected], folded)
        group_radial = mirror_values(direction_scan_deg, group_q[:, selected], folded)
        slowness_full = mirror_values(direction_scan_deg, slowness_q[:, selected], folded)
    else:
        folded = np.array([])
        wave_full = interpolate_periodic(direction_scan_deg, wave_q[:, selected], full_angle)
        phase_full = interpolate_periodic(direction_scan_deg, phase_q[:, selected], full_angle)
        group_radial = interpolate_periodic(direction_scan_deg, group_q[:, selected], full_angle)
        slowness_full = interpolate_periodic(direction_scan_deg, slowness_q[:, selected], full_angle)

    group_full, group_angle = apply_angular_group_correction(full_angle, wave_full, group_radial)
    return {
        "requested_frequency_khz": float(polar_frequency_khz),
        "frequency_used_khz": frequency_used,
        "polar_symmetry": polar_symmetry,
        "direction_angle_deg": direction_scan_deg,
        "quadrant_angle_deg": direction_scan_deg,
        "full_angle_deg": full_angle,
        "folded_angle_deg": folded,
        "mode_ids": mode_ids,
        "wave_number_rad_per_m": wave_full,
        "phase_velocity_km_per_s": phase_full,
        "group_velocity_km_per_s": group_full,
        "group_angle_deg": group_angle,
        "slowness_s_per_km": slowness_full,
    }


def normalize_polar_symmetry(value: str) -> str:
    value = str(value or "periodic").lower()
    if value not in ("periodic", "central", "quadrant"):
        raise ValueError("polarSymmetry must be 'periodic', 'central', or 'quadrant'.")
    return value


def interpolate_periodic(scan_deg: np.ndarray, values: np.ndarray, full_angle: np.ndarray) -> np.ndarray:
    scan = np.mod(scan_deg.reshape(-1), 360.0)
    order = np.argsort(scan)
    scan = scan[order]
    values = values[order, :]
    scan, unique_idx = np.unique(scan, return_index=True)
    values = values[unique_idx, :]
    query = np.mod(full_angle.reshape(-1), 360.0)
    out = np.full((query.size, values.shape[1]), np.nan)
    for mode in range(values.shape[1]):
        column = values[:, mode]
        valid = np.isfinite(column)
        if np.sum(valid) >= 2:
            angle_valid = scan[valid]
            value_valid = column[valid]
            order = np.argsort(angle_valid)
            angle_valid = angle_valid[order]
            value_valid = value_valid[order]
            angle_ext = np.r_[angle_valid, angle_valid[0] + 360.0]
            value_ext = np.r_[value_valid, value_valid[0]]
            query_ext = query.copy()
            query_ext[query_ext < angle_valid[0]] += 360.0
            out[:, mode] = interp1(angle_ext, value_ext, query_ext)
        elif np.sum(valid) == 1:
            out[:, mode] = column[np.where(valid)[0][0]]
    return out


def mirror_values(scan_deg: np.ndarray, values: np.ndarray, folded_angle: np.ndarray) -> np.ndarray:
    scan = scan_deg.reshape(-1)
    scan, unique_idx = np.unique(scan, return_index=True)
    values = values[unique_idx, :]
    out = np.full((folded_angle.size, values.shape[1]), np.nan)
    for mode in range(values.shape[1]):
        column = values[:, mode]
        valid = np.isfinite(column)
        if np.sum(valid) >= 2:
            out[:, mode] = interp1(scan[valid], column[valid], folded_angle.reshape(-1))
        elif np.sum(valid) == 1:
            out[:, mode] = column[np.where(valid)[0][0]]
    return out


def interp1(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    try:
        from scipy.interpolate import PchipInterpolator

        if len(x) >= 3:
            return np.asarray(PchipInterpolator(x, y, extrapolate=True)(query), dtype=float)
    except Exception:
        pass
    return np.interp(query, x, y, left=y[0], right=y[-1])


def sort_modes_for_polar_plot(mode_ids: np.ndarray, direction_scan_deg: np.ndarray, phase_q: np.ndarray) -> np.ndarray:
    if mode_ids.size == 0:
        return mode_ids
    reference = int(np.argmin(np.abs(direction_scan_deg.reshape(-1))))
    values = phase_q[reference, mode_ids - 1]
    order = np.argsort(np.where(np.isfinite(values), values, -np.inf))[::-1]
    return mode_ids[order]


def align_polar_modes_by_angle(direction_scan_deg: np.ndarray, wave_in: np.ndarray, phase_in: np.ndarray, group_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del direction_scan_deg
    num_direction, num_mode = phase_in.shape
    wave_out = np.full_like(wave_in, np.nan)
    phase_out = np.full_like(phase_in, np.nan)
    group_out = np.full_like(group_in, np.nan)
    if num_direction == 0 or num_mode == 0:
        return wave_out, phase_out, group_out
    first_candidates = np.where(np.any(np.isfinite(phase_in), axis=1))[0]
    if first_candidates.size == 0:
        return wave_out, phase_out, group_out
    first = int(first_candidates[0])
    wave_out[first, :] = wave_in[first, :]
    phase_out[first, :] = phase_in[first, :]
    group_out[first, :] = group_in[first, :]
    for direction_id in range(first + 1, num_direction):
        candidates = np.where(np.isfinite(phase_in[direction_id, :]))[0]
        if candidates.size == 0:
            continue
        reference_phase = np.full(num_mode, np.nan)
        reference_wave = np.full(num_mode, np.nan)
        for mode in range(num_mode):
            prev = np.where(np.isfinite(phase_out[:direction_id, mode]))[0]
            if prev.size:
                reference_phase[mode] = phase_out[prev[-1], mode]
                reference_wave[mode] = wave_out[prev[-1], mode]
        active = np.where(np.isfinite(reference_phase))[0]
        assigned_candidate = np.zeros(candidates.size, dtype=bool)
        assigned_output = np.zeros(num_mode, dtype=bool)
        if active.size:
            cost = np.full((active.size, candidates.size), np.inf)
            for i, mode in enumerate(active):
                for j, source in enumerate(candidates):
                    cost[i, j] = log_ratio_cost(phase_in[direction_id, source], reference_phase[mode])
                    cost[i, j] += 0.35 * log_ratio_cost(wave_in[direction_id, source], reference_wave[mode])
            for row, col in greedy_assign(cost, 0.65):
                target = active[row]
                source = candidates[col]
                wave_out[direction_id, target] = wave_in[direction_id, source]
                phase_out[direction_id, target] = phase_in[direction_id, source]
                group_out[direction_id, target] = group_in[direction_id, source]
                assigned_candidate[col] = True
                assigned_output[target] = True
        remaining = candidates[~assigned_candidate]
        empty = np.where(~assigned_output & ~np.any(np.isfinite(phase_out[:direction_id, :]), axis=0))[0]
        for source, target in zip(remaining, empty):
            wave_out[direction_id, target] = wave_in[direction_id, source]
            phase_out[direction_id, target] = phase_in[direction_id, source]
            group_out[direction_id, target] = group_in[direction_id, source]
    for direction_id in range(first - 1, -1, -1):
        wave_out[direction_id, :] = wave_in[direction_id, :]
        phase_out[direction_id, :] = phase_in[direction_id, :]
        group_out[direction_id, :] = group_in[direction_id, :]
    return wave_out, phase_out, group_out


def log_ratio_cost(value: float, reference: float) -> float:
    if not np.isfinite(value) or not np.isfinite(reference) or value <= 0 or reference <= 0:
        return np.inf
    return float(abs(np.log(value / reference)))


def greedy_assign(cost_matrix: np.ndarray, max_cost: float) -> list[tuple[int, int]]:
    cost = np.array(cost_matrix, copy=True)
    pairs: list[tuple[int, int]] = []
    while cost.size:
        flat = int(np.nanargmin(cost))
        best = cost.reshape(-1)[flat]
        if not np.isfinite(best) or best > max_cost:
            break
        row, col = np.unravel_index(flat, cost.shape)
        pairs.append((int(row), int(col)))
        cost[row, :] = np.inf
        cost[:, col] = np.inf
    return pairs


def apply_angular_group_correction(full_angle: np.ndarray, wave_full: np.ndarray, group_radial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(full_angle.reshape(-1))
    group_full = np.full_like(group_radial, np.nan)
    group_angle = np.tile(full_angle.reshape(-1, 1), (1, group_radial.shape[1]))
    for mode in range(wave_full.shape[1]):
        k_values = wave_full[:, mode]
        radial = group_radial[:, mode]
        valid = np.isfinite(k_values) & np.isfinite(radial) & (k_values > 0)
        if np.sum(valid) < 3:
            group_full[valid, mode] = radial[valid]
            continue
        k_filled = fill_missing(k_values)
        dk_dtheta = np.gradient(k_filled, theta)
        quotient = dk_dtheta / k_filled
        quotient[~np.isfinite(quotient)] = 0.0
        group_full[:, mode] = radial * np.sqrt(1.0 + quotient**2)
        group_angle[:, mode] = np.mod(np.rad2deg(theta + np.arctan(-quotient)), 360.0)
    return group_full, group_angle


def fill_missing(values: np.ndarray) -> np.ndarray:
    x = np.arange(values.size)
    valid = np.isfinite(values)
    if np.sum(valid) == 0:
        return np.zeros_like(values)
    if np.sum(valid) == 1:
        return np.full_like(values, values[valid][0])
    return np.interp(x, x[valid], values[valid])


def fold_quadrant_angle(angle: np.ndarray) -> np.ndarray:
    folded = np.mod(angle, 360.0)
    high = folded > 180.0
    folded[high] = 360.0 - folded[high]
    second = folded > 90.0
    folded[second] = 180.0 - folded[second]
    return folded


def fold_central_angle(angle: np.ndarray) -> np.ndarray:
    folded = np.mod(angle, 360.0)
    over = folded > 180.0
    folded[over] = folded[over] - 180.0
    return folded
