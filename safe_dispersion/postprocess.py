"""Mode-shape postprocessing for GUI plots."""

from __future__ import annotations

import numpy as np

from .classification import node_coordinates_from_coordz, phase_align_complex, split_mode_shape_components


def postprocess_mode_shape(result: dict, mode_id: int, freq_id: int, quantity: str = "displacement") -> dict:
    quantity = str(quantity or "displacement").lower()
    mode_idx = int(round(mode_id)) - 1
    freq_idx = int(round(freq_id)) - 1
    mode_shape = np.asarray(result["mode_shape_displacement"])
    if mode_idx < 0 or mode_idx >= mode_shape.shape[1] or freq_idx < 0 or freq_idx >= mode_shape.shape[2]:
        raise ValueError("Requested mode/frequency index is outside the available result arrays.")
    shape = mode_shape[:, mode_idx, freq_idx]
    if shape.size == 0 or not np.all(np.isfinite(shape)) or not np.any(np.abs(shape) > 0):
        raise ValueError("No raw eigenvector is available for the selected mode and frequency.")

    z = node_coordinates_from_coordz(np.asarray(result["coordz"]))
    ux, uy, uz = split_mode_shape_components(shape, z)
    ux, uy, uz = phase_align_complex(ux, uy, uz)
    z_mm = (z - 0.5 * (np.min(z) + np.max(z))) * 1e3

    if quantity == "displacement":
        values = componentwise_real_profiles(np.column_stack([ux, uz, uy]))
        labels = ["U_x", "U_z", "U_y"]
        unit_label = "Normalized displacement"
    elif quantity == "strain":
        strain = compute_strain(result, ux, uy, uz, z, mode_idx, freq_idx)
        values = componentwise_real_profiles(strain[[0, 2, 4, 5], :].T)
        labels = ["epsilon_xx", "epsilon_zz", "gamma_xz", "gamma_xy"]
        unit_label = "Normalized strain"
    elif quantity == "stress":
        strain = compute_strain(result, ux, uy, uz, z, mode_idx, freq_idx)
        stress = compute_stress(result, strain, z)
        values = componentwise_real_profiles(stress[[0, 2, 4, 5], :].T)
        labels = ["sigma_xx", "sigma_zz", "sigma_xz", "sigma_xy"]
        unit_label = "Normalized stress"
    else:
        raise ValueError("quantity must be 'displacement', 'strain', or 'stress'.")

    values, scale = normalize_values(values)
    freq_matrix = np.asarray(result.get("frequency_hz", result.get("frequency_hz_matrix")))
    if freq_matrix.ndim == 2:
        frequency_khz = freq_matrix[freq_idx, min(mode_idx, freq_matrix.shape[1] - 1)] / 1e3
    else:
        frequency_khz = freq_matrix[freq_idx] / 1e3
    return {
        "quantity": quantity,
        "z_mm": z_mm,
        "values": values,
        "labels": labels,
        "unitLabel": unit_label,
        "scale": scale,
        "mode_id": mode_id,
        "frequency_khz": float(frequency_khz),
        "direction_deg": float(result.get("display_direction_deg", result.get("direction_deg", 0.0))),
    }


def compute_strain(result: dict, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, z: np.ndarray, mode_idx: int, freq_idx: int) -> np.ndarray:
    k = np.asarray(result["wave_number_rad_per_m"])[freq_idx, mode_idx]
    if not np.isfinite(k):
        k = 0.0
    k = float(np.real(k))
    dux_dz = np.gradient(ux, z)
    duy_dz = np.gradient(uy, z)
    duz_dz = np.gradient(uz, z)
    strain = np.zeros((6, len(z)), dtype=np.complex128)
    strain[0, :] = 1j * k * ux
    strain[1, :] = 0.0
    strain[2, :] = duz_dz
    strain[3, :] = duy_dz
    strain[4, :] = 1j * k * uz + dux_dz
    strain[5, :] = 1j * k * uy
    return strain


def compute_stress(result: dict, strain: np.ndarray, z: np.ndarray) -> np.ndarray:
    c_elem = np.asarray(result.get("element_stiffness_pa"))
    if c_elem.size == 0:
        raise ValueError("Result does not contain element stiffness data required for stress mode shapes.")
    elem_ids = element_ids_for_nodes(np.asarray(result["coordz"]), z)
    stress = np.zeros_like(strain)
    for node_id, elem_id in enumerate(elem_ids):
        stress[:, node_id] = c_elem[:, :, elem_id] @ strain[:, node_id]
    return stress


def element_ids_for_nodes(coordz: np.ndarray, z: np.ndarray) -> np.ndarray:
    elem_ids = np.zeros(len(z), dtype=int)
    tol = max(np.finfo(float).eps * max(1.0, np.max(np.abs(coordz))), np.finfo(float).eps)
    centers = np.mean(coordz, axis=1)
    for node_id, value in enumerate(z):
        candidates = np.where((value >= coordz[:, 0] - tol) & (value <= coordz[:, 2] + tol))[0]
        if candidates.size:
            elem_ids[node_id] = int(candidates[-1])
        else:
            elem_ids[node_id] = int(np.argmin(np.abs(centers - value)))
    return elem_ids


def componentwise_real_profiles(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex128).copy()
    for col in range(values.shape[1]):
        component = values[:, col]
        finite = np.isfinite(component)
        if not np.any(finite) or np.all(np.abs(component[finite]) == 0):
            values[:, col] = 0.0
            continue
        finite_values = component[finite]
        local = int(np.argmax(np.abs(finite_values)))
        phase = np.exp(-1j * np.angle(finite_values[local]))
        profile = np.real(component * phase)
        if np.max(np.abs(profile[finite])) < 1e-10 * np.max(np.abs(finite_values)):
            profile = np.abs(component)
        values[:, col] = profile
    return np.real(values)


def normalize_values(values: np.ndarray) -> tuple[np.ndarray, float]:
    scale = float(np.nanmax(np.abs(values))) if values.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return values / scale, scale
