"""Lightweight Lamb/SH mode classification for traced SAFE branches."""

from __future__ import annotations

import numpy as np


def classify_modes(result: dict) -> dict:
    wave = np.asarray(result.get("wave_number_rad_per_m", []))
    if wave.size == 0:
        return _empty_info(0, wave.shape if wave.ndim == 2 else (0, 0))
    num_freq, num_modes = wave.shape
    mode_shape = result.get("mode_shape_displacement")
    coordz = result.get("coordz")

    families = np.full(num_modes, "Unknown", dtype=object)
    labels = np.full(num_modes, "Unknown", dtype=object)
    first_freq = np.full(num_modes, np.nan)
    first_wave = np.full(num_modes, np.nan)
    sh_ratio = np.full(num_modes, np.nan)
    sym_score = np.full(num_modes, np.nan)
    anti_score = np.full(num_modes, np.nan)
    confidence = np.full(num_modes, np.nan)

    for mode_id in range(num_modes):
        valid = np.where(np.isfinite(wave[:, mode_id]))[0]
        if valid.size == 0:
            continue
        first = int(valid[0])
        first_freq[mode_id] = _frequency_khz_at(result, first, mode_id)
        first_wave[mode_id] = np.real(wave[first, mode_id])
        if mode_shape is not None and coordz is not None:
            metrics = _classify_family(np.asarray(mode_shape), np.asarray(coordz), mode_id, valid)
            families[mode_id] = metrics["family"]
            sh_ratio[mode_id] = metrics["sh_ratio"]
            sym_score[mode_id] = metrics["s_score"]
            anti_score[mode_id] = metrics["a_score"]
            confidence[mode_id] = metrics["confidence"]

    families = apply_fundamental_mode_override(result, wave, families)

    point_labels = np.full((num_freq, num_modes), "", dtype=object)
    point_orders = np.full((num_freq, num_modes), np.nan)
    group = result.get("group_velocity_m_per_s")
    backward = detect_backward_points(result, wave, group)

    labels, mode_orders, point_labels, point_orders = assign_pointwise_family_orders(
        result, wave, families, first_freq, first_wave, backward
    )

    for mode_id in range(num_modes):
        if labels[mode_id] == "Unknown":
            valid = np.isfinite(wave[:, mode_id])
            point_labels[valid, mode_id] = "Unknown"

    rows = []
    for mode_id in range(num_modes):
        rows.append(
            {
                "mode_id": mode_id + 1,
                "mode_label": labels[mode_id],
                "mode_family": families[mode_id],
                "mode_order": mode_orders[mode_id] if np.isfinite(mode_orders[mode_id]) else _label_order(labels[mode_id]),
                "first_frequency_khz": first_freq[mode_id],
                "first_wavenumber_rad_per_m": first_wave[mode_id],
                "sh_energy_ratio": sh_ratio[mode_id],
                "symmetry_score": sym_score[mode_id],
                "antisymmetry_score": anti_score[mode_id],
                "classification_confidence": confidence[mode_id],
            }
        )
    return {
        "rows": rows,
        "mode_labels": labels,
        "mode_families": families,
        "mode_point_labels": point_labels,
        "mode_point_orders": point_orders,
        "mode_backward_mask": backward,
    }


def assign_pointwise_family_orders(
    result: dict,
    wave: np.ndarray,
    families: np.ndarray,
    first_freq: np.ndarray,
    first_wave: np.ndarray,
    backward: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign labels at each point, using a b suffix for backward branches.

    ZGV/backward branches are still kept as separate numerical columns. Their
    ordinary positive-slope part receives the next modal order by appearance
    frequency, while negative group-velocity/negative-slope points use the same
    order with a trailing "b" suffix, e.g. S2b.
    """

    num_freq, num_modes = wave.shape
    labels = np.full(num_modes, "Unknown", dtype=object)
    mode_orders = np.full(num_modes, np.nan, dtype=float)
    point_labels = np.full((num_freq, num_modes), "", dtype=object)
    point_orders = np.full((num_freq, num_modes), np.nan)
    freq_khz = _frequency_axis_khz(result, num_freq)

    for family in ("S", "A", "SH"):
        members = [idx for idx, value in enumerate(families) if value == family and np.isfinite(first_freq[idx])]
        records = []
        for mode_id in members:
            valid = np.isfinite(wave[:, mode_id]) & (np.real(wave[:, mode_id]) > 0)
            if not np.any(valid):
                continue
            positive = valid & ~backward[:, mode_id]
            positive_idx = np.where(positive)[0]
            valid_idx = np.where(valid)[0]
            if positive_idx.size:
                order_idx = int(positive_idx[0])
                is_backward_only = False
            else:
                order_idx = int(valid_idx[0])
                is_backward_only = True
            records.append(
                {
                    "mode": mode_id,
                    "order_idx": order_idx,
                    "order_freq": float(freq_khz[order_idx]) if order_idx < freq_khz.size else first_freq[mode_id],
                    "order_wave": float(np.real(wave[order_idx, mode_id])) if np.isfinite(wave[order_idx, mode_id]) else first_wave[mode_id],
                    "backward_only": is_backward_only,
                }
            )
        records.sort(key=lambda item: (item["order_freq"], item["backward_only"], item["order_wave"], item["mode"]))
        for order, item in enumerate(records):
            mode_id = int(item["mode"])
            base_label = f"{family}{order}"
            labels[mode_id] = base_label
            mode_orders[mode_id] = float(order)
            valid = np.isfinite(wave[:, mode_id]) & (np.real(wave[:, mode_id]) > 0)
            if not np.any(valid):
                continue
            point_orders[valid, mode_id] = float(order)
            point_labels[valid & ~backward[:, mode_id], mode_id] = base_label
            point_labels[valid & backward[:, mode_id], mode_id] = f"{base_label}b"
    return labels, mode_orders, point_labels, point_orders


def detect_backward_points(result: dict, wave: np.ndarray, group: np.ndarray | None) -> np.ndarray:
    """Detect negative group-velocity or negative k-frequency-slope points."""

    if wave.size == 0:
        return np.zeros(wave.shape, dtype=bool)
    wave_real = np.real(wave)
    backward = np.zeros(wave.shape, dtype=bool)
    if group is not None:
        group_arr = np.asarray(group)
        if group_arr.shape == wave.shape:
            backward |= np.isfinite(group_arr) & (np.real(group_arr) < 0.0)

    freq_khz = _frequency_axis_khz(result, wave.shape[0])
    for mode_id in range(wave.shape[1]):
        valid = np.where(np.isfinite(wave_real[:, mode_id]) & (wave_real[:, mode_id] > 0))[0]
        for seg in _split_index_segments(valid):
            if seg.size < 2:
                continue
            k_values = wave_real[seg, mode_id]
            x_values = freq_khz[seg] if freq_khz.size == wave.shape[0] else seg.astype(float)
            if seg.size == 2:
                slope = np.full(seg.size, (k_values[1] - k_values[0]) / max(x_values[1] - x_values[0], np.finfo(float).eps))
            else:
                slope = np.gradient(k_values, x_values)
            scale = max(1.0, 1e-3 * float(np.nanmax(np.abs(k_values))))
            backward[seg, mode_id] |= np.isfinite(slope) & (slope < -scale)
    return _include_turning_points_in_backward_mask(backward, wave)


def _include_turning_points_in_backward_mask(backward: np.ndarray, wave: np.ndarray) -> np.ndarray:
    out = np.array(backward, copy=True)
    valid_wave = np.isfinite(wave) & (np.real(wave) > 0)
    for mode_id in range(out.shape[1]):
        idx = np.where(out[:, mode_id])[0]
        for point in idx:
            for neighbor in (point - 1, point + 1):
                if 0 <= neighbor < out.shape[0] and valid_wave[neighbor, mode_id]:
                    out[neighbor, mode_id] = True
    return out


def _split_index_segments(idx: np.ndarray) -> list[np.ndarray]:
    if idx.size == 0:
        return []
    cuts = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts + 1, idx.size]
    return [idx[start:end] for start, end in zip(starts, ends)]


def _frequency_axis_khz(result: dict, expected_length: int) -> np.ndarray:
    freq = result.get("frequency_vector_hz")
    if freq is None:
        freq = result.get("frequency_hz")
    if freq is None:
        return np.arange(expected_length, dtype=float)
    arr = np.asarray(freq, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, 0]
    arr = arr.reshape(-1)
    if arr.size != expected_length:
        return np.arange(expected_length, dtype=float)
    return arr / 1e3


def assign_family_orders(
    result: dict,
    wave: np.ndarray,
    group: np.ndarray | None,
    families: np.ndarray,
    first_freq: np.ndarray,
    first_wave: np.ndarray,
) -> np.ndarray:
    """Assign modal orders while merging split ZGV/backward partner branches.

    A physical ZGV branch can appear as two numerical columns that are born at
    the same cutoff/turning frequency. Counting those columns separately is the
    reason an S1-ZGV partner could be displayed as S2. We keep both numerical
    columns for plotting and mode shapes, but they share the same engineering
    order when their birth frequency and wavenumber indicate a connected pair.
    """

    orders = np.full(len(families), np.nan, dtype=float)
    freq_step = _frequency_step_khz(result)
    for family in ("S", "A", "SH"):
        members = [idx for idx, value in enumerate(families) if value == family and np.isfinite(first_freq[idx])]
        members.sort(key=lambda idx: (first_freq[idx], first_wave[idx], idx))
        clusters: list[dict] = []
        next_order = 0
        for mode_id in members:
            matched_cluster = None
            for cluster in reversed(clusters):
                if _same_zgv_birth_cluster(wave, group, mode_id, cluster, first_freq, first_wave, freq_step):
                    matched_cluster = cluster
                    break
            if matched_cluster is None:
                matched_cluster = {
                    "order": next_order,
                    "freq": float(first_freq[mode_id]),
                    "waves": [float(first_wave[mode_id])],
                    "modes": [mode_id],
                }
                clusters.append(matched_cluster)
                next_order += 1
            else:
                matched_cluster["freq"] = min(float(matched_cluster["freq"]), float(first_freq[mode_id]))
                matched_cluster["waves"].append(float(first_wave[mode_id]))
                matched_cluster["modes"].append(mode_id)
            orders[mode_id] = float(matched_cluster["order"])
    return orders


def _same_zgv_birth_cluster(
    wave: np.ndarray,
    group: np.ndarray | None,
    mode_id: int,
    cluster: dict,
    first_freq: np.ndarray,
    first_wave: np.ndarray,
    freq_step_khz: float,
) -> bool:
    cluster_freq = float(cluster["freq"])
    current_freq = float(first_freq[mode_id])
    freq_tol = max(2.5 * freq_step_khz, 2.0, 0.0125 * max(abs(cluster_freq), abs(current_freq), 1.0))
    if abs(current_freq - cluster_freq) > freq_tol:
        return False
    if not (_zgv_birth_like(wave, group, mode_id) or any(_zgv_birth_like(wave, group, member) for member in cluster["modes"])):
        return False
    current_wave = float(first_wave[mode_id])
    if not np.isfinite(current_wave) or current_wave <= 0:
        return False
    for cluster_wave in cluster["waves"]:
        if not np.isfinite(cluster_wave) or cluster_wave <= 0:
            continue
        relative_gap = abs(np.log(current_wave / cluster_wave))
        absolute_gap = abs(current_wave - cluster_wave)
        if relative_gap <= 0.45 or absolute_gap <= max(260.0, 0.35 * max(current_wave, cluster_wave, 1.0)):
            return True
    return False


def _zgv_birth_like(wave: np.ndarray, group: np.ndarray | None, mode_id: int) -> bool:
    valid = np.where(np.isfinite(wave[:, mode_id]) & (np.real(wave[:, mode_id]) > 0))[0]
    if valid.size == 0:
        return False
    start = int(valid[0])
    if start <= 0:
        return False
    if group is None:
        return True
    group = np.asarray(group)
    if group.shape != wave.shape:
        return True
    window = np.arange(start, min(wave.shape[0], start + 6))
    values = np.real(group[window, mode_id])
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return True
    return bool(np.any(finite < 0.0) or np.any(np.abs(finite) <= 200.0))


def _frequency_step_khz(result: dict) -> float:
    freq = result.get("frequency_vector_hz")
    if freq is None:
        freq = result.get("frequency_hz")
    if freq is None:
        return 1.0
    arr = np.asarray(freq, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, 0]
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 1.0
    step = float(np.nanmedian(np.diff(arr)) / 1e3)
    return step if np.isfinite(step) and step > 0 else 1.0


def apply_fundamental_mode_override(result: dict, wave: np.ndarray, families: np.ndarray) -> np.ndarray:
    """Label the three low-frequency fundamental branches as S0/SH0/A0.

    For off-axis orthotropic propagation, quasi-SH can have substantial Ux
    energy, so a pure Uy-energy threshold can misclassify SH0 as S. The
    fundamental triplet is more robustly identified at the lowest frequency:
    A0 is the most flexural/out-of-plane branch, and among the two in-plane
    branches the faster/smaller-k branch is S0 while the slower/larger-k
    branch is SH0.
    """

    mode_shape = result.get("mode_shape_displacement")
    if mode_shape is None or wave.size == 0:
        return families
    mode_shape = np.asarray(mode_shape)
    updated = np.array(families, copy=True)
    search_rows = min(20, wave.shape[0])
    best_row = None
    best_modes = None
    for freq_id in range(search_rows):
        candidates = np.where(np.isfinite(wave[freq_id, :]) & (np.real(wave[freq_id, :]) > 0))[0]
        if candidates.size >= 3:
            best_row = freq_id
            best_modes = candidates
            break
    if best_row is None or best_modes is None:
        return updated

    records = []
    for mode_id in best_modes:
        shape = mode_shape[:, mode_id, best_row]
        signature = displacement_energy_signature(shape)
        if signature is None:
            continue
        k_value = float(np.real(wave[best_row, mode_id]))
        records.append({"mode": int(mode_id), "k": k_value, "ux": signature[0], "uy": signature[1], "uz": signature[2]})
    if len(records) < 3:
        return updated

    # A0 is flexural: highest Uz ratio, with largest k as a tie-breaker.
    a_record = max(records, key=lambda item: (item["uz"], item["k"]))
    remaining = [item for item in records if item["mode"] != a_record["mode"]]
    if len(remaining) < 2:
        return updated
    in_plane = sorted(remaining, key=lambda item: item["k"])
    s_record = in_plane[0]
    sh_record = in_plane[1]
    updated[s_record["mode"]] = "S"
    updated[sh_record["mode"]] = "SH"
    updated[a_record["mode"]] = "A"
    return updated


def displacement_energy_signature(shape: np.ndarray) -> np.ndarray | None:
    values = np.asarray(shape, dtype=np.complex128).reshape(-1)
    if values.size < 3 or not np.all(np.isfinite(values)):
        return None
    ux = values[0::3]
    uy = values[1::3]
    uz = values[2::3]
    energy = np.array(
        [
            np.sum(np.abs(ux) ** 2),
            np.sum(np.abs(uy) ** 2),
            np.sum(np.abs(uz) ** 2),
        ],
        dtype=float,
    )
    total = float(np.sum(energy))
    if total <= np.finfo(float).eps or not np.isfinite(total):
        return None
    return energy / total


def inherit_zgv_point_labels(
    wave: np.ndarray,
    group: np.ndarray | None,
    labels: np.ndarray,
    families: np.ndarray,
    point_labels: np.ndarray,
    point_orders: np.ndarray,
    backward: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Give ZGV/backward points the label of the closest connected mode.

    At a ZGV turning point the same physical Lamb branch may be split into a
    forward and backward numerical branch. Labeling only by branch birth order
    then produces names such as S2 on the backward side of an S1-ZGV. This
    local relabeling keeps the numerical branch intact but makes point labels
    inherit from the nearest forward/ordinary branch in (frequency, k) space.
    """

    if group is None or wave.size == 0:
        return point_labels, point_orders

    group = np.asarray(group)
    finite_wave = np.isfinite(wave) & (np.real(wave) > 0)
    finite_group = np.isfinite(group)
    near_zero_group = finite_group & (np.abs(np.real(group)) <= 150.0)
    zgv_like = finite_wave & (backward | near_zero_group)
    if not np.any(zgv_like):
        return point_labels, point_orders

    out_labels = np.array(point_labels, copy=True)
    out_orders = np.array(point_orders, copy=True)
    num_freq, num_modes = wave.shape
    for freq_id, mode_id in np.argwhere(zgv_like):
        current_label = str(out_labels[freq_id, mode_id])
        target_family = str(families[mode_id])
        inherited = _nearest_mode_label_for_point(
            wave,
            backward,
            labels,
            families,
            point_orders,
            freq_id,
            mode_id,
            target_family,
            require_same_family=True,
        )
        if inherited is None:
            inherited = _nearest_mode_label_for_point(
                wave,
                backward,
                labels,
                families,
                point_orders,
                freq_id,
                mode_id,
                target_family,
                require_same_family=False,
            )
        if inherited is None:
            continue
        inherited_label, inherited_order = inherited
        if inherited_label and inherited_label != "Unknown" and inherited_label != current_label:
            out_labels[freq_id, mode_id] = inherited_label
            out_orders[freq_id, mode_id] = inherited_order
    return out_labels, out_orders


def _nearest_mode_label_for_point(
    wave: np.ndarray,
    backward: np.ndarray,
    labels: np.ndarray,
    families: np.ndarray,
    point_orders: np.ndarray,
    freq_id: int,
    mode_id: int,
    target_family: str,
    require_same_family: bool,
) -> tuple[str, float] | None:
    k0 = float(np.real(wave[freq_id, mode_id]))
    if not np.isfinite(k0) or k0 <= 0:
        return None
    best: tuple[float, str, float] | None = None
    num_freq, num_modes = wave.shape
    for radius in (0, 1, 2, 3, 5):
        f_start = max(0, freq_id - radius)
        f_end = min(num_freq - 1, freq_id + radius)
        for cand_freq in range(f_start, f_end + 1):
            for cand_mode in range(num_modes):
                if cand_mode == mode_id:
                    continue
                label = str(labels[cand_mode])
                if not label or label == "Unknown":
                    continue
                if require_same_family and str(families[cand_mode]) != target_family:
                    continue
                if backward.shape == wave.shape and backward[cand_freq, cand_mode]:
                    continue
                k1 = float(np.real(wave[cand_freq, cand_mode]))
                if not np.isfinite(k1) or k1 <= 0:
                    continue
                k_cost = abs(np.log(k1 / k0))
                f_cost = 0.05 * abs(cand_freq - freq_id)
                cost = k_cost + f_cost
                if best is None or cost < best[0]:
                    order = point_orders[cand_freq, cand_mode]
                    best = (cost, label, order)
        if best is not None:
            return best[1], best[2]
    return None


def _empty_info(num_modes: int, shape: tuple[int, int]) -> dict:
    return {
        "rows": [],
        "mode_labels": np.full(num_modes, "", dtype=object),
        "mode_families": np.full(num_modes, "", dtype=object),
        "mode_point_labels": np.full(shape, "", dtype=object),
        "mode_point_orders": np.full(shape, np.nan),
        "mode_backward_mask": np.zeros(shape, dtype=bool),
    }


def _frequency_khz_at(result: dict, freq_id: int, mode_id: int) -> float:
    freq = result.get("frequency_hz_matrix")
    if freq is None:
        freq = result.get("frequency_hz")
    if freq is None:
        return np.nan
    arr = np.asarray(freq, dtype=float)
    if arr.ndim == 1:
        return float(arr[freq_id] / 1e3)
    mode_id = min(mode_id, arr.shape[1] - 1)
    return float(arr[freq_id, mode_id] / 1e3)


def _classify_family(mode_shape: np.ndarray, coordz: np.ndarray, mode_id: int, valid_freq: np.ndarray) -> dict:
    z = node_coordinates_from_coordz(coordz)
    sample = _shape_sample_indices(mode_shape, mode_id, valid_freq)
    if sample.size == 0:
        return _unknown_metrics()

    ux_energy = uy_energy = uz_energy = 0.0
    s_num = a_num = s_den = a_den = 0.0
    uy_even_num = uy_odd_num = 0.0
    for freq_id in sample:
        shape = mode_shape[:, mode_id, freq_id]
        if not np.all(np.isfinite(shape)) or not np.any(np.abs(shape) > 0):
            continue
        ux, uy, uz = split_mode_shape_components(shape, z)
        ux, uy, uz = phase_align_complex(ux, uy, uz)
        ux_m = component_parity_metrics(z, ux)
        uy_m = component_parity_metrics(z, uy)
        uz_m = component_parity_metrics(z, uz)
        ux_energy += ux_m["energy"]
        uy_energy += uy_m["energy"]
        uz_energy += uz_m["energy"]
        s_num += ux_m["energy"] * ux_m["even"] + uz_m["energy"] * uz_m["odd"]
        a_num += ux_m["energy"] * ux_m["odd"] + uz_m["energy"] * uz_m["even"]
        s_den += ux_m["energy"] + uz_m["energy"]
        a_den += ux_m["energy"] + uz_m["energy"]
        uy_even_num += uy_m["energy"] * uy_m["even"]
        uy_odd_num += uy_m["energy"] * uy_m["odd"]

    total = ux_energy + uy_energy + uz_energy
    if total <= 0 or not np.isfinite(total):
        return _unknown_metrics()
    plane = ux_energy + uz_energy
    sh_ratio = uy_energy / total
    s_score = s_num / s_den if s_den > 0 else np.inf
    a_score = a_num / a_den if a_den > 0 else np.inf
    if sh_ratio >= 0.55 and uy_energy >= 1.15 * max(plane, np.finfo(float).eps):
        uy_score = min(uy_even_num, uy_odd_num) / max(uy_energy, np.finfo(float).eps)
        family = "SH"
        conf = min(1.0, max(0.0, 2.0 * (sh_ratio - 0.5))) * min(1.0, 1.0 / max(uy_score, 0.25))
    elif s_score <= a_score:
        family = "S"
        conf = _parity_confidence(s_score, a_score)
    else:
        family = "A"
        conf = _parity_confidence(a_score, s_score)
    return {"family": family, "sh_ratio": sh_ratio, "s_score": s_score, "a_score": a_score, "confidence": conf}


def _unknown_metrics() -> dict:
    return {"family": "Unknown", "sh_ratio": np.nan, "s_score": np.nan, "a_score": np.nan, "confidence": np.nan}


def _shape_sample_indices(mode_shape: np.ndarray, mode_id: int, valid_freq: np.ndarray) -> np.ndarray:
    available = []
    for freq_id in valid_freq:
        if freq_id < 0 or freq_id >= mode_shape.shape[2]:
            continue
        shape = mode_shape[:, mode_id, freq_id]
        if np.all(np.isfinite(shape)) and np.any(np.abs(shape) > 0):
            available.append(int(freq_id))
    if len(available) > 11:
        positions = np.unique(np.round(np.linspace(0, len(available) - 1, 11)).astype(int))
        available = [available[pos] for pos in positions]
    return np.asarray(available, dtype=int)


def _parity_confidence(best_score: float, other_score: float) -> float:
    if not np.isfinite(best_score) or not np.isfinite(other_score):
        return np.nan
    return float(np.clip((other_score - best_score) / max(other_score + best_score, np.finfo(float).eps), 0.0, 1.0))


def component_parity_metrics(z: np.ndarray, values: np.ndarray) -> dict:
    z = np.asarray(z, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=np.complex128).reshape(-1)
    _, unique_idx = np.unique(z, return_index=True)
    z = z[unique_idx]
    values = values[unique_idx]
    order = np.argsort(z)
    z = z[order]
    values = values[order]
    mirror_z = np.min(z) + np.max(z) - z
    mirror_real = np.interp(mirror_z, z, np.real(values))
    mirror_imag = np.interp(mirror_z, z, np.imag(values))
    mirror = mirror_real + 1j * mirror_imag
    energy = float(np.sum(np.abs(values) ** 2))
    denominator = np.sqrt(np.sum(np.abs(values) ** 2) + np.sum(np.abs(mirror) ** 2))
    if denominator <= 0 or not np.isfinite(denominator):
        even = odd = np.inf
    else:
        even = float(np.linalg.norm(values - mirror) / denominator)
        odd = float(np.linalg.norm(values + mirror) / denominator)
    return {"energy": energy, "even": even, "odd": odd}


def node_coordinates_from_coordz(coordz: np.ndarray) -> np.ndarray:
    coordz = np.asarray(coordz, dtype=float)
    z = np.full(2 * coordz.shape[0] + 1, np.nan)
    for elem_id in range(coordz.shape[0]):
        z[2 * elem_id : 2 * elem_id + 3] = coordz[elem_id, :]
    return z


def split_mode_shape_components(shape: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = np.asarray(shape, dtype=np.complex128).reshape(-1)
    num_nodes = len(z)
    return shape[0 : 3 * num_nodes : 3], shape[1 : 3 * num_nodes : 3], shape[2 : 3 * num_nodes : 3]


def phase_align_complex(ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_values = np.concatenate([ux.reshape(-1), uy.reshape(-1), uz.reshape(-1)])
    if all_values.size == 0:
        return ux, uy, uz
    idx = int(np.argmax(np.abs(all_values)))
    if abs(all_values[idx]) == 0:
        return ux, uy, uz
    phase = np.exp(-1j * np.angle(all_values[idx]))
    return ux * phase, uy * phase, uz * phase


def _label_order(label: object) -> float:
    text = str(label)
    digits = "".join(ch for ch in text if ch.isdigit())
    return float(digits) if digits else np.nan
