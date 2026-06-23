"""MATLAB-compatible non-piezoelectric 1D SAFE solver."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from threading import Lock
from typing import Callable

import numpy as np

from .config import default_config, parse_laminate_stack
from .classification import classify_modes
from .polar import build_polar_data

ProgressCallback = Callable[[float, str], None] | None


@dataclass
class PlateModel:
    coordz: np.ndarray
    stiffness: np.ndarray
    density: np.ndarray
    elem_layer_id: np.ndarray | None = None
    layer_stiffness_global_pa: np.ndarray | None = None

    @property
    def numelem(self) -> int:
        return int(self.coordz.shape[0])

    @property
    def numnodes(self) -> int:
        return 2 * self.numelem + 1


def safe_run(config: dict | None = None, progress: ProgressCallback = None) -> dict:
    if config is None:
        config = default_config("laminate")
    config = normalize_safe_config(config)
    freq_hz = build_frequency_vector(config["frequency"]["stepKHz"], config["frequency"]["endKHz"])
    omega = 2.0 * np.pi * freq_hz
    direction_scan_deg = np.unique(
        np.concatenate(
            [
                np.asarray(config["direction"]["scanDeg"], dtype=float).reshape(-1),
                np.asarray([config["direction"]["displayDeg"]], dtype=float),
            ]
        )
    )
    report_progress(progress, 0.0, "Preparing SAFE solve...")

    material_type = config["materialType"].lower()
    if material_type == "aluminum":
        result = _run_aluminum_config(config, freq_hz, omega, direction_scan_deg, progress)
    elif material_type == "laminate":
        result = _run_laminate_config(config, freq_hz, omega, direction_scan_deg, progress)
    else:
        raise ValueError("config.materialType must be 'aluminum' or 'laminate'.")
    report_progress(progress, 1.0, "SAFE solve complete.")
    return result


def normalize_safe_config(config: dict) -> dict:
    config = _merge_with_defaults(config)
    material_type = str(config["materialType"]).lower()
    if material_type not in ("aluminum", "laminate"):
        raise ValueError("materialType must be 'aluminum' or 'laminate'.")
    config["materialType"] = material_type

    freq = config["frequency"]
    freq["stepKHz"] = _positive_scalar(freq["stepKHz"], "frequency.stepKHz")
    freq["endKHz"] = _positive_scalar(freq["endKHz"], "frequency.endKHz")
    if freq["endKHz"] <= freq["stepKHz"]:
        raise ValueError("frequency.endKHz must be larger than frequency.stepKHz.")
    freq["currentKHz"] = _positive_scalar(freq.get("currentKHz", freq["stepKHz"]), "frequency.currentKHz")

    direction = config["direction"]
    direction["mode"] = str(direction.get("mode", "single")).lower()
    if direction["mode"] not in ("single", "multi"):
        raise ValueError("direction.mode must be 'single' or 'multi'.")
    direction["displayDeg"] = _finite_scalar(direction["displayDeg"], "direction.displayDeg")
    direction["scanDeg"] = _finite_vector(direction.get("scanDeg", [direction["displayDeg"]]), "direction.scanDeg")
    direction["polarFrequencyKHz"] = _positive_scalar(
        direction.get("polarFrequencyKHz", freq["currentKHz"]), "direction.polarFrequencyKHz"
    )
    direction["polarSymmetry"] = str(direction.get("polarSymmetry", "periodic")).lower()
    direction["polarGroupVelocityUseAbsolute"] = bool(direction.get("polarGroupVelocityUseAbsolute", True))
    direction["polarModeIds"] = np.asarray(direction.get("polarModeIds", []), dtype=int).reshape(-1)

    solver = config["solver"]
    solver["minRealWavenumber"] = _positive_scalar(solver["minRealWavenumber"], "solver.minRealWavenumber")
    solver["angleThresholdDeg"] = _positive_scalar(solver["angleThresholdDeg"], "solver.angleThresholdDeg")
    solver["matchTolerance"] = _positive_scalar(solver["matchTolerance"], "solver.matchTolerance")
    solver["directionWorkers"] = _positive_integer(solver.get("directionWorkers", 1), "solver.directionWorkers")
    config["solver"] = {
        "minRealWavenumber": solver["minRealWavenumber"],
        "angleThresholdDeg": solver["angleThresholdDeg"],
        "matchTolerance": solver["matchTolerance"],
        "directionWorkers": solver["directionWorkers"],
    }
    display = config.setdefault("display", {})
    display["showSHModes"] = bool(display.get("showSHModes", True))

    aluminum = config["aluminum"]
    aluminum["thicknessMm"] = _positive_scalar(aluminum["thicknessMm"], "aluminum.thicknessMm")
    aluminum["youngsModulusGPa"] = _positive_scalar(aluminum["youngsModulusGPa"], "aluminum.youngsModulusGPa")
    aluminum["poissonRatio"] = _finite_scalar(aluminum["poissonRatio"], "aluminum.poissonRatio")
    if aluminum["poissonRatio"] <= -1.0 or aluminum["poissonRatio"] >= 0.5:
        raise ValueError("aluminum.poissonRatio must be between -1 and 0.5.")
    aluminum["density"] = _positive_scalar(aluminum["density"], "aluminum.density")
    aluminum["dampingRatio"] = _nonnegative_scalar(aluminum["dampingRatio"], "aluminum.dampingRatio")
    aluminum["numelem"] = _positive_integer(aluminum["numelem"], "aluminum.numelem")

    laminate = config["laminate"]
    laminate["stack"] = parse_laminate_stack(laminate["stack"])
    laminate["stiffnessGPa"] = np.asarray(laminate["stiffnessGPa"], dtype=float)
    laminate["density"] = _positive_scalar(laminate["density"], "laminate.density")
    laminate["dampingRatio"] = _nonnegative_scalar(laminate["dampingRatio"], "laminate.dampingRatio")
    laminate["defaultElementsPerLayer"] = _positive_integer(
        laminate["defaultElementsPerLayer"], "laminate.defaultElementsPerLayer"
    )
    return config


def _merge_with_defaults(config: dict) -> dict:
    material_type = str(config.get("materialType", "laminate")).lower()
    merged = default_config(material_type)
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def _positive_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    return value


def _nonnegative_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative scalar.")
    return value


def _unit_interval_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite scalar between 0 and 1.")
    return value


def _finite_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _finite_vector(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a nonempty finite vector.")
    return arr


def _positive_integer(value: float, name: str) -> int:
    value = float(value)
    if not np.isfinite(value) or value < 1 or value != round(value):
        raise ValueError(f"{name} must be a positive integer.")
    return int(round(value))


def _positive_integer_vector(values, expected_numel: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != expected_numel or np.any(~np.isfinite(arr)) or np.any(arr < 1) or np.any(arr != np.round(arr)):
        raise ValueError(f"{name} must contain one positive integer per layer.")
    return np.round(arr).astype(int)


def build_frequency_vector(step_khz: float, end_khz: float) -> np.ndarray:
    count = int(np.floor(end_khz / step_khz + 1e-12))
    freq_hz = step_khz * 1.0e3 * np.arange(1, count + 1, dtype=float)
    if freq_hz.size < 3:
        raise ValueError("At least three frequency points are required for mode tracing.")
    return freq_hz


def report_progress(callback: ProgressCallback, fraction: float, message: str) -> None:
    if callback is not None:
        callback(float(np.clip(fraction, 0.0, 1.0)), str(message))


def _run_aluminum_config(config: dict, freq_hz: np.ndarray, omega: np.ndarray, direction_scan_deg: np.ndarray, progress: ProgressCallback) -> dict:
    plate = config["aluminum"]
    thickness = plate["thicknessMm"] * 1.0e-3
    young = plate["youngsModulusGPa"] * 1.0e9
    poisson = plate["poissonRatio"]
    density = plate["density"]
    damping = plate["dampingRatio"]
    numelem = plate["numelem"]

    c = isotropic_stiffness(young, poisson)
    c = c + 1j * damping * c
    display = _solve_aluminum_direction(
        config["direction"]["displayDeg"],
        thickness,
        numelem,
        c,
        density,
        freq_hz,
        omega,
        config["solver"],
        config["frequency"],
        lambda frac, msg: report_progress(progress, 0.02 + 0.94 * frac, f"Aluminum solve: {msg}"),
    )

    if config["direction"]["mode"] == "multi":
        directional = []
        for angle in direction_scan_deg:
            item = dict(display)
            item["direction_deg"] = float(angle)
            directional.append(item)
    else:
        directional = [display]

    result = _pack_safe_result(config, display, directional, direction_scan_deg, "Aluminum Plate")
    result.update(
        {
            "thickness_mm": thickness * 1e3,
            "numelem": numelem,
            "material_matrix": c,
            "density": density,
        }
    )
    return result


def _run_laminate_config(config: dict, freq_hz: np.ndarray, omega: np.ndarray, direction_scan_deg: np.ndarray, progress: ProgressCallback) -> dict:
    lam = config["laminate"]
    stack = np.asarray(lam["stack"], dtype=float)
    layer_thickness_mm = stack[:, 0]
    layer_angle_deg = stack[:, 1]
    num_layers = layer_thickness_mm.size

    if stack.shape[1] >= 3:
        elements_per_layer = stack[:, 2]
    else:
        elements_per_layer = np.full(num_layers, lam["defaultElementsPerLayer"])
    elements_per_layer = _positive_integer_vector(elements_per_layer, num_layers, "elements_per_layer")
    layer_density = np.full(num_layers, float(lam["density"]))
    layer_damping = np.full(num_layers, float(lam["dampingRatio"]))
    layer_stiffness = expand_layer_stiffness(lam["stiffnessGPa"], num_layers)

    if config["direction"]["mode"] == "multi":
        n_dir = direction_scan_deg.size
        workers = min(int(config["solver"].get("directionWorkers", 1)), int(n_dir))
        if workers > 1:
            directional = _solve_laminate_directions_parallel(
                direction_scan_deg,
                layer_angle_deg,
                layer_thickness_mm,
                elements_per_layer,
                layer_stiffness,
                layer_density,
                layer_damping,
                freq_hz,
                omega,
                config["solver"],
                config["frequency"],
                workers,
                progress,
            )
        else:
            directional = []
            for direction_id, angle in enumerate(direction_scan_deg, start=1):
                prefix = f"Direction {direction_id}/{n_dir} ({angle:.6g} deg)"
                item = _solve_laminate_direction(
                    float(angle),
                    layer_angle_deg,
                    layer_thickness_mm,
                    elements_per_layer,
                    layer_stiffness,
                    layer_density,
                    layer_damping,
                    freq_hz,
                    omega,
                    config["solver"],
                    config["frequency"],
                    lambda frac, msg, direction_id=direction_id, prefix=prefix: report_progress(
                        progress, (direction_id - 1 + frac) / n_dir, f"{prefix}: {msg}"
                    ),
                )
                directional.append(item)
        display_idx = int(np.argmin(np.abs(direction_scan_deg - config["direction"]["displayDeg"])))
        display = directional[display_idx]
    else:
        display = _solve_laminate_direction(
            config["direction"]["displayDeg"],
            layer_angle_deg,
            layer_thickness_mm,
            elements_per_layer,
            layer_stiffness,
            layer_density,
            layer_damping,
            freq_hz,
            omega,
            config["solver"],
            config["frequency"],
            lambda frac, msg: report_progress(progress, frac, f"Direction {config['direction']['displayDeg']:.6g} deg: {msg}"),
        )
        directional = [display]

    result = _pack_safe_result(config, display, directional, direction_scan_deg, "Laminated Composite")
    result.update(
        {
            "total_thickness_mm": float(np.sum(layer_thickness_mm)),
            "num_layers": int(num_layers),
            "laminate_stack": stack,
            "layer_thickness_mm": layer_thickness_mm,
            "layer_angle_deg": layer_angle_deg,
            "layer_density": layer_density,
            "layer_damping_ratio": layer_damping,
            "elements_per_layer": elements_per_layer,
            "single_ply_stiffness_gpa": lam["stiffnessGPa"],
            "layer_stiffness_global_pa": display.get("layer_stiffness_global_pa"),
            "elem_layer_id": display.get("elem_layer_id"),
        }
    )
    return result


def _pack_safe_result(config: dict, display: dict, directional: list[dict], direction_scan_deg: np.ndarray, title_prefix: str) -> dict:
    if config["direction"]["mode"] == "multi":
        directional = [attach_mode_classification(item) for item in directional]
        display_idx = int(np.argmin(np.abs(np.asarray([item["direction_deg"] for item in directional], dtype=float) - display["direction_deg"])))
        display = directional[display_idx]
        polar = build_polar_data(
            directional,
            direction_scan_deg,
            config["direction"]["polarFrequencyKHz"],
            config["direction"]["polarModeIds"],
            config["direction"]["polarGroupVelocityUseAbsolute"],
            config["direction"]["polarSymmetry"],
        )
    else:
        display = attach_mode_classification(display)
        directional = [display]
        polar = None

    result = dict(display)
    result.update(
        {
            "config": config,
            "title_prefix": title_prefix,
            "material_type": config["materialType"],
            "solve_mode": config["direction"]["mode"],
            "display_direction_deg": display["direction_deg"],
            "direction_scan_deg": direction_scan_deg,
            "polar_frequency_khz": config["direction"]["polarFrequencyKHz"],
            "polar_mode_ids": config["direction"]["polarModeIds"],
            "polar_data": polar,
            "directional_results": directional,
            "frequency_hz": display["frequency_hz_matrix"],
            "wave_number_rad_per_m": display["wave_number_rad_per_m"],
            "phase_velocity_m_per_s": display["phase_velocity_m_per_s"],
            "group_velocity_m_per_s": display["group_velocity_m_per_s"],
            "wave_number_all": display["wave_number_all"],
            "mode_shape_displacement": display["mode_shape_displacement"],
            "coordz": display["coordz"],
        }
    )
    return result


def attach_mode_classification(result: dict) -> dict:
    info = classify_modes(result)
    result = dict(result)
    result["mode_classification"] = info["rows"]
    result["mode_labels"] = info["mode_labels"]
    result["mode_families"] = info["mode_families"]
    result["mode_point_labels"] = info["mode_point_labels"]
    result["mode_point_orders"] = info["mode_point_orders"]
    result["mode_backward_mask"] = info["mode_backward_mask"]
    return result


def isotropic_stiffness(young_pa: float, poisson: float) -> np.ndarray:
    nu = float(poisson)
    factor = float(young_pa) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return factor * np.array(
        [
            [1 - nu, nu, nu, 0, 0, 0],
            [nu, 1 - nu, nu, 0, 0, 0],
            [nu, nu, 1 - nu, 0, 0, 0],
            [0, 0, 0, (1 - 2 * nu) / 2, 0, 0],
            [0, 0, 0, 0, (1 - 2 * nu) / 2, 0],
            [0, 0, 0, 0, 0, (1 - 2 * nu) / 2],
        ],
        dtype=np.complex128,
    )


def build_plate_model(thickness_m: float, numelem: int, stiffness: np.ndarray, density: float) -> PlateModel:
    coordz = np.zeros((numelem, 3), dtype=float)
    c_elem = np.zeros((6, 6, numelem), dtype=np.complex128)
    rho_elem = np.full(numelem, float(density), dtype=float)
    elem_thickness = float(thickness_m) / numelem
    for elem in range(numelem):
        z0 = elem * elem_thickness
        z1 = z0 + 0.5 * elem_thickness
        z2 = (elem + 1) * elem_thickness
        coordz[elem, :] = [z0, z1, z2]
        c_elem[:, :, elem] = stiffness
    return PlateModel(coordz, c_elem, rho_elem)


def expand_layer_stiffness(stiffness_gpa: np.ndarray, num_layers: int) -> np.ndarray:
    c = np.asarray(stiffness_gpa, dtype=float)
    if c.ndim == 2 and c.shape == (6, 6):
        return np.repeat(c[:, :, None], num_layers, axis=2)
    if c.ndim == 3 and c.shape[:2] == (6, 6) and c.shape[2] == num_layers:
        return c
    raise ValueError("Stiffness input must be 6-by-6 or 6-by-6-by-num_layers.")


def build_laminate_model(
    layer_thickness_mm: np.ndarray,
    elements_per_layer: np.ndarray,
    layer_stiffness_gpa: np.ndarray,
    layer_density: np.ndarray,
    layer_damping_ratio: np.ndarray,
    layer_angle_deg: np.ndarray,
) -> PlateModel:
    num_layers = len(layer_thickness_mm)
    total_elements = int(np.sum(elements_per_layer))
    coordz = np.zeros((total_elements, 3), dtype=float)
    c_elem = np.zeros((6, 6, total_elements), dtype=np.complex128)
    rho_elem = np.zeros(total_elements, dtype=float)
    elem_layer_id = np.zeros(total_elements, dtype=int)
    layer_stiffness_global = np.zeros((6, 6, num_layers), dtype=np.complex128)

    z_bottom = 0.0
    elem_id = 0
    for layer_id in range(num_layers):
        layer_thickness = float(layer_thickness_mm[layer_id]) * 1.0e-3
        layer_elements = int(elements_per_layer[layer_id])
        elem_thickness = layer_thickness / layer_elements
        c_local = layer_stiffness_gpa[:, :, layer_id] * 1.0e9
        c_global = rotate_stiffness_about_z(c_local, float(layer_angle_deg[layer_id]))
        c_global = c_global + 1j * float(layer_damping_ratio[layer_id]) * c_global
        layer_stiffness_global[:, :, layer_id] = c_global
        for local_elem in range(layer_elements):
            z0 = z_bottom + local_elem * elem_thickness
            z1 = z0 + 0.5 * elem_thickness
            z2 = z_bottom + (local_elem + 1) * elem_thickness
            coordz[elem_id, :] = [z0, z1, z2]
            c_elem[:, :, elem_id] = c_global
            rho_elem[elem_id] = float(layer_density[layer_id])
            elem_layer_id[elem_id] = layer_id + 1
            elem_id += 1
        z_bottom += layer_thickness
    return PlateModel(coordz, c_elem, rho_elem, elem_layer_id, layer_stiffness_global)


def rotate_stiffness_about_z(c_local: np.ndarray, theta_deg: float) -> np.ndarray:
    theta = np.deg2rad(theta_deg)
    m = np.cos(theta)
    n = np.sin(theta)
    t = np.array(
        [
            [m**2, n**2, 0, 0, 0, 2 * m * n],
            [n**2, m**2, 0, 0, 0, -2 * m * n],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, m, -n, 0],
            [0, 0, 0, n, m, 0],
            [-m * n, m * n, 0, 0, 0, m**2 - n**2],
        ],
        dtype=float,
    )
    c_global = np.linalg.solve(t, np.asarray(c_local, dtype=np.complex128)) @ np.linalg.inv(t.T)
    return 0.5 * (c_global + c_global.T)


def _solve_aluminum_direction(
    direction_deg: float,
    thickness: float,
    numelem: int,
    c: np.ndarray,
    density: float,
    freq_hz: np.ndarray,
    omega: np.ndarray,
    solver: dict,
    frequency_config: dict,
    progress: ProgressCallback,
) -> dict:
    model = build_plate_model(thickness, numelem, c, density)
    result = solve_safe_plate(freq_hz, omega, model, solver, progress, frequency_config)
    result.update({"direction_deg": float(direction_deg)})
    return result


def _solve_laminate_direction(
    direction_deg: float,
    reference_layer_angle_deg: np.ndarray,
    layer_thickness_mm: np.ndarray,
    elements_per_layer: np.ndarray,
    layer_stiffness_gpa: np.ndarray,
    layer_density: np.ndarray,
    layer_damping_ratio: np.ndarray,
    freq_hz: np.ndarray,
    omega: np.ndarray,
    solver: dict,
    frequency_config: dict,
    progress: ProgressCallback,
) -> dict:
    effective_angles = np.asarray(reference_layer_angle_deg, dtype=float) - float(direction_deg)
    model = build_laminate_model(
        layer_thickness_mm,
        elements_per_layer,
        layer_stiffness_gpa,
        layer_density,
        layer_damping_ratio,
        effective_angles,
    )
    result = solve_safe_plate(freq_hz, omega, model, solver, progress, frequency_config)
    result.update(
        {
            "direction_deg": float(direction_deg),
            "effective_layer_angle_deg": effective_angles,
            "layer_stiffness_global_pa": model.layer_stiffness_global_pa,
            "elem_layer_id": model.elem_layer_id,
        }
    )
    return result


def _solve_laminate_directions_parallel(
    direction_scan_deg: np.ndarray,
    reference_layer_angle_deg: np.ndarray,
    layer_thickness_mm: np.ndarray,
    elements_per_layer: np.ndarray,
    layer_stiffness_gpa: np.ndarray,
    layer_density: np.ndarray,
    layer_damping_ratio: np.ndarray,
    freq_hz: np.ndarray,
    omega: np.ndarray,
    solver: dict,
    frequency_config: dict,
    workers: int,
    progress: ProgressCallback,
) -> list[dict]:
    n_dir = int(direction_scan_deg.size)
    directional: list[dict | None] = [None] * n_dir
    progress_by_direction = np.zeros(n_dir, dtype=float)
    lock = Lock()

    def update_progress(direction_idx: int, frac: float, msg: str) -> None:
        with lock:
            progress_by_direction[direction_idx] = float(np.clip(frac, 0.0, 1.0))
            total = float(np.mean(progress_by_direction))
        prefix = f"Direction {direction_idx + 1}/{n_dir} ({direction_scan_deg[direction_idx]:.6g} deg)"
        report_progress(progress, total, f"{prefix}: {msg}")

    worker_args = [
        (
            direction_idx,
            float(angle),
            reference_layer_angle_deg,
            layer_thickness_mm,
            elements_per_layer,
            layer_stiffness_gpa,
            layer_density,
            layer_damping_ratio,
            freq_hz,
            omega,
            solver,
            frequency_config,
        )
        for direction_idx, angle in enumerate(direction_scan_deg)
    ]

    report_progress(progress, 0.0, f"Starting {n_dir} directions with {workers} workers...")
    try:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            futures = [executor.submit(_solve_laminate_direction_process_worker, args) for args in worker_args]
            for future in as_completed(futures):
                direction_idx, item = future.result()
                directional[direction_idx] = item
                update_progress(direction_idx, 1.0, "complete")
    except Exception as exc:
        report_progress(progress, 0.0, f"Process workers unavailable ({exc}); falling back to serial directions...")
        directional = [None] * n_dir
        progress_by_direction[:] = 0.0
        for args in worker_args:
            direction_idx, item = _solve_laminate_direction_thread_worker(
                args,
                lambda frac, msg, direction_idx=args[0]: update_progress(direction_idx, frac, msg),
            )
            directional[direction_idx] = item
            update_progress(direction_idx, 1.0, "complete")

    return [item for item in directional if item is not None]


def _solve_laminate_direction_process_worker(args: tuple) -> tuple[int, dict]:
    return _solve_laminate_direction_thread_worker(args, None, limit_blas_threads=True)


def _solve_laminate_direction_thread_worker(
    args: tuple,
    progress: ProgressCallback = None,
    limit_blas_threads: bool = False,
) -> tuple[int, dict]:
    (
        direction_idx,
        angle,
        reference_layer_angle_deg,
        layer_thickness_mm,
        elements_per_layer,
        layer_stiffness_gpa,
        layer_density,
        layer_damping_ratio,
        freq_hz,
        omega,
        solver,
        frequency_config,
    ) = args

    def solve() -> dict:
        return _solve_laminate_direction(
            float(angle),
            np.asarray(reference_layer_angle_deg, dtype=float),
            np.asarray(layer_thickness_mm, dtype=float),
            np.asarray(elements_per_layer, dtype=int),
            np.asarray(layer_stiffness_gpa, dtype=float),
            np.asarray(layer_density, dtype=float),
            np.asarray(layer_damping_ratio, dtype=float),
            np.asarray(freq_hz, dtype=float),
            np.asarray(omega, dtype=float),
            dict(solver),
            dict(frequency_config),
            progress,
        )

    if limit_blas_threads:
        try:
            from threadpoolctl import threadpool_limits

            with threadpool_limits(limits=1, user_api="blas"):
                return int(direction_idx), solve()
        except Exception:
            pass
    return int(direction_idx), solve()


def solve_safe_plate(
    freq_hz: np.ndarray,
    omega: np.ndarray,
    model: PlateModel,
    solver: dict,
    progress: ProgressCallback = None,
    frequency_config: dict | None = None,
) -> dict:
    del frequency_config
    return _solve_safe_plate_on_grid(freq_hz, omega, model, solver, progress)


def _solve_safe_plate_on_grid(freq_hz: np.ndarray, omega: np.ndarray, model: PlateModel, solver: dict, progress: ProgressCallback = None) -> dict:
    k1, k2, k3, mass = assemble_global_matrices(model)
    ndof = k2.shape[0]
    dim = 2 * ndof
    k1_work = np.asarray(k1, dtype=np.complex128)
    k2_work = np.asarray(k2, dtype=np.complex128)
    k3_work = np.asarray(k3, dtype=np.complex128)
    mass_work = np.asarray(mass, dtype=np.complex128)
    a_base = np.zeros((dim, dim), dtype=np.complex128, order="F")
    b_base = np.zeros((dim, dim), dtype=np.complex128, order="F")
    a_base[ndof:, ndof:] = 1j * k2_work
    b_base[ndof:, ndof:] = -k3_work
    eig_solver = "complex_matlab_linearization"
    num_freq = freq_hz.size
    wave_number_all = np.full((num_freq, dim), np.nan + 0j, dtype=np.complex128)
    mode_shapes_raw = np.full((ndof, dim, num_freq), np.nan + 0j, dtype=np.complex128)

    for freq_id, om in enumerate(omega):
        dyn = k1_work - (om**2) * mass_work
        a = a_base.copy(order="F")
        b = b_base.copy(order="F")
        a[:ndof, ndof:] = dyn
        a[ndof:, :ndof] = dyn
        b[:ndof, :ndof] = dyn
        vals, vecs = generalized_eig(a, b)
        wave_number_all[freq_id, :] = vals
        mode_shapes_raw[:, :, freq_id] = vecs[:ndof, :]
        report_progress(progress, 0.92 * (freq_id + 1) / num_freq, f"frequency {freq_id + 1}/{num_freq} ({freq_hz[freq_id] / 1e3:.6g} kHz)")

    report_progress(progress, 0.94, "Tracing modes...")
    wave_number_all[~np.isfinite(wave_number_all)] = 0.0
    wave_number, root_index, mode_shape_d = trace_modes(
        wave_number_all,
        mode_shapes_raw,
        freq_hz,
        omega,
        solver["minRealWavenumber"],
        solver["angleThresholdDeg"],
        solver["matchTolerance"],
        lambda frac, msg: report_progress(progress, 0.94 + 0.04 * frac, msg),
    )

    report_progress(progress, 0.98, "Computing phase velocity...")
    with np.errstate(divide="ignore", invalid="ignore"):
        phase_velocity = omega[:, None] / wave_number
    phase_velocity[~np.isfinite(phase_velocity)] = np.nan
    freq_matrix = np.tile(freq_hz[:, None], (1, wave_number.shape[1]))
    freq_matrix[~np.isfinite(wave_number)] = np.nan
    group_velocity = compute_group_velocity(omega, wave_number)
    report_progress(progress, 1.0, "Direction solve complete.")

    return {
        "frequency_vector_hz": freq_hz,
        "frequency_hz_matrix": freq_matrix,
        "wave_number_rad_per_m": wave_number,
        "root_index": root_index,
        "phase_velocity_m_per_s": phase_velocity,
        "group_velocity_m_per_s": group_velocity,
        "wave_number_all": wave_number_all,
        "mode_shape_displacement": mode_shape_d,
        "eigen_solver": eig_solver,
        "element_stiffness_pa": model.stiffness,
        "rho_elem": model.density,
        "coordz": model.coordz,
    }


def solve_safe_plate_adaptive(
    coarse_freq_hz: np.ndarray,
    model: PlateModel,
    solver: dict,
    frequency_config: dict,
    progress: ProgressCallback,
) -> dict:
    coarse_omega = 2.0 * np.pi * coarse_freq_hz
    report_progress(progress, 0.0, "Adaptive frequency: coarse solve...")
    coarse = _solve_safe_plate_on_grid(
        coarse_freq_hz,
        coarse_omega,
        model,
        solver,
        lambda frac, msg: report_progress(progress, 0.35 * frac, f"Adaptive coarse: {msg}"),
    )
    final_freq_hz, adaptive_info = build_adaptive_frequency_grid(coarse, frequency_config, solver)
    if final_freq_hz.size == coarse_freq_hz.size and np.allclose(final_freq_hz, coarse_freq_hz):
        coarse["frequency_sampling_info"] = adaptive_info
        report_progress(progress, 1.0, "Adaptive frequency: coarse grid accepted.")
        return coarse

    report_progress(
        progress,
        0.35,
        f"Adaptive frequency: final solve with {final_freq_hz.size} points...",
    )
    final = _solve_safe_plate_on_grid(
        final_freq_hz,
        2.0 * np.pi * final_freq_hz,
        model,
        solver,
        lambda frac, msg: report_progress(progress, 0.35 + 0.65 * frac, f"Adaptive final: {msg}"),
    )
    final["frequency_sampling_info"] = adaptive_info
    final["coarse_frequency_vector_hz"] = coarse_freq_hz
    return final


def build_adaptive_frequency_grid(coarse_result: dict, frequency_config: dict, solver: dict) -> tuple[np.ndarray, dict]:
    coarse_hz = np.asarray(coarse_result["frequency_vector_hz"], dtype=float).reshape(-1)
    fine_step_hz = float(frequency_config["stepKHz"]) * 1.0e3
    end_hz = float(frequency_config["endKHz"]) * 1.0e3
    if coarse_hz.size < 3 or fine_step_hz <= 0.0:
        return coarse_hz, {"mode": "adaptive", "reason": "coarse grid too small"}

    intervals = adaptive_refinement_intervals(coarse_result, solver, str(frequency_config.get("adaptiveLevel", "balanced")).lower())
    points = [coarse_hz]
    low_end = min(float(np.min(coarse_hz)), end_hz)
    if low_end > fine_step_hz:
        points.append(np.arange(fine_step_hz, low_end + 0.5 * fine_step_hz, fine_step_hz))
    for idx in np.where(intervals)[0]:
        start = float(coarse_hz[idx])
        stop = float(coarse_hz[idx + 1])
        if stop <= start:
            continue
        points.append(np.arange(start, stop + 0.5 * fine_step_hz, fine_step_hz))
    final_hz = np.unique(np.concatenate(points))
    final_hz = final_hz[(final_hz > 0.0) & (final_hz <= end_hz + 1e-9)]
    if final_hz.size < 3:
        final_hz = build_frequency_vector(float(frequency_config["stepKHz"]), float(frequency_config["endKHz"]))
    info = {
        "mode": "adaptive",
        "level": str(frequency_config.get("adaptiveLevel", "balanced")).lower(),
        "fine_step_khz": float(frequency_config["stepKHz"]),
        "coarse_step_khz": float(frequency_config["adaptiveCoarseStepKHz"]),
        "coarse_points": int(coarse_hz.size),
        "final_points": int(final_hz.size),
        "refined_intervals": int(np.sum(intervals)),
        "refined_interval_indices": np.where(intervals)[0].astype(int),
    }
    return final_hz, info


def adaptive_refinement_intervals(coarse_result: dict, solver: dict, level: str) -> np.ndarray:
    wave = np.real(np.asarray(coarse_result["wave_number_rad_per_m"]))
    group = np.real(np.asarray(coarse_result["group_velocity_m_per_s"]))
    num_freq = wave.shape[0]
    refine = np.zeros(max(0, num_freq - 1), dtype=bool)
    if refine.size == 0:
        return refine
    params = {
        "fast": {"curv": 0.22, "jump": 0.80, "gap": 1.0, "pad": 0},
        "balanced": {"curv": 0.14, "jump": 0.55, "gap": 1.5, "pad": 1},
        "accurate": {"curv": 0.09, "jump": 0.38, "gap": 2.2, "pad": 2},
    }.get(level, {"curv": 0.14, "jump": 0.55, "gap": 1.5, "pad": 1})
    match_tolerance = float(solver.get("matchTolerance", 80.0))

    valid = np.isfinite(wave)
    births = valid[:-1, :] != valid[1:, :]
    refine |= np.any(births, axis=1)

    for mode_id in range(wave.shape[1]):
        mode_valid = valid[:, mode_id]
        rows = np.where(mode_valid)[0]
        if rows.size >= 3:
            values = wave[rows, mode_id]
            second = np.abs(values[2:] - 2.0 * values[1:-1] + values[:-2])
            first = np.abs(values[2:] - values[:-2])
            scale = np.maximum(first, np.maximum(match_tolerance, 0.03 * np.maximum(np.abs(values[1:-1]), 1.0)))
            curved = np.where(second / scale > params["curv"])[0] + 1
            for local in curved:
                center = int(rows[local])
                refine[max(0, center - 1) : min(refine.size, center + 1)] = True

        group_valid = np.isfinite(group[:, mode_id])
        common = np.where(mode_valid & group_valid)[0]
        if common.size >= 2:
            g = group[common, mode_id]
            sign_change = common[1:][g[:-1] * g[1:] <= 0.0]
            for row in sign_change:
                refine[max(0, int(row) - 1) : min(refine.size, int(row) + 1)] = True
            jump = np.abs(np.diff(g))
            scale = np.maximum(np.maximum(np.abs(g[:-1]), np.abs(g[1:])), 1.0)
            abrupt = np.where(jump / scale > params["jump"])[0]
            for local in abrupt:
                left = int(common[local])
                refine[max(0, left - 1) : min(refine.size, left + 2)] = True

    for row in range(num_freq - 1):
        active = np.where(valid[row, :] & valid[row + 1, :])[0]
        if active.size < 2:
            continue
        left = wave[row, active]
        right = wave[row + 1, active]
        diff_left = left[:, None] - left[None, :]
        diff_right = right[:, None] - right[None, :]
        gap = np.minimum(np.abs(diff_left), np.abs(diff_right))
        magnitude = np.maximum.reduce(
            [
                np.maximum(np.abs(left)[:, None], np.abs(left)[None, :]),
                np.maximum(np.abs(right)[:, None], np.abs(right)[None, :]),
                np.ones((active.size, active.size)),
            ]
        )
        close = gap <= np.maximum(params["gap"] * 0.55 * match_tolerance, 0.025 * magnitude)
        crossing = diff_left * diff_right <= 0.0
        if np.any(np.triu(close & crossing, 1)):
            refine[row] = True

    pad = int(params["pad"])
    if pad > 0 and np.any(refine):
        padded = refine.copy()
        for idx in np.where(refine)[0]:
            padded[max(0, idx - pad) : min(refine.size, idx + pad + 1)] = True
        refine = padded
    return refine


def normalize_mode_shape_columns(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.complex128).copy()
    norms = np.linalg.norm(out, axis=0)
    good = np.isfinite(norms) & (norms > np.finfo(float).eps)
    out[:, good] /= norms[good]
    return out


def matrices_are_effectively_real(*matrices: np.ndarray) -> bool:
    max_real = 1.0
    max_imag = 0.0
    for matrix in matrices:
        values = np.asarray(matrix)
        max_real = max(max_real, float(np.max(np.abs(np.real(values)))))
        max_imag = max(max_imag, float(np.max(np.abs(np.imag(values)))))
    return max_imag <= 1.0e-13 * max_real


def generalized_eig(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.linalg import eig
    except ModuleNotFoundError as exc:
        raise RuntimeError("scipy is required for the SAFE generalized eigenvalue solve.") from exc
    vals, vecs = eig(a, b, check_finite=False, overwrite_a=True, overwrite_b=True)
    return vals, vecs


def assemble_global_matrices(model: PlateModel) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ndof = 3 * model.numnodes
    k1 = np.zeros((ndof, ndof), dtype=np.complex128)
    k2 = np.zeros((ndof, ndof), dtype=np.complex128)
    k3 = np.zeros((ndof, ndof), dtype=np.complex128)
    mass = np.zeros((ndof, ndof), dtype=np.complex128)
    for elem_id in range(model.numelem):
        indices = np.arange(6 * elem_id, 6 * elem_id + 9)
        e_k1, e_k2, e_k3, e_mass = element_matrices(
            model.stiffness[:, :, elem_id], model.density[elem_id], model.coordz[elem_id, :]
        )
        ix = np.ix_(indices, indices)
        k1[ix] += e_k1
        k2[ix] += e_k2
        k3[ix] += e_k3
        mass[ix] += e_mass
    return k1, k2, k3, mass


LX = np.array(
    [
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
    ],
    dtype=float,
)

LZ = np.array(
    [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ],
    dtype=float,
)


def element_matrices(c: np.ndarray, density: float, coordz_elem: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gauss_points = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    gauss_weights = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    k1 = np.zeros((9, 9), dtype=np.complex128)
    k2 = np.zeros((9, 9), dtype=np.complex128)
    k3 = np.zeros((9, 9), dtype=np.complex128)
    mass = np.zeros((9, 9), dtype=np.complex128)

    for local, weight in zip(gauss_points, gauss_weights):
        jac, shape, dshape = shape_quad(local, coordz_elem)
        const = jac * weight
        dn_dz_local = np.array(
            [
                [dshape[0], 0, 0, dshape[1], 0, 0, dshape[2], 0, 0],
                [0, dshape[0], 0, 0, dshape[1], 0, 0, dshape[2], 0],
                [0, 0, dshape[0], 0, 0, dshape[1], 0, 0, dshape[2]],
            ],
            dtype=float,
        )
        nmat = np.array(
            [
                [shape[0], 0, 0, shape[1], 0, 0, shape[2], 0, 0],
                [0, shape[0], 0, 0, shape[1], 0, 0, shape[2], 0],
                [0, 0, shape[0], 0, 0, shape[1], 0, 0, shape[2]],
            ],
            dtype=float,
        )
        b1 = LZ @ ((1.0 / jac) * dn_dz_local)
        b2 = LX @ nmat
        k1 += b1.T @ c @ b1 * const
        k2 += (b1.T @ c @ b2 - b2.T @ c @ b1) * const
        k3 += b2.T @ c @ b2 * const
        mass += nmat.T @ (density * nmat) * const
    return k1, k2, k3, mass


def shape_quad(local: float, coordz_elem: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    l = float(local)
    shape = np.array([0.5 * l * (l - 1.0), -(l + 1.0) * (l - 1.0), 0.5 * (l + 1.0) * l], dtype=float)
    dshape = np.array([l - 0.5, -2.0 * l, l + 0.5], dtype=float)
    jac = float(dshape @ np.asarray(coordz_elem, dtype=float).reshape(3))
    return jac, shape, dshape


def trace_modes(
    wave_number_all: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    omega: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
    match_tolerance: float,
    progress: ProgressCallback = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del omega
    num_freq = wave_number_all.shape[0]
    ndof = mode_shapes_raw.shape[0]
    if num_freq < 3:
        raise ValueError("At least three frequency points are required for mode tracing.")

    freq_step_hz = float(np.nanmedian(np.diff(freq_hz)))
    if not np.isfinite(freq_step_hz) or freq_step_hz <= 0:
        freq_step_hz = 1.0
    max_missing_points = max(4, round(8e3 / freq_step_hz))
    max_bridge_gap_points = max(3, round(8e3 / freq_step_hz))
    max_merge_gap_points = max(4, round(12e3 / freq_step_hz))
    min_branch_points = max(2, round(2e3 / freq_step_hz))
    max_assignment_cost = 1.25
    strong_mac = 0.70

    wave_number = np.empty((num_freq, 0), dtype=np.complex128)
    root_index = np.empty((num_freq, 0), dtype=float)
    branch_histories: list[list[tuple[int, float]]] = []
    last_seen = np.empty(0, dtype=int)
    found_any = False

    report_progress(progress, 0.02, "Tracing modes: assigning roots...")
    progress_stride = max(1, num_freq // 20)
    for freq_id in range(num_freq):
        current_roots, current_indices = propagating_roots(
            wave_number_all[freq_id, :],
            min_real_wavenumber,
            angle_threshold_deg,
        )
        used_root = np.zeros(current_roots.size, dtype=bool)
        current_shapes = mode_shapes_raw[:, current_indices, freq_id] if current_indices.size else np.empty((ndof, 0))
        if last_seen.size:
            active_modes = np.where((last_seen >= 0) & ((freq_id - last_seen - 1) <= max_missing_points))[0]
        else:
            active_modes = np.array([], dtype=int)

        if active_modes.size and current_roots.size:
            cost_matrix = np.full((active_modes.size, current_roots.size), np.inf, dtype=float)
            for active_pos, mode_id in enumerate(active_modes):
                guess, last_idx, last_value, last_slope = branch_tracking_state_from_history(branch_histories[mode_id], freq_id)
                if not np.isfinite(guess):
                    continue
                previous_shape = branch_shape_at(mode_shapes_raw, root_index, last_idx, mode_id)
                gap_points = max(1, freq_id - int(last_idx))
                tolerance = branch_match_tolerance(
                    guess, last_value, last_slope, current_roots, match_tolerance, gap_points
                )
                for root_pos, candidate in enumerate(current_roots):
                    dk = abs(candidate - guess)
                    mac = modal_assurance(previous_shape, current_shapes[:, root_pos])
                    gate_by_k = dk <= tolerance
                    gate_by_shape = np.isfinite(mac) and mac >= strong_mac and dk <= 2.5 * tolerance
                    if not (gate_by_k or gate_by_shape):
                        continue
                    wave_cost = dk / max(tolerance, np.finfo(float).eps)
                    shape_cost = 1.0 - mac if np.isfinite(mac) else 0.40
                    slope_cost = slope_change_cost(candidate, last_value, last_slope, gap_points, match_tolerance)
                    cost_matrix[active_pos, root_pos] = (
                        0.55 * wave_cost
                        + 0.35 * shape_cost
                        + 0.10 * slope_cost
                    )

            for active_pos, root_pos in greedy_assign(cost_matrix, max_assignment_cost):
                mode_id = active_modes[active_pos]
                wave_number[freq_id, mode_id] = current_roots[root_pos]
                root_index[freq_id, mode_id] = current_indices[root_pos]
                update_branch_history(branch_histories, last_seen, mode_id, freq_id, current_roots[root_pos])
                used_root[root_pos] = True
                found_any = True

        if current_roots.size and np.any(~used_root):
            new_roots = current_roots[~used_root]
            new_indices = current_indices[~used_root]
            old_modes = wave_number.shape[1]
            new_modes = new_roots.size
            wave_number = np.column_stack([wave_number, np.full((num_freq, new_modes), np.nan + 0j)])
            root_index = np.column_stack([root_index, np.full((num_freq, new_modes), np.nan)])
            wave_number[freq_id, old_modes : old_modes + new_modes] = new_roots
            root_index[freq_id, old_modes : old_modes + new_modes] = new_indices
            branch_histories.extend([[(freq_id, float(np.real(value)))] for value in new_roots])
            last_seen = np.r_[last_seen, np.full(new_modes, freq_id, dtype=int)]
            found_any = True
        if freq_id % progress_stride == 0 or freq_id == num_freq - 1:
            report_progress(progress, 0.02 + 0.48 * (freq_id + 1) / num_freq, f"Tracing modes: assigning roots {freq_id + 1}/{num_freq}...")

    if not found_any:
        raise RuntimeError("No propagating modes were found in the selected frequency range.")

    wave_number[np.real(wave_number) <= min_real_wavenumber] = np.nan
    wave_number[~np.isfinite(wave_number)] = np.nan
    report_progress(progress, 0.54, "Tracing modes: merging branch fragments...")
    wave_number, root_index = merge_branch_fragments(
        wave_number,
        root_index,
        mode_shapes_raw,
        match_tolerance,
        max_merge_gap_points,
    )
    report_progress(progress, 0.64, "Tracing modes: bridging short gaps...")
    wave_number, root_index = bridge_short_gaps(
        wave_number,
        root_index,
        wave_number_all,
        mode_shapes_raw,
        min_real_wavenumber,
        angle_threshold_deg,
        match_tolerance,
        max_bridge_gap_points,
    )
    report_progress(progress, 0.82, "Tracing modes: cleaning branches...")
    wave_number, root_index = remove_duplicate_assignments(wave_number, root_index)
    wave_number, root_index = discard_short_branches(wave_number, root_index, min_branch_points)

    mode_shape_d = assemble_traced_mode_shapes(mode_shapes_raw, root_index, wave_number)
    report_progress(progress, 1.0, "Tracing modes complete.")
    return wave_number, root_index, mode_shape_d


def propagating_roots(row: np.ndarray, min_real_wavenumber: float, angle_threshold_deg: float) -> tuple[np.ndarray, np.ndarray]:
    row = np.asarray(row, dtype=np.complex128).reshape(-1)
    with np.errstate(invalid="ignore"):
        angle_deg = np.angle(row) / np.pi * 180.0
    mask = (np.real(row) > min_real_wavenumber) & (np.abs(angle_deg) < angle_threshold_deg)
    indices = np.where(mask)[0]
    roots = np.real(row[mask]).astype(float)
    order = np.argsort(roots)
    return roots[order], indices[order]


def build_propagating_root_cache(
    wave_number_all: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        propagating_roots(wave_number_all[freq_id, :], min_real_wavenumber, angle_threshold_deg)
        for freq_id in range(wave_number_all.shape[0])
    ]


def _finite_complex_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(np.real(values)) & np.isfinite(np.imag(values))


def active_branch_indices(wave_number: np.ndarray, freq_id: int, max_missing_points: int) -> np.ndarray:
    if freq_id <= 0 or wave_number.size == 0:
        return np.array([], dtype=int)
    active: list[int] = []
    for mode_id in range(wave_number.shape[1]):
        previous = np.where(_finite_complex_mask(wave_number[:freq_id, mode_id]))[0]
        if previous.size and (freq_id - previous[-1] - 1) <= max_missing_points:
            active.append(mode_id)
    return np.asarray(active, dtype=int)


def branch_tracking_state(branch_values: np.ndarray, freq_id: int) -> tuple[float, float, float, float]:
    previous = np.where(_finite_complex_mask(branch_values[:freq_id]))[0]
    if previous.size == 0:
        return np.nan, np.nan, np.nan, 0.0
    last_idx = int(previous[-1])
    last_value = float(np.real(branch_values[last_idx]))
    x_valid = previous[max(0, previous.size - 4) :]
    y_valid = np.real(branch_values[x_valid]).astype(float)
    if y_valid.size >= 3:
        guess = pchip_extrapolate(x_valid.astype(float), y_valid, float(freq_id))
    elif y_valid.size == 2:
        guess = float(np.interp(float(freq_id), x_valid.astype(float), y_valid))
        if freq_id > x_valid[-1]:
            slope = (y_valid[-1] - y_valid[-2]) / max(x_valid[-1] - x_valid[-2], np.finfo(float).eps)
            guess = y_valid[-1] + slope * (freq_id - x_valid[-1])
    else:
        guess = last_value
    if y_valid.size >= 2:
        last_slope = float((y_valid[-1] - y_valid[-2]) / max(x_valid[-1] - x_valid[-2], np.finfo(float).eps))
    else:
        last_slope = 0.0
    if not np.isfinite(guess):
        guess = last_value + last_slope * max(1, freq_id - last_idx)
    return float(guess), float(last_idx), last_value, last_slope


def branch_tracking_state_from_history(history: list[tuple[int, float]], freq_id: int) -> tuple[float, float, float, float]:
    if not history:
        return np.nan, np.nan, np.nan, 0.0
    last_idx = int(history[-1][0])
    last_value = float(history[-1][1])
    recent = history[-4:]
    x_valid = np.asarray([item[0] for item in recent], dtype=float)
    y_valid = np.asarray([item[1] for item in recent], dtype=float)
    if y_valid.size >= 3:
        guess = pchip_extrapolate(x_valid, y_valid, float(freq_id))
    elif y_valid.size == 2:
        guess = float(np.interp(float(freq_id), x_valid, y_valid))
        if freq_id > x_valid[-1]:
            slope = (y_valid[-1] - y_valid[-2]) / max(x_valid[-1] - x_valid[-2], np.finfo(float).eps)
            guess = y_valid[-1] + slope * (freq_id - x_valid[-1])
    else:
        guess = last_value
    if y_valid.size >= 2:
        last_slope = float((y_valid[-1] - y_valid[-2]) / max(x_valid[-1] - x_valid[-2], np.finfo(float).eps))
    else:
        last_slope = 0.0
    if not np.isfinite(guess):
        guess = last_value + last_slope * max(1, freq_id - last_idx)
    return float(guess), float(last_idx), last_value, last_slope


def update_branch_history(
    histories: list[list[tuple[int, float]]],
    last_seen: np.ndarray,
    mode_id: int,
    freq_id: int,
    value: complex | float,
) -> None:
    histories[mode_id].append((int(freq_id), float(np.real(value))))
    if len(histories[mode_id]) > 4:
        del histories[mode_id][:-4]
    last_seen[mode_id] = int(freq_id)


def pchip_extrapolate(x: np.ndarray, y: np.ndarray, target: float) -> float:
    direct = pchip_extrapolate_direct(x, y, target)
    if np.isfinite(direct):
        return direct
    try:
        from scipy.interpolate import PchipInterpolator

        return float(PchipInterpolator(x, y, extrapolate=True)(target))
    except Exception:
        coeff = np.polyfit(x, y, min(2, y.size - 1))
        return float(np.polyval(coeff, target))


def pchip_extrapolate_direct(x: np.ndarray, y: np.ndarray, target: float) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size != y.size or x.size < 3:
        return np.nan
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.isfinite(target)):
        return np.nan
    h = np.diff(x)
    if np.any(h <= 0.0):
        return np.nan
    slopes = np.diff(y) / h
    derivatives = np.zeros_like(y)
    derivatives[0] = pchip_endpoint_derivative(h[0], h[1], slopes[0], slopes[1])
    derivatives[-1] = pchip_endpoint_derivative(h[-1], h[-2], slopes[-1], slopes[-2])
    for idx in range(1, x.size - 1):
        left = slopes[idx - 1]
        right = slopes[idx]
        if left == 0.0 or right == 0.0 or np.sign(left) != np.sign(right):
            derivatives[idx] = 0.0
        else:
            w1 = 2.0 * h[idx] + h[idx - 1]
            w2 = h[idx] + 2.0 * h[idx - 1]
            derivatives[idx] = (w1 + w2) / (w1 / left + w2 / right)

    left_x = x[-2]
    width = h[-1]
    t = (float(target) - left_x) / width
    y0 = y[-2]
    y1 = y[-1]
    d0 = derivatives[-2]
    d1 = derivatives[-1]
    h00 = (2.0 * t**3) - (3.0 * t**2) + 1.0
    h10 = t**3 - (2.0 * t**2) + t
    h01 = (-2.0 * t**3) + (3.0 * t**2)
    h11 = t**3 - t**2
    return float(h00 * y0 + h10 * width * d0 + h01 * y1 + h11 * width * d1)


def pchip_endpoint_derivative(h0: float, h1: float, slope0: float, slope1: float) -> float:
    derivative = ((2.0 * h0 + h1) * slope0 - h0 * slope1) / (h0 + h1)
    if np.sign(derivative) != np.sign(slope0):
        return 0.0
    if np.sign(slope0) != np.sign(slope1) and abs(derivative) > abs(3.0 * slope0):
        return float(3.0 * slope0)
    return float(derivative)


def branch_match_tolerance(
    guess: float,
    last_value: float,
    last_slope: float,
    current_roots: np.ndarray,
    match_tolerance: float,
    gap_points: int,
) -> float:
    sorted_roots = np.sort(np.asarray(current_roots, dtype=float).reshape(-1))
    spacing = float(np.median(np.diff(sorted_roots))) if sorted_roots.size >= 2 else np.inf
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = np.inf
    motion_allowance = abs(last_slope) * max(1, gap_points) + 0.5 * match_tolerance
    relative_allowance = 0.03 * max(abs(guess), abs(last_value), 1.0)
    tolerance = max(match_tolerance, motion_allowance, relative_allowance)
    if np.isfinite(spacing):
        tolerance = min(tolerance, max(2.5 * match_tolerance, 0.8 * spacing))
    return float(tolerance)


def slope_change_cost(candidate: float, last_value: float, last_slope: float, gap_points: int, match_tolerance: float) -> float:
    candidate_slope = (candidate - last_value) / max(1, gap_points)
    scale = max(abs(last_slope), abs(candidate_slope), match_tolerance, 1.0)
    return float(min(abs(candidate_slope - last_slope) / scale, 2.0))


def branch_shape_at(mode_shapes_raw: np.ndarray, root_index: np.ndarray, freq_id: float, mode_id: int) -> np.ndarray | None:
    if not np.isfinite(freq_id):
        return None
    freq_i = int(round(freq_id))
    if freq_i < 0 or freq_i >= root_index.shape[0] or mode_id < 0 or mode_id >= root_index.shape[1]:
        return None
    idx = root_index[freq_i, mode_id]
    if not np.isfinite(idx) or idx < 0:
        return None
    return mode_shapes_raw[:, int(round(idx)), freq_i]


def modal_assurance(shape_a: np.ndarray | None, shape_b: np.ndarray | None) -> float:
    if shape_a is None or shape_b is None:
        return np.nan
    a = np.asarray(shape_a, dtype=np.complex128).reshape(-1)
    b = np.asarray(shape_b, dtype=np.complex128).reshape(-1)
    if a.size != b.size or a.size == 0:
        return np.nan
    norm_a = float(np.real(np.vdot(a, a)))
    norm_b = float(np.real(np.vdot(b, b)))
    denom = norm_a * norm_b
    numerator = float(abs(np.vdot(a, b)) ** 2)
    if not (np.isfinite(numerator) and np.isfinite(denom)) or denom <= np.finfo(float).eps:
        return np.nan
    mac = numerator / denom
    return float(np.clip(mac, 0.0, 1.0))


def modal_signature(shape: np.ndarray | None) -> np.ndarray | None:
    """Return displacement-polarization energy signature [Ux, Uy, Uz, plane, sh]."""

    if shape is None:
        return None
    values = np.asarray(shape, dtype=np.complex128).reshape(-1)
    if values.size < 3 or not np.all(np.isfinite(values)):
        return None
    ux = values[0::3]
    uy = values[1::3]
    uz = values[2::3]
    energies = np.array(
        [
            np.sum(np.abs(ux) ** 2),
            np.sum(np.abs(uy) ** 2),
            np.sum(np.abs(uz) ** 2),
        ],
        dtype=float,
    )
    total = float(np.sum(energies))
    if total <= np.finfo(float).eps or not np.isfinite(total):
        return None
    comp = energies / total
    plane = comp[0] + comp[2]
    sh = comp[1]
    return np.r_[comp, plane, sh]


def modal_signature_distance(shape_a: np.ndarray | None, shape_b: np.ndarray | None) -> float:
    sig_a = modal_signature(shape_a)
    sig_b = modal_signature(shape_b)
    return modal_signature_distance_cached(sig_a, sig_b)


def modal_signature_distance_cached(sig_a: np.ndarray | None, sig_b: np.ndarray | None) -> float:
    if sig_a is None or sig_b is None:
        return 0.45
    comp_distance = 0.5 * float(np.sum(np.abs(sig_a[:3] - sig_b[:3])))
    family_distance = abs(float(sig_a[4] - sig_b[4]))
    return float(np.clip(0.55 * comp_distance + 0.45 * family_distance, 0.0, 1.0))


def modal_transition_cost(shape_a: np.ndarray | None, shape_b: np.ndarray | None) -> float:
    mac = modal_assurance(shape_a, shape_b)
    shape_cost = 1.0 - mac if np.isfinite(mac) else 0.45
    signature_cost = modal_signature_distance(shape_a, shape_b)
    return float(0.70 * shape_cost + 0.30 * signature_cost)


def greedy_assign(cost_matrix: np.ndarray, max_cost: float) -> list[tuple[int, int]]:
    matrix = np.array(cost_matrix, copy=True)
    pairs: list[tuple[int, int]] = []
    while matrix.size:
        flat = int(np.nanargmin(matrix))
        best = matrix.reshape(-1)[flat]
        if not np.isfinite(best) or best > max_cost:
            break
        row, col = np.unravel_index(flat, matrix.shape)
        pairs.append((int(row), int(col)))
        matrix[row, :] = np.inf
        matrix[:, col] = np.inf
    return pairs


def merge_branch_fragments(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
    max_merge_gap_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    max_iterations = 3 * max(1, wave_number.shape[1])
    for _ in range(max_iterations):
        best_score = np.inf
        best_target = None
        best_source = None
        num_mode = wave_number.shape[1]
        for target_id in range(num_mode):
            target_valid = np.where(_finite_complex_mask(wave_number[:, target_id]))[0]
            if target_valid.size == 0:
                continue
            target_end = int(target_valid[-1])
            for source_id in range(num_mode):
                if source_id == target_id:
                    continue
                source_valid = np.where(_finite_complex_mask(wave_number[:, source_id]))[0]
                if source_valid.size == 0:
                    continue
                source_start = int(source_valid[0])
                gap_points = source_start - target_end - 1
                if gap_points < 0 or gap_points > max_merge_gap_points:
                    continue
                if np.any(_finite_complex_mask(wave_number[source_valid, target_id])):
                    continue
                guess, last_idx, last_value, last_slope = branch_tracking_state(wave_number[:, target_id], source_start)
                if not np.isfinite(guess):
                    guess = float(np.real(wave_number[target_end, target_id]))
                    last_idx = float(target_end)
                    last_value = guess
                    last_slope = 0.0
                source_value = float(np.real(wave_number[source_start, source_id]))
                tolerance = branch_match_tolerance(
                    guess,
                    last_value,
                    last_slope,
                    np.asarray([source_value]),
                    match_tolerance,
                    max(1, source_start - int(last_idx)),
                )
                dk = abs(source_value - guess)
                target_shape = branch_shape_at(mode_shapes_raw, root_index, target_end, target_id)
                source_shape = branch_shape_at(mode_shapes_raw, root_index, source_start, source_id)
                mac = modal_assurance(target_shape, source_shape)
                shape_cost = 1.0 - mac if np.isfinite(mac) else 0.40
                gate_by_k = dk <= tolerance and (not np.isfinite(mac) or mac >= 0.10 or dk <= 0.35 * tolerance)
                gate_by_shape = np.isfinite(mac) and mac >= 0.75 and dk <= 2.0 * tolerance
                if not (gate_by_k or gate_by_shape):
                    continue
                score = (
                    0.60 * dk / max(tolerance, np.finfo(float).eps)
                    + 0.40 * shape_cost
                    + 0.02 * gap_points
                )
                if score < best_score:
                    best_score = score
                    best_target = target_id
                    best_source = source_id
        if best_target is None or best_source is None or not np.isfinite(best_score):
            break
        source_valid = np.where(_finite_complex_mask(wave_number[:, best_source]))[0]
        no_conflict = ~_finite_complex_mask(wave_number[source_valid, best_target])
        source_valid = source_valid[no_conflict]
        wave_number[source_valid, best_target] = wave_number[source_valid, best_source]
        root_index[source_valid, best_target] = root_index[source_valid, best_source]
        wave_number[:, best_source] = np.nan
        root_index[:, best_source] = np.nan
        wave_number, root_index = drop_empty_branches(wave_number, root_index)
    return wave_number, root_index


def fragment_merge_is_ambiguous(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    target_shape: np.ndarray | None,
    target_id: int,
    source_id: int,
    source_start: int,
    source_value: float,
    match_tolerance: float,
    source_mac: float,
    strong_mac: float,
    ambiguous_mac_gap: float,
) -> bool:
    if target_shape is None or not np.isfinite(source_mac) or source_mac >= strong_mac:
        return False
    close_value = max(match_tolerance, 0.05 * max(abs(source_value), 1.0))
    for other_id in range(wave_number.shape[1]):
        if other_id in (target_id, source_id):
            continue
        if source_start >= wave_number.shape[0] or not _finite_complex_mask(wave_number[source_start, other_id]):
            continue
        other_value = float(np.real(wave_number[source_start, other_id]))
        if abs(other_value - source_value) > close_value:
            continue
        other_shape = branch_shape_at(mode_shapes_raw, root_index, source_start, other_id)
        other_mac = modal_assurance(target_shape, other_shape)
        if np.isfinite(other_mac) and abs(float(source_mac) - float(other_mac)) <= ambiguous_mac_gap:
            return True
    return False


def bridge_short_gaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    wave_number_all: np.ndarray,
    mode_shapes_raw: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
    match_tolerance: float,
    max_bridge_gap_points: int,
    propagating_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    for mode_id in range(wave_number.shape[1]):
        valid_idx = np.where(_finite_complex_mask(wave_number[:, mode_id]))[0]
        if valid_idx.size < 2:
            continue
        for left_idx, right_idx in zip(valid_idx[:-1], valid_idx[1:]):
            missing_count = int(right_idx - left_idx - 1)
            if missing_count <= 0 or missing_count > max_bridge_gap_points:
                continue
            left_value = float(np.real(wave_number[left_idx, mode_id]))
            right_value = float(np.real(wave_number[right_idx, mode_id]))
            left_shape = branch_shape_at(mode_shapes_raw, root_index, int(left_idx), mode_id)
            right_shape = branch_shape_at(mode_shapes_raw, root_index, int(right_idx), mode_id)
            for freq_id in range(int(left_idx) + 1, int(right_idx)):
                alpha = (freq_id - left_idx) / (right_idx - left_idx)
                expected = (1.0 - alpha) * left_value + alpha * right_value
                if propagating_cache is not None:
                    current_roots, current_indices = propagating_cache[freq_id]
                else:
                    current_roots, current_indices = propagating_roots(
                        wave_number_all[freq_id, :], min_real_wavenumber, angle_threshold_deg
                    )
                if current_roots.size == 0:
                    wave_number[freq_id, mode_id] = expected
                    root_index[freq_id, mode_id] = np.nan
                    continue
                current_shapes = mode_shapes_raw[:, current_indices, freq_id]
                tolerance = max(match_tolerance, 0.03 * max(abs(expected), 1.0))
                costs = np.full(current_roots.size, np.inf)
                for root_id, root in enumerate(current_roots):
                    dk = abs(root - expected)
                    mac_left = modal_assurance(left_shape, current_shapes[:, root_id])
                    mac_right = modal_assurance(right_shape, current_shapes[:, root_id])
                    mac = max(mac_left, mac_right)
                    shape_cost = 1.0 - mac if np.isfinite(mac) else 0.30
                    gate_by_k = dk <= tolerance
                    gate_by_shape = np.isfinite(mac) and mac >= 0.65 and dk <= 2.0 * tolerance
                    if gate_by_k or gate_by_shape:
                        costs[root_id] = (
                            0.65 * dk / max(tolerance, np.finfo(float).eps)
                            + 0.35 * shape_cost
                        )
                best_id = int(np.nanargmin(costs))
                best_cost = costs[best_id]
                if np.isfinite(best_cost) and best_cost <= 1.40:
                    wave_number[freq_id, mode_id] = current_roots[best_id]
                    root_index[freq_id, mode_id] = current_indices[best_id]
                else:
                    wave_number[freq_id, mode_id] = expected
                    root_index[freq_id, mode_id] = np.nan
    return wave_number, root_index


def remove_duplicate_assignments(wave_number: np.ndarray, root_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for freq_id in range(root_index.shape[0]):
        valid_modes = np.where(np.isfinite(root_index[freq_id, :]))[0]
        if valid_modes.size < 2:
            continue
        assigned = root_index[freq_id, valid_modes].astype(int)
        for idx in np.unique(assigned):
            duplicate_modes = valid_modes[assigned == idx]
            if duplicate_modes.size < 2:
                continue
            support = np.array([branch_point_support(wave_number, mode_id, freq_id) for mode_id in duplicate_modes])
            keep = int(np.argmax(support))
            drop_modes = np.delete(duplicate_modes, keep)
            wave_number[freq_id, drop_modes] = np.nan
            root_index[freq_id, drop_modes] = np.nan
    return wave_number, root_index


def retrace_modes_with_identity(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    wave_number_all: np.ndarray,
    mode_shapes_raw: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
    match_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reassign roots with a fixed modal-identity reference.

    The first pass follows the locally smooth eigenvalue path. Near avoided
    crossings this can exchange engineering identities, e.g. an S-like branch
    slowly becoming SH-like. This second pass keeps each branch tied to its
    early displacement-polarization signature while still penalizing large
    k-discontinuities.
    """

    if wave_number.shape[1] < 2 or wave_number.shape[0] < 4:
        return wave_number, root_index
    references = branch_reference_signatures(root_index, mode_shapes_raw)
    if not any(ref is not None for ref in references):
        return wave_number, root_index

    starts, ends = branch_valid_ranges(wave_number)
    out_wave = np.full_like(wave_number, np.nan + 0j)
    out_root = np.full_like(root_index, np.nan)
    num_freq, num_modes = wave_number.shape
    for freq_id in range(num_freq):
        active = np.where((starts <= freq_id) & (freq_id <= ends))[0]
        if active.size == 0:
            continue
        current_roots, current_indices = propagating_roots(
            wave_number_all[freq_id, :], min_real_wavenumber, angle_threshold_deg
        )
        if current_roots.size == 0:
            continue
        current_shapes = mode_shapes_raw[:, current_indices, freq_id]
        cost_matrix = np.full((active.size, current_roots.size), np.inf, dtype=float)
        for active_pos, mode_id in enumerate(active):
            reference = references[mode_id]
            if reference is None:
                continue
            guess, last_idx, last_value, last_slope = branch_tracking_state(out_wave[:, mode_id], freq_id)
            if not np.isfinite(guess):
                original_value = wave_number[freq_id, mode_id]
                if np.isfinite(original_value):
                    guess = float(np.real(original_value))
                    last_value = guess
                    last_slope = local_original_slope(wave_number[:, mode_id], freq_id)
                    last_idx = float(freq_id)
                else:
                    guess = first_finite_branch_value(wave_number[:, mode_id], freq_id)
                    last_value = guess
                    last_slope = 0.0
                    last_idx = float(freq_id)
            if not np.isfinite(guess):
                continue
            previous_shape = previous_branch_shape(mode_shapes_raw, out_root, freq_id, mode_id)
            tolerance = identity_retrace_tolerance(guess, last_value, last_slope, current_roots, match_tolerance)
            for root_pos, candidate in enumerate(current_roots):
                candidate_shape = current_shapes[:, root_pos]
                signature = modal_signature(candidate_shape)
                if signature is None:
                    continue
                anchor_cost = signature_array_distance(signature, reference)
                if anchor_cost > 0.88:
                    continue
                dk = abs(float(candidate) - guess)
                wave_cost = min(dk / max(tolerance, np.finfo(float).eps), 4.0)
                mac = modal_assurance(previous_shape, candidate_shape)
                shape_cost = 1.0 - mac if np.isfinite(mac) else 0.45
                slope_cost = slope_change_cost(float(candidate), last_value, last_slope, 1, match_tolerance)
                original_cost = original_assignment_cost(wave_number, freq_id, mode_id, float(candidate), match_tolerance)
                cost_matrix[active_pos, root_pos] = (
                    0.20 * wave_cost
                    + 0.18 * shape_cost
                    + 0.50 * anchor_cost
                    + 0.08 * slope_cost
                    + 0.04 * original_cost
                )
        for active_pos, root_pos in optimal_assign(cost_matrix, 1.70):
            mode_id = active[active_pos]
            out_wave[freq_id, mode_id] = current_roots[root_pos]
            out_root[freq_id, mode_id] = current_indices[root_pos]

    filled_wave, filled_root = keep_unassigned_original_points(out_wave, out_root, wave_number, root_index)
    return filled_wave, filled_root


def branch_valid_ranges(wave_number: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.full(wave_number.shape[1], np.inf, dtype=float)
    ends = np.full(wave_number.shape[1], -np.inf, dtype=float)
    for mode_id in range(wave_number.shape[1]):
        valid = np.where(_finite_complex_mask(wave_number[:, mode_id]))[0]
        if valid.size:
            starts[mode_id] = float(valid[0])
            ends[mode_id] = float(valid[-1])
    return starts, ends


def identity_retrace_tolerance(
    guess: float,
    last_value: float,
    last_slope: float,
    current_roots: np.ndarray,
    match_tolerance: float,
) -> float:
    sorted_roots = np.sort(np.asarray(current_roots, dtype=float).reshape(-1))
    spacing = float(np.median(np.diff(sorted_roots))) if sorted_roots.size >= 2 else np.inf
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = np.inf
    tolerance = max(match_tolerance, abs(last_slope) + 0.5 * match_tolerance, 0.035 * max(abs(guess), abs(last_value), 1.0))
    if np.isfinite(spacing):
        tolerance = min(tolerance, max(2.5 * match_tolerance, 0.95 * spacing))
    return float(tolerance)


def local_original_slope(values: np.ndarray, freq_id: int) -> float:
    valid = np.where(_finite_complex_mask(values))[0]
    if valid.size < 2:
        return 0.0
    before = valid[valid < freq_id]
    after = valid[valid > freq_id]
    if before.size and after.size:
        left = int(before[-1])
        right = int(after[0])
    elif before.size >= 2:
        left = int(before[-2])
        right = int(before[-1])
    elif after.size >= 2:
        left = int(after[0])
        right = int(after[1])
    else:
        return 0.0
    return float((np.real(values[right]) - np.real(values[left])) / max(right - left, 1))


def first_finite_branch_value(values: np.ndarray, freq_id: int) -> float:
    valid = np.where(_finite_complex_mask(values))[0]
    if valid.size == 0:
        return np.nan
    idx = int(valid[np.argmin(np.abs(valid - freq_id))])
    return float(np.real(values[idx]))


def original_assignment_cost(
    wave_number: np.ndarray,
    freq_id: int,
    mode_id: int,
    candidate: float,
    match_tolerance: float,
) -> float:
    original = wave_number[freq_id, mode_id]
    if not np.isfinite(original):
        return 0.5
    scale = max(match_tolerance, 0.04 * max(abs(float(np.real(original))), abs(candidate), 1.0))
    return float(min(abs(candidate - float(np.real(original))) / scale, 3.0))


def optimal_assign(cost_matrix: np.ndarray, max_cost: float) -> list[tuple[int, int]]:
    if cost_matrix.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        finite = np.isfinite(cost_matrix)
        if not np.any(finite):
            return []
        large = max(max_cost * 100.0, 1e6)
        matrix = np.where(finite, cost_matrix, large)
        rows, cols = linear_sum_assignment(matrix)
        return [(int(row), int(col)) for row, col in zip(rows, cols) if cost_matrix[row, col] <= max_cost]
    except Exception:
        return greedy_assign(cost_matrix, max_cost)


def keep_unassigned_original_points(
    out_wave: np.ndarray,
    out_root: np.ndarray,
    original_wave: np.ndarray,
    original_root: np.ndarray,
    rejected_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    missing = ~_finite_complex_mask(out_wave) & _finite_complex_mask(original_wave)
    if rejected_mask is not None:
        missing &= ~np.asarray(rejected_mask, dtype=bool)
    out_wave[missing] = original_wave[missing]
    out_root[missing] = original_root[missing]
    return out_wave, out_root


def _tracking_option(options: dict | None, key: str, default):
    if options is None:
        return default
    return options.get(key, default)


def robust_track_modes(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    wave_number_all: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
    match_tolerance: float,
    diagnostics_enabled: bool = False,
    tail_repair_enabled: bool = True,
    propagating_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
    tracking_options: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Track SAFE branches by modal identity instead of local k sorting only.

    The first tracing pass is intentionally permissive so branch births and
    gaps are found. This pass then replays every frequency row with a Hungarian
    assignment whose dominant term is adjacent-frequency MAC. Near crossings
    are checked again with explicit 2-by-2 MAC matrices before any row or tail
    swap is accepted, which lets true crossings pass through unchanged.
    """

    diagnostics: dict = {
        "method": "robust_track_modes",
        "assignment": "Hungarian cost = k continuity + MAC + slope/look-ahead",
        "hungarian_changed_points": 0,
        "row_swap_corrections": 0,
        "tail_swap_corrections": 0,
        "near_crossing_decisions": 0,
        "diagnostics_enabled": bool(diagnostics_enabled),
        "decisions": [],
    }
    if wave_number.shape[1] < 2 or wave_number.shape[0] < 3:
        return wave_number, root_index, diagnostics

    wave_h, root_h, assignment_log = hungarian_mac_retrack(
        wave_number,
        root_index,
        wave_number_all,
        mode_shapes_raw,
        freq_hz,
        min_real_wavenumber,
        angle_threshold_deg,
        match_tolerance,
        diagnostics_enabled,
        propagating_cache,
        tracking_options,
    )
    diagnostics["hungarian_changed_points"] = count_root_reassignments(root_index, root_h)
    if diagnostics_enabled:
        diagnostics["decisions"].extend(assignment_log)

    wave_h, root_h, row_log = repair_mac_row_swaps(
        wave_h,
        root_h,
        mode_shapes_raw,
        freq_hz,
        match_tolerance,
        tracking_options,
    )
    diagnostics["row_swap_corrections"] = count_decisions_by_type(row_log, "row_swap_correction")
    diagnostics["row_swap_rejections"] = count_decisions_by_type(row_log, "row_swap_rejected")
    if diagnostics_enabled:
        diagnostics["decisions"].extend(row_log)

    tail_log: list[dict] = []
    if tail_repair_enabled:
        wave_h, root_h, tail_log = repair_mac_tail_swaps(
            wave_h,
            root_h,
            mode_shapes_raw,
            freq_hz,
            match_tolerance,
            tracking_options,
        )
    diagnostics["tail_swap_corrections"] = count_decisions_by_type(tail_log, "tail_swap_correction")
    diagnostics["tail_swap_rejections"] = count_decisions_by_type(tail_log, "tail_swap_rejected")
    if diagnostics_enabled:
        diagnostics["decisions"].extend(tail_log)

    pol_count = 0
    if tail_repair_enabled:
        wave_h, root_h, pol_count = repair_polarization_tail_swaps(
            wave_h,
            root_h,
            mode_shapes_raw,
            match_tolerance,
        )
    diagnostics["polarization_tail_swap_corrections"] = pol_count

    crossing_log = report_near_crossing_decisions(
        wave_h,
        root_h,
        mode_shapes_raw,
        freq_hz,
        match_tolerance,
        tracking_options=tracking_options,
    )
    diagnostics["near_crossing_decisions"] = len(crossing_log)
    if diagnostics_enabled:
        diagnostics["decisions"].extend(crossing_log)

    diagnostics["decisions"] = diagnostics["decisions"][:200]
    if diagnostics_enabled:
        print_tracking_diagnostics(diagnostics)
    return wave_h, root_h, diagnostics


def hungarian_mac_retrack(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    wave_number_all: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    min_real_wavenumber: float,
    angle_threshold_deg: float,
    match_tolerance: float,
    diagnostics_enabled: bool = False,
    propagating_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
    tracking_options: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    num_freq, num_modes = wave_number.shape
    max_assignment_cost = float(_tracking_option(tracking_options, "trackingMaxAssignmentCost", 2.05))
    min_mac = float(_tracking_option(tracking_options, "trackingMinMAC", 0.50))
    strong_mac = float(_tracking_option(tracking_options, "trackingStrongMAC", 0.70))
    ambiguous_mac_gap = float(_tracking_option(tracking_options, "trackingAmbiguousMACGap", 0.18))
    max_relative_k_jump = float(_tracking_option(tracking_options, "trackingMaxRelativeKJump", 0.40))
    lookahead_points = int(_tracking_option(tracking_options, "trackingLookaheadPoints", 6))
    references = branch_reference_shapes(root_index, mode_shapes_raw)
    out_wave = np.full_like(wave_number, np.nan + 0j)
    out_root = np.full_like(root_index, np.nan)
    rejected_mask = np.zeros(wave_number.shape, dtype=bool)
    decisions: list[dict] = []

    for freq_id in range(num_freq):
        active = np.where(_finite_complex_mask(wave_number[freq_id, :]))[0]
        if active.size == 0:
            continue
        if propagating_cache is not None:
            current_roots, current_indices = propagating_cache[freq_id]
        else:
            current_roots, current_indices = propagating_roots(
                wave_number_all[freq_id, :], min_real_wavenumber, angle_threshold_deg
            )
        if current_roots.size == 0:
            continue
        current_shapes = mode_shapes_raw[:, current_indices, freq_id]
        current_signatures = [modal_signature(current_shapes[:, root_pos]) for root_pos in range(current_roots.size)]
        cost_matrix = np.full((active.size, current_roots.size), np.inf, dtype=float)
        identity_score_matrix = np.full((active.size, current_roots.size), np.nan, dtype=float)
        immediate_mac_matrix = np.full((active.size, current_roots.size), np.nan, dtype=float)
        has_previous_shape = np.zeros(active.size, dtype=bool)

        for active_pos, mode_id in enumerate(active):
            guess, last_idx, last_value, last_slope = branch_tracking_state(out_wave[:, mode_id], freq_id)
            previous_shape = previous_branch_shape(mode_shapes_raw, out_root, freq_id, mode_id)
            has_previous_shape[active_pos] = previous_shape is not None
            reference_shape = references[mode_id] if mode_id < len(references) else None
            if not np.isfinite(guess):
                original = wave_number[freq_id, mode_id]
                if np.isfinite(original):
                    guess = float(np.real(original))
                    last_value = guess
                    last_slope = local_original_slope(wave_number[:, mode_id], freq_id)
                    last_idx = float(freq_id)
                else:
                    continue
            gap_points = max(1, freq_id - int(last_idx)) if np.isfinite(last_idx) else 1
            tolerance = branch_match_tolerance(
                guess,
                last_value,
                last_slope,
                current_roots,
                match_tolerance,
                gap_points,
            )
            signature_source = previous_shape if previous_shape is not None else reference_shape
            signature_source_sig = modal_signature(signature_source)
            for root_pos, candidate in enumerate(current_roots):
                candidate_shape = current_shapes[:, root_pos]
                mac_prev = modal_assurance(previous_shape, candidate_shape)
                mac_ref = modal_assurance(reference_shape, candidate_shape)
                mac_for_gate = mac_prev if np.isfinite(mac_prev) else mac_ref
                dk = abs(float(candidate) - guess)
                wave_cost = min(dk / max(tolerance, np.finfo(float).eps), 5.0)
                shape_cost = modal_identity_cost(previous_shape, reference_shape, candidate_shape)
                lookahead_cost = (
                    candidate_lookahead_identity_cost(
                        previous_shape,
                        mode_shapes_raw,
                        wave_number_all,
                        int(current_indices[root_pos]),
                        freq_id,
                        lookahead_points,
                    )
                    if previous_shape is not None
                    else 0.0
                )
                if np.isfinite(mac_for_gate):
                    immediate_mac_matrix[active_pos, root_pos] = mac_for_gate
                    identity_score_matrix[active_pos, root_pos] = 0.65 * float(mac_for_gate) + 0.35 * (1.0 - lookahead_cost)
                signature_cost = modal_signature_distance_cached(signature_source_sig, current_signatures[root_pos])
                slope_cost = slope_change_cost(float(candidate), last_value, last_slope, gap_points, match_tolerance)
                jump_penalty = 0.0 if wave_cost <= 1.0 else min(0.25 * (wave_cost - 1.0), 1.0)
                relative_jump = dk / max(abs(float(candidate)), abs(float(guess)), 1.0)

                gate_by_k = dk <= tolerance and (
                    not np.isfinite(mac_for_gate) or mac_for_gate >= min_mac or wave_cost <= 0.45
                )
                gate_by_shape = np.isfinite(mac_for_gate) and mac_for_gate >= 0.50 and dk <= 4.0 * tolerance
                if relative_jump > max_relative_k_jump and not gate_by_shape:
                    continue
                if not (gate_by_k or gate_by_shape):
                    continue
                cost_matrix[active_pos, root_pos] = (
                    0.20 * wave_cost
                    + 0.43 * shape_cost
                    + 0.10 * slope_cost
                    + 0.07 * signature_cost
                    + 0.20 * lookahead_cost
                    + jump_penalty
                )

        ambiguous_rejections = reject_ambiguous_identity_rows(
            cost_matrix,
            identity_score_matrix,
            immediate_mac_matrix,
            has_previous_shape,
            strong_mac,
            ambiguous_mac_gap,
        )
        if diagnostics_enabled and ambiguous_rejections:
            for item in ambiguous_rejections:
                mode_id = int(active[int(item["row"])])
                decisions.append(
                    {
                        "type": "ambiguous_identity_rejection",
                        "frequency_khz": float(freq_hz[freq_id] / 1e3),
                        "freq_index": int(freq_id),
                        "mode_id": int(mode_id + 1),
                        "best_identity_score": round(float(item["best_score"]), 4),
                        "second_identity_score": round(float(item["second_score"]), 4),
                        "best_identity_score_gap": round(float(item["score_gap"]), 4),
                        "best_mac": round(float(item["best_mac"]), 4),
                        "strong_mac": round(float(strong_mac), 4),
                        "ambiguous_mac_gap": round(float(ambiguous_mac_gap), 4),
                        "action": "insert NaN gap; weak ambiguous modal identity",
                    }
                )

        assigned_modes: set[int] = set()
        for active_pos, root_pos in optimal_assign(cost_matrix, max_assignment_cost):
            mode_id = active[active_pos]
            out_wave[freq_id, mode_id] = current_roots[root_pos]
            out_root[freq_id, mode_id] = current_indices[root_pos]
            assigned_modes.add(int(mode_id))

        for mode_id in active:
            mode_id = int(mode_id)
            has_history = freq_id > 0 and np.any(_finite_complex_mask(out_wave[:freq_id, mode_id]))
            if has_history and mode_id not in assigned_modes and _finite_complex_mask(wave_number[freq_id, mode_id]):
                rejected_mask[freq_id, mode_id] = True

        if diagnostics_enabled:
            log_ambiguous_mac_assignments(decisions, wave_number, root_index, out_root, mode_shapes_raw, freq_hz, freq_id, active)

    out_wave, out_root = keep_unassigned_original_points(out_wave, out_root, wave_number, root_index, rejected_mask)
    return out_wave, out_root, decisions[:80]


def modal_identity_cost(
    previous_shape: np.ndarray | None,
    reference_shape: np.ndarray | None,
    candidate_shape: np.ndarray | None,
) -> float:
    mac_prev = modal_assurance(previous_shape, candidate_shape)
    mac_ref = modal_assurance(reference_shape, candidate_shape)
    costs: list[tuple[float, float]] = []
    if np.isfinite(mac_prev):
        costs.append((0.82, 1.0 - mac_prev))
    if np.isfinite(mac_ref):
        costs.append((0.18 if costs else 1.0, 1.0 - mac_ref))
    if not costs:
        return 0.42
    weight = sum(item[0] for item in costs)
    return float(np.clip(sum(w * value for w, value in costs) / max(weight, np.finfo(float).eps), 0.0, 1.0))


def reject_ambiguous_identity_rows(
    cost_matrix: np.ndarray,
    identity_score_matrix: np.ndarray,
    immediate_mac_matrix: np.ndarray,
    has_previous_shape: np.ndarray,
    strong_mac: float,
    ambiguous_mac_gap: float,
) -> list[dict]:
    rejections: list[dict] = []
    for row in range(cost_matrix.shape[0]):
        if row >= has_previous_shape.size or not has_previous_shape[row]:
            continue
        finite = np.isfinite(cost_matrix[row, :]) & np.isfinite(identity_score_matrix[row, :])
        if np.count_nonzero(finite) < 2:
            continue
        scores = identity_score_matrix[row, finite]
        macs = immediate_mac_matrix[row, finite]
        order = np.argsort(scores)[::-1]
        best_score = float(scores[order[0]])
        second_score = float(scores[order[1]])
        best_mac = float(macs[order[0]]) if np.isfinite(macs[order[0]]) else best_score
        if best_mac < strong_mac and (best_score - second_score) <= ambiguous_mac_gap:
            cost_matrix[row, :] = np.inf
            rejections.append(
                {
                    "row": int(row),
                    "best_score": best_score,
                    "second_score": second_score,
                    "score_gap": best_score - second_score,
                    "best_mac": best_mac,
                }
            )
    return rejections


def candidate_lookahead_identity_cost(
    source_shape: np.ndarray | None,
    mode_shapes_raw: np.ndarray,
    wave_number_all: np.ndarray,
    root_idx: int,
    freq_id: int,
    window: int,
) -> float:
    source = normalize_mode_shape(source_shape)
    if source is None or window <= 1 or root_idx < 0 or root_idx >= mode_shapes_raw.shape[1]:
        return 0.42
    scores: list[float] = []
    last = min(mode_shapes_raw.shape[2], freq_id + max(1, int(window)))
    for future_id in range(freq_id + 1, last):
        if future_id >= wave_number_all.shape[0] or not np.isfinite(wave_number_all[future_id, root_idx]):
            continue
        mac = modal_assurance(source, mode_shapes_raw[:, root_idx, future_id])
        if np.isfinite(mac):
            scores.append(1.0 - float(mac))
    if not scores:
        return 0.42
    return float(np.clip(np.median(scores), 0.0, 1.0))


def branch_reference_shapes(root_index: np.ndarray, mode_shapes_raw: np.ndarray) -> list[np.ndarray | None]:
    references: list[np.ndarray | None] = []
    for mode_id in range(root_index.shape[1]):
        reference = None
        valid = np.where(np.isfinite(root_index[:, mode_id]))[0]
        for freq_id in valid[:12]:
            shape = branch_shape_at(mode_shapes_raw, root_index, int(freq_id), mode_id)
            reference = normalize_mode_shape(shape)
            if reference is not None:
                break
        references.append(reference)
    return references


def log_ambiguous_mac_assignments(
    decisions: list[dict],
    original_wave: np.ndarray,
    original_root: np.ndarray,
    out_root: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    freq_id: int,
    active: np.ndarray,
) -> None:
    if len(decisions) >= 80 or active.size < 2 or freq_id <= 0:
        return
    for pos_i in range(active.size - 1):
        mode_i = int(active[pos_i])
        for mode_j in active[pos_i + 1 :]:
            mode_j = int(mode_j)
            if not (np.isfinite(out_root[freq_id, mode_i]) and np.isfinite(out_root[freq_id, mode_j])):
                continue
            if not (_finite_complex_mask(original_wave[freq_id, mode_i]) and _finite_complex_mask(original_wave[freq_id, mode_j])):
                continue
            ki = float(np.real(original_wave[freq_id, mode_i]))
            kj = float(np.real(original_wave[freq_id, mode_j]))
            magnitude = max(abs(ki), abs(kj), 1.0)
            if abs(ki - kj) > max(160.0, 0.07 * magnitude):
                continue
            mac_matrix = transition_mac_matrix(mode_shapes_raw, out_root, freq_id, mode_i, mode_j)
            if mac_matrix is None:
                continue
            current = float(mac_matrix[0, 0] + mac_matrix[1, 1])
            swapped = float(mac_matrix[0, 1] + mac_matrix[1, 0])
            root_changed = (
                np.isfinite(original_root[freq_id, mode_i])
                and np.isfinite(original_root[freq_id, mode_j])
                and (
                    int(round(original_root[freq_id, mode_i])) != int(round(out_root[freq_id, mode_i]))
                    or int(round(original_root[freq_id, mode_j])) != int(round(out_root[freq_id, mode_j]))
                )
            )
            if root_changed or abs(current - swapped) < 0.30:
                decisions.append(
                    {
                        "type": "near_crossing_assignment",
                        "freq_index": int(freq_id),
                        "frequency_khz": float(freq_hz[freq_id] / 1e3) if freq_id < freq_hz.size else float("nan"),
                        "mode_i": mode_i + 1,
                        "mode_j": mode_j + 1,
                        "mac_matrix": mac_matrix.round(4).tolist(),
                        "current_mac_sum": round(current, 4),
                        "swapped_mac_sum": round(swapped, 4),
                        "action": "hungarian_assignment",
                    }
                )


def repair_mac_row_swaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    match_tolerance: float,
    tracking_options: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    decisions: list[dict] = []
    lookahead_points = int(_tracking_option(tracking_options, "trackingLookaheadPoints", 6))
    ambiguous_gap = float(_tracking_option(tracking_options, "trackingAmbiguousMACGap", 0.18))
    for _ in range(2):
        changed = False
        for freq_id in range(1, wave_number.shape[0]):
            for mode_i, mode_j in row_swap_candidate_pairs(wave_number, freq_id, match_tolerance):
                mac_matrix = transition_mac_matrix(mode_shapes_raw, root_index, freq_id, mode_i, mode_j)
                if mac_matrix is None:
                    continue
                current_mac = float(mac_matrix[0, 0] + mac_matrix[1, 1])
                swapped_mac = float(mac_matrix[0, 1] + mac_matrix[1, 0])
                if swapped_mac <= current_mac + 0.35:
                    continue
                current_k = local_row_k_cost(wave_number, freq_id, mode_i, mode_j, swapped=False)
                swapped_k = local_row_k_cost(wave_number, freq_id, mode_i, mode_j, swapped=True)
                if swapped_k > current_k + 1.20 and current_mac > 1.10:
                    continue
                future_current, future_swapped = row_swap_future_mac_scores(
                    root_index,
                    mode_shapes_raw,
                    freq_id,
                    mode_i,
                    mode_j,
                    window=lookahead_points,
                )
                if np.isfinite(future_current) and np.isfinite(future_swapped):
                    if future_swapped <= future_current + ambiguous_gap:
                        decisions.append(
                            {
                                "type": "row_swap_rejected",
                                "freq_index": int(freq_id),
                                "frequency_khz": float(freq_hz[freq_id] / 1e3) if freq_id < freq_hz.size else float("nan"),
                                "mode_i": int(mode_i + 1),
                                "mode_j": int(mode_j + 1),
                                "mac_matrix": mac_matrix.round(4).tolist(),
                                "current_mac_sum": round(current_mac, 4),
                                "swapped_mac_sum": round(swapped_mac, 4),
                                "future_current_mac_sum": round(float(future_current), 4),
                                "future_swapped_mac_sum": round(float(future_swapped), 4),
                                "action": "keep current row; future MAC does not support isolated swap",
                            }
                        )
                        continue
                wave_number[freq_id, mode_i], wave_number[freq_id, mode_j] = wave_number[freq_id, mode_j], wave_number[freq_id, mode_i]
                root_index[freq_id, mode_i], root_index[freq_id, mode_j] = root_index[freq_id, mode_j], root_index[freq_id, mode_i]
                decisions.append(
                    tracking_decision(
                        "row_swap_correction",
                        freq_hz,
                        freq_id,
                        mode_i,
                        mode_j,
                        mac_matrix,
                        current_mac,
                        swapped_mac,
                        "swap current row",
                    )
                )
                changed = True
        if not changed:
            break
    return wave_number, root_index, decisions


def repair_mac_tail_swaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    match_tolerance: float,
    tracking_options: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    decisions: list[dict] = []
    rejected_keys: set[tuple[int, int, int]] = set()
    max_iterations = min(5, max(2, wave_number.shape[1]))
    for _ in range(max_iterations):
        best: tuple[float, int, int, int, np.ndarray, float, float] | None = None
        for freq_id in range(1, wave_number.shape[0]):
            for mode_i, mode_j in tail_swap_candidate_pairs(wave_number, freq_id, match_tolerance):
                score = mac_tail_swap_score(
                    wave_number,
                    root_index,
                    mode_shapes_raw,
                    freq_id,
                    mode_i,
                    mode_j,
                    match_tolerance,
                    tracking_options,
                )
                if score is None:
                    key = (int(freq_id), int(mode_i), int(mode_j))
                    if key not in rejected_keys:
                        rejection = tail_swap_rejection_decision(
                            wave_number,
                            root_index,
                            mode_shapes_raw,
                            freq_hz,
                            freq_id,
                            mode_i,
                            mode_j,
                            match_tolerance,
                            tracking_options,
                        )
                        if rejection is not None:
                            decisions.append(rejection)
                            rejected_keys.add(key)
                    continue
                if best is None or score[0] > best[0]:
                    best = (score[0], freq_id, mode_i, mode_j, score[1], score[2], score[3])
        if best is None:
            break
        gain, freq_id, mode_i, mode_j, mac_matrix, current_mac, swapped_mac = best
        swap_branch_tails(wave_number, root_index, freq_id, mode_i, mode_j)
        decisions.append(
            tracking_decision(
                "tail_swap_correction",
                freq_hz,
                freq_id,
                mode_i,
                mode_j,
                mac_matrix,
                current_mac,
                swapped_mac,
                f"swap branch tails from this frequency; look_ahead_gain={gain:.4g}",
            )
        )
    return wave_number, root_index, decisions


def mac_tail_swap_score(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
    tracking_options: dict | None = None,
) -> tuple[float, np.ndarray, float, float] | None:
    if not (_tail_has_support(wave_number, freq_id, mode_i) and _tail_has_support(wave_number, freq_id, mode_j)):
        return None
    if not tail_swap_boundary_is_close(wave_number, freq_id, mode_i, mode_j, match_tolerance):
        return None
    mac_matrix = transition_mac_matrix(mode_shapes_raw, root_index, freq_id, mode_i, mode_j)
    if mac_matrix is None:
        return None
    current_mac = float(mac_matrix[0, 0] + mac_matrix[1, 1])
    swapped_mac = float(mac_matrix[0, 1] + mac_matrix[1, 0])
    boundary_gain = swapped_mac - current_mac
    if boundary_gain <= 0.28:
        return None
    current_jump, swapped_jump = tail_boundary_jump_costs(wave_number, freq_id, mode_i, mode_j, match_tolerance)
    if swapped_jump > current_jump + 1.30 and boundary_gain < 0.70:
        return None
    lookahead_points = int(_tracking_option(tracking_options, "trackingLookaheadPoints", 6))
    look_current, look_swapped = lookahead_tail_mac_scores(
        root_index,
        mode_shapes_raw,
        freq_id,
        mode_i,
        mode_j,
        window=lookahead_points,
    )
    look_gain = look_swapped - look_current
    if look_gain <= 0.18 and boundary_gain < 0.75:
        return None
    score = 0.65 * boundary_gain + 0.35 * look_gain + 0.08 * max(current_jump - swapped_jump, 0.0)
    if score <= 0.32:
        return None
    return float(score), mac_matrix, current_mac, swapped_mac


def tail_swap_rejection_decision(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
    tracking_options: dict | None = None,
) -> dict | None:
    if not (_tail_has_support(wave_number, freq_id, mode_i) and _tail_has_support(wave_number, freq_id, mode_j)):
        return None
    if not tail_swap_boundary_is_close(wave_number, freq_id, mode_i, mode_j, match_tolerance):
        return None
    mac_matrix = transition_mac_matrix(mode_shapes_raw, root_index, freq_id, mode_i, mode_j)
    if mac_matrix is None:
        return None
    current_mac = float(mac_matrix[0, 0] + mac_matrix[1, 1])
    swapped_mac = float(mac_matrix[0, 1] + mac_matrix[1, 0])
    boundary_gain = swapped_mac - current_mac
    if boundary_gain <= 0.28:
        return None
    lookahead_points = int(_tracking_option(tracking_options, "trackingLookaheadPoints", 6))
    ambiguous_gap = float(_tracking_option(tracking_options, "trackingAmbiguousMACGap", 0.18))
    look_current, look_swapped = lookahead_tail_mac_scores(
        root_index,
        mode_shapes_raw,
        freq_id,
        mode_i,
        mode_j,
        window=lookahead_points,
    )
    if look_swapped > look_current + ambiguous_gap:
        return None
    item = tracking_decision(
        "tail_swap_rejected",
        freq_hz,
        freq_id,
        mode_i,
        mode_j,
        mac_matrix,
        current_mac,
        swapped_mac,
        "keep tails; look-ahead MAC does not support persistent swap",
    )
    item["lookahead_current_mac_sum"] = round(float(look_current), 4)
    item["lookahead_swapped_mac_sum"] = round(float(look_swapped), 4)
    return item


def transition_mac_matrix(
    mode_shapes_raw: np.ndarray,
    root_index: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
) -> np.ndarray | None:
    if freq_id <= 0:
        return None
    prev_i = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_i)
    prev_j = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_j)
    curr_i = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_i)
    curr_j = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_j)
    values = np.array(
        [
            [modal_assurance(prev_i, curr_i), modal_assurance(prev_i, curr_j)],
            [modal_assurance(prev_j, curr_i), modal_assurance(prev_j, curr_j)],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        return None
    return values


def row_swap_candidate_pairs(wave_number: np.ndarray, freq_id: int, match_tolerance: float) -> list[tuple[int, int]]:
    if freq_id <= 0 or wave_number.shape[1] < 2:
        return []
    prev = wave_number[freq_id - 1, :]
    curr = wave_number[freq_id, :]
    finite = np.isfinite(prev) & np.isfinite(curr)
    modes = np.where(finite)[0]
    if modes.size < 2:
        return []
    pi = np.real(prev[modes]).astype(float)
    ki = np.real(curr[modes]).astype(float)
    mag = np.maximum(np.abs(pi)[:, None], np.abs(pi)[None, :])
    mag = np.maximum(mag, np.maximum(np.abs(ki)[:, None], np.abs(ki)[None, :]))
    mag = np.maximum(mag, 1.0)
    root_gap = np.abs(ki[:, None] - ki[None, :])
    close_roots = root_gap <= np.maximum(3.0 * match_tolerance, 0.12 * mag)
    scale = np.maximum.reduce([np.full_like(mag, match_tolerance), 0.035 * mag, np.ones_like(mag)])
    current_jump = (np.abs(ki[:, None] - pi[:, None]) + np.abs(ki[None, :] - pi[None, :])) / scale
    swapped_jump = (np.abs(ki[None, :] - pi[:, None]) + np.abs(ki[:, None] - pi[None, :])) / scale
    abrupt = (current_jump > 1.35) & (swapped_jump + 0.25 < 0.78 * current_jump)
    quick = abrupt | (close_roots & (current_jump > 0.55) & (swapped_jump + 0.15 < current_jump))
    mask = np.triu(close_roots | quick, 1)
    rows, cols = np.where(mask)
    return [(int(modes[row]), int(modes[col])) for row, col in zip(rows, cols)]


def tail_swap_candidate_pairs(wave_number: np.ndarray, freq_id: int, match_tolerance: float) -> list[tuple[int, int]]:
    if freq_id <= 0 or wave_number.shape[1] < 2:
        return []
    prev = wave_number[freq_id - 1, :]
    curr = wave_number[freq_id, :]
    finite = np.isfinite(prev) & np.isfinite(curr)
    modes = np.where(finite)[0]
    if modes.size < 2:
        return []
    support = np.asarray([_tail_has_support(wave_number, freq_id, int(mode)) for mode in modes], dtype=bool)
    if np.sum(support) < 2:
        return []
    modes = modes[support]
    prev = prev[modes]
    curr = curr[modes]
    pi = np.real(prev).astype(float)
    ki = np.real(curr).astype(float)
    mag = np.maximum(np.abs(pi)[:, None], np.abs(pi)[None, :])
    mag = np.maximum(mag, np.maximum(np.abs(ki)[:, None], np.abs(ki)[None, :]))
    mag = np.maximum(mag, 1.0)
    before_gap = np.abs(pi[:, None] - pi[None, :])
    after_gap = np.abs(ki[:, None] - ki[None, :])
    close = np.minimum(before_gap, after_gap) <= np.maximum(4.0 * match_tolerance, 0.18 * mag)
    scale = np.maximum.reduce([np.full_like(mag, match_tolerance), 0.04 * mag, np.ones_like(mag)])
    current_jump = (np.abs(ki[:, None] - pi[:, None]) + np.abs(ki[None, :] - pi[None, :])) / scale
    swapped_jump = (np.abs(ki[None, :] - pi[:, None]) + np.abs(ki[:, None] - pi[None, :])) / scale
    abrupt = (current_jump > 1.45) & (swapped_jump + 0.30 < current_jump)
    mask = np.triu(close | abrupt, 1)
    rows, cols = np.where(mask)
    return [(int(modes[row]), int(modes[col])) for row, col in zip(rows, cols)]


def row_swap_is_kinematically_reasonable(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> bool:
    ki = wave_number[freq_id, mode_i]
    kj = wave_number[freq_id, mode_j]
    if not (np.isfinite(ki) and np.isfinite(kj)):
        return False
    ki = float(np.real(ki))
    kj = float(np.real(kj))
    magnitude = max(abs(ki), abs(kj), 1.0)
    close_roots = abs(ki - kj) <= max(3.0 * match_tolerance, 0.12 * magnitude)
    return bool(close_roots or quick_pairwise_swap_candidate(wave_number, freq_id, mode_i, mode_j, match_tolerance))


def tail_swap_boundary_is_close(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> bool:
    prev_i = wave_number[freq_id - 1, mode_i]
    prev_j = wave_number[freq_id - 1, mode_j]
    curr_i = wave_number[freq_id, mode_i]
    curr_j = wave_number[freq_id, mode_j]
    if not (np.isfinite(prev_i) and np.isfinite(prev_j) and np.isfinite(curr_i) and np.isfinite(curr_j)):
        return False
    values = [float(np.real(value)) for value in (prev_i, prev_j, curr_i, curr_j)]
    magnitude = max([abs(value) for value in values] + [1.0])
    before_gap = abs(values[0] - values[1])
    after_gap = abs(values[2] - values[3])
    close = min(before_gap, after_gap) <= max(4.0 * match_tolerance, 0.18 * magnitude)
    current_jump, swapped_jump = tail_boundary_jump_costs(wave_number, freq_id, mode_i, mode_j, match_tolerance)
    abrupt = current_jump > 1.45 and swapped_jump + 0.30 < current_jump
    return bool(close or abrupt)


def tail_boundary_jump_costs(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> tuple[float, float]:
    prev_i = float(np.real(wave_number[freq_id - 1, mode_i]))
    prev_j = float(np.real(wave_number[freq_id - 1, mode_j]))
    curr_i = float(np.real(wave_number[freq_id, mode_i]))
    curr_j = float(np.real(wave_number[freq_id, mode_j]))
    scale = max(match_tolerance, 0.04 * max(abs(prev_i), abs(prev_j), abs(curr_i), abs(curr_j), 1.0), 1.0)
    current = (abs(curr_i - prev_i) + abs(curr_j - prev_j)) / scale
    swapped = (abs(curr_j - prev_i) + abs(curr_i - prev_j)) / scale
    return float(current), float(swapped)


def lookahead_tail_mac_scores(
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    window: int = 6,
) -> tuple[float, float]:
    prev_i = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_i)
    prev_j = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_j)
    current_scores = []
    swapped_scores = []
    for row in range(freq_id, min(root_index.shape[0], freq_id + window)):
        shape_i = branch_shape_at(mode_shapes_raw, root_index, row, mode_i)
        shape_j = branch_shape_at(mode_shapes_raw, root_index, row, mode_j)
        m11 = modal_assurance(prev_i, shape_i)
        m22 = modal_assurance(prev_j, shape_j)
        m12 = modal_assurance(prev_i, shape_j)
        m21 = modal_assurance(prev_j, shape_i)
        if np.all(np.isfinite([m11, m22, m12, m21])):
            current_scores.append(float(m11 + m22))
            swapped_scores.append(float(m12 + m21))
    if not current_scores:
        return 0.0, 0.0
    return float(np.median(current_scores)), float(np.median(swapped_scores))


def row_swap_future_mac_scores(
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    window: int = 6,
) -> tuple[float, float]:
    curr_i = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_i)
    curr_j = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_j)
    if curr_i is None or curr_j is None:
        return np.nan, np.nan
    current_scores: list[float] = []
    swapped_scores: list[float] = []
    end = min(root_index.shape[0], freq_id + max(2, int(window)))
    for row in range(freq_id + 1, end):
        future_i = branch_shape_at(mode_shapes_raw, root_index, row, mode_i)
        future_j = branch_shape_at(mode_shapes_raw, root_index, row, mode_j)
        m11 = modal_assurance(curr_i, future_i)
        m22 = modal_assurance(curr_j, future_j)
        m12 = modal_assurance(curr_j, future_i)
        m21 = modal_assurance(curr_i, future_j)
        if np.all(np.isfinite([m11, m22, m12, m21])):
            current_scores.append(float(m11 + m22))
            swapped_scores.append(float(m12 + m21))
    if not current_scores:
        return np.nan, np.nan
    return float(np.median(current_scores)), float(np.median(swapped_scores))


def tracking_decision(
    kind: str,
    freq_hz: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    mac_matrix: np.ndarray,
    current_mac: float,
    swapped_mac: float,
    action: str,
) -> dict:
    freq_khz = float(freq_hz[freq_id] / 1e3) if freq_id < freq_hz.size else float("nan")
    return {
        "type": kind,
        "freq_index": int(freq_id),
        "frequency_khz": freq_khz,
        "mode_i": int(mode_i + 1),
        "mode_j": int(mode_j + 1),
        "mac_matrix": mac_matrix.round(4).tolist(),
        "current_mac_sum": round(float(current_mac), 4),
        "swapped_mac_sum": round(float(swapped_mac), 4),
        "action": action,
    }


def report_near_crossing_decisions(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_hz: np.ndarray,
    match_tolerance: float,
    tracking_options: dict | None = None,
) -> list[dict]:
    decisions: list[dict] = []
    if wave_number.shape[1] < 2 or wave_number.shape[0] < 3:
        return decisions
    ambiguous_gap = float(_tracking_option(tracking_options, "trackingAmbiguousMACGap", 0.25))
    lookahead_points = int(_tracking_option(tracking_options, "trackingLookaheadPoints", 6))
    wave_real = np.real(wave_number)
    for mode_i in range(wave_number.shape[1] - 1):
        for mode_j in range(mode_i + 1, wave_number.shape[1]):
            finite = np.isfinite(wave_real[:, mode_i]) & np.isfinite(wave_real[:, mode_j])
            rows = np.where(finite)[0]
            if rows.size < 2:
                continue
            diff = wave_real[rows, mode_i] - wave_real[rows, mode_j]
            magnitude = np.maximum(np.maximum(np.abs(wave_real[rows, mode_i]), np.abs(wave_real[rows, mode_j])), 1.0)
            close = np.abs(diff) <= np.maximum(2.5 * match_tolerance, 0.08 * magnitude)
            sign_change_rows = rows[1:][diff[:-1] * diff[1:] <= 0]
            candidate_rows = np.unique(np.r_[rows[close], sign_change_rows])
            for segment in split_into_segments(candidate_rows):
                if segment.size == 0:
                    continue
                local_gap = np.abs(wave_real[segment, mode_i] - wave_real[segment, mode_j])
                center = int(segment[int(np.argmin(local_gap))])
                if center <= 0:
                    center = min(center + 1, wave_number.shape[0] - 1)
                mac_matrix = transition_mac_matrix(mode_shapes_raw, root_index, center, mode_i, mode_j)
                if mac_matrix is None:
                    continue
                current_mac = float(mac_matrix[0, 0] + mac_matrix[1, 1])
                swapped_mac = float(mac_matrix[0, 1] + mac_matrix[1, 0])
                look_current, look_swapped = lookahead_tail_mac_scores(
                    root_index,
                    mode_shapes_raw,
                    center,
                    mode_i,
                    mode_j,
                    window=lookahead_points,
                )
                current_score = 0.65 * current_mac + 0.35 * look_current
                swapped_score = 0.65 * swapped_mac + 0.35 * look_swapped
                if current_score >= swapped_score + ambiguous_gap:
                    action = "keep labels; MAC supports true crossing"
                elif swapped_score >= current_score + ambiguous_gap:
                    action = "swap would improve MAC; check if correction was already applied"
                else:
                    action = "ambiguous/near-degenerate; keep smooth assignment"
                item = tracking_decision(
                    "near_crossing_decision",
                    freq_hz,
                    center,
                    mode_i,
                    mode_j,
                    mac_matrix,
                    current_mac,
                    swapped_mac,
                    action,
                )
                item["lookahead_current_mac_sum"] = round(float(look_current), 4)
                item["lookahead_swapped_mac_sum"] = round(float(look_swapped), 4)
                item["identity_score_gap"] = round(float(current_score - swapped_score), 4)
                item["k_gap_rad_per_m"] = round(
                    float(abs(wave_real[center, mode_i] - wave_real[center, mode_j])),
                    4,
                )
                decisions.append(item)
                if len(decisions) >= 80:
                    return decisions
    return decisions


def count_root_reassignments(before: np.ndarray, after: np.ndarray) -> int:
    finite = np.isfinite(before) & np.isfinite(after)
    if not np.any(finite):
        return 0
    return int(np.sum(np.rint(before[finite]).astype(int) != np.rint(after[finite]).astype(int)))


def count_decisions_by_type(decisions: list[dict], decision_type: str) -> int:
    return int(sum(1 for item in decisions if isinstance(item, dict) and item.get("type") == decision_type))


def print_tracking_diagnostics(diagnostics: dict) -> None:
    changed = int(diagnostics.get("hungarian_changed_points", 0))
    row_swaps = int(diagnostics.get("row_swap_corrections", 0))
    tail_swaps = int(diagnostics.get("tail_swap_corrections", 0))
    pol_swaps = int(diagnostics.get("polarization_tail_swap_corrections", 0))
    decisions = diagnostics.get("decisions", [])
    if changed == 0 and row_swaps == 0 and tail_swaps == 0 and pol_swaps == 0 and not decisions:
        return
    print(
        "[SAFE tracking] robust_track_modes: "
        f"{changed} root assignment(s), {row_swaps} row swap(s), {tail_swaps} MAC tail swap(s), "
        f"{pol_swaps} polarization tail swap(s), "
        f"{int(diagnostics.get('near_crossing_decisions', 0))} near-crossing report(s)."
    )
    for item in decisions[:20]:
        freq = item.get("frequency_khz")
        freq_text = f"{freq:.6g} kHz" if isinstance(freq, (int, float)) and np.isfinite(freq) else f"index {item.get('freq_index')}"
        print(
            "[SAFE tracking] "
            f"{item.get('type')} at {freq_text}, modes {item.get('mode_i')}/{item.get('mode_j')}, "
            f"MAC={item.get('mac_matrix')}, current={item.get('current_mac_sum')}, "
            f"swapped={item.get('swapped_mac_sum')}, action={item.get('action')}"
        )


def assemble_traced_mode_shapes(
    mode_shapes_raw: np.ndarray,
    root_index: np.ndarray,
    wave_number: np.ndarray,
) -> np.ndarray:
    ndof = mode_shapes_raw.shape[0]
    num_freq, num_mode = wave_number.shape
    mode_shape_d = np.full((ndof, num_mode, num_freq), np.nan + 0j, dtype=np.complex128)
    for freq_id in range(num_freq):
        for mode_id in range(num_mode):
            if not np.isfinite(wave_number[freq_id, mode_id]):
                continue
            idx = root_index[freq_id, mode_id]
            if np.isfinite(idx):
                mode_shape_d[:, mode_id, freq_id] = mode_shapes_raw[:, int(round(idx)), freq_id]
    return mode_shape_d


def normalize_mode_shape(shape: np.ndarray | None) -> np.ndarray | None:
    if shape is None:
        return None
    values = np.asarray(shape, dtype=np.complex128).reshape(-1).copy()
    if values.size == 0 or not np.all(np.isfinite(values)):
        return None
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        return None
    values /= norm
    idx = int(np.argmax(np.abs(values)))
    if abs(values[idx]) > np.finfo(float).eps:
        values *= np.exp(-1j * np.angle(values[idx]))
    return values


def phase_align_traced_shapes(mode_shape_d: np.ndarray) -> np.ndarray:
    out = np.array(mode_shape_d, copy=True)
    for mode_id in range(out.shape[1]):
        previous = None
        for freq_id in range(out.shape[2]):
            shape = normalize_mode_shape(out[:, mode_id, freq_id])
            if shape is None:
                continue
            if previous is not None:
                overlap = np.vdot(previous, shape)
                if np.isfinite(overlap) and abs(overlap) > np.finfo(float).eps:
                    shape = shape * np.exp(-1j * np.angle(overlap))
            out[:, mode_id, freq_id] = shape
            previous = shape
    return out


def compute_near_crossing_protection(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
) -> np.ndarray:
    """Protect short near-crossing neighborhoods from later smoothing."""

    protected = np.zeros(wave_number.shape, dtype=bool)
    if wave_number.shape[1] < 2:
        return protected
    references = branch_reference_signatures(root_index, mode_shapes_raw)
    signatures = branch_signature_matrix(root_index, mode_shapes_raw)
    wave_real = np.real(wave_number)
    for mode_i in range(wave_number.shape[1] - 1):
        ref_i = references[mode_i]
        if ref_i is None:
            continue
        for mode_j in range(mode_i + 1, wave_number.shape[1]):
            ref_j = references[mode_j]
            if ref_j is None:
                continue
            finite = (
                np.isfinite(wave_real[:, mode_i])
                & np.isfinite(wave_real[:, mode_j])
                & np.all(np.isfinite(signatures[:, mode_i, :]), axis=1)
                & np.all(np.isfinite(signatures[:, mode_j, :]), axis=1)
            )
            rows = np.where(finite)[0]
            if rows.size < 3:
                continue
            ki = wave_real[rows, mode_i]
            kj = wave_real[rows, mode_j]
            gap = np.abs(ki - kj)
            magnitude = np.maximum(np.maximum(np.abs(ki), np.abs(kj)), 1.0)
            close = gap <= np.maximum(1.35 * match_tolerance, 0.065 * magnitude)
            if not np.any(close):
                continue
            competition = modal_identity_competition_rows(signatures, references, rows, mode_i, mode_j)
            close_rows = rows[close & competition]
            for segment in split_into_segments(close_rows):
                if segment.size == 0:
                    continue
                local_gap = np.abs(wave_real[segment, mode_i] - wave_real[segment, mode_j])
                center = int(segment[int(np.argmin(local_gap))])
                start = max(0, center - 3)
                end = min(protected.shape[0], center + 4)
                protected[start:end, mode_i] = True
                protected[start:end, mode_j] = True
    return protected


def modal_identity_competition_rows(
    signatures: np.ndarray,
    references: list[np.ndarray | None],
    rows: np.ndarray,
    mode_i: int,
    mode_j: int,
) -> np.ndarray:
    ref_i = references[mode_i]
    ref_j = references[mode_j]
    if ref_i is None or ref_j is None:
        return np.zeros(rows.shape, dtype=bool)
    ref_distance = signature_array_distance(ref_i, ref_j)
    if ref_distance < 0.22:
        return np.ones(rows.shape, dtype=bool)
    current_cost = np.array(
        [
            signature_array_distance(signatures[row, mode_i, :], ref_i)
            + signature_array_distance(signatures[row, mode_j, :], ref_j)
            for row in rows
        ],
        dtype=float,
    )
    swapped_cost = np.array(
        [
            signature_array_distance(signatures[row, mode_j, :], ref_i)
            + signature_array_distance(signatures[row, mode_i, :], ref_j)
            for row in rows
        ],
        dtype=float,
    )
    close_cost = np.abs(current_cost - swapped_cost) < 0.20
    swapped_better = swapped_cost + 0.08 < current_cost
    mixed_i = np.maximum(signatures[rows, mode_i, 3], signatures[rows, mode_i, 4]) < 0.80
    mixed_j = np.maximum(signatures[rows, mode_j, 3], signatures[rows, mode_j, 4]) < 0.80
    return close_cost | swapped_better | (mixed_i & mixed_j)


def smooth_identity_branches_locally(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
    protected_crossing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth isolated local swaps without crossing protected near-crossings."""

    if wave_number.shape[1] < 2 or wave_number.shape[0] < 3:
        return wave_number, root_index
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    protected = protected_crossing if protected_crossing.shape == wave_number.shape else np.zeros(wave_number.shape, dtype=bool)
    max_iterations = 2
    for _ in range(max_iterations):
        changed = False
        for freq_id in range(1, wave_number.shape[0]):
            for mode_i in range(wave_number.shape[1] - 1):
                for mode_j in range(mode_i + 1, wave_number.shape[1]):
                    if local_smoothing_blocked(protected, freq_id, mode_i, mode_j):
                        continue
                    if not quick_pairwise_swap_candidate(wave_number, freq_id, mode_i, mode_j, match_tolerance):
                        continue
                    if local_swap_improves_continuity(
                        wave_number,
                        root_index,
                        mode_shapes_raw,
                        freq_id,
                        mode_i,
                        mode_j,
                        match_tolerance,
                    ):
                        wave_number[freq_id, mode_i], wave_number[freq_id, mode_j] = wave_number[freq_id, mode_j], wave_number[freq_id, mode_i]
                        root_index[freq_id, mode_i], root_index[freq_id, mode_j] = root_index[freq_id, mode_j], root_index[freq_id, mode_i]
                        changed = True
        if not changed:
            break
    return wave_number, root_index


def local_smoothing_blocked(protected: np.ndarray, freq_id: int, mode_i: int, mode_j: int) -> bool:
    start = max(0, freq_id - 2)
    end = min(protected.shape[0], freq_id + 3)
    return bool(np.any(protected[start:end, [mode_i, mode_j]]))


def local_swap_improves_continuity(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> bool:
    ki = wave_number[freq_id, mode_i]
    kj = wave_number[freq_id, mode_j]
    if not (np.isfinite(ki) and np.isfinite(kj)):
        return False
    pred_i, _, last_i, slope_i = branch_tracking_state(wave_number[:, mode_i], freq_id)
    pred_j, _, last_j, slope_j = branch_tracking_state(wave_number[:, mode_j], freq_id)
    if not (np.isfinite(pred_i) and np.isfinite(pred_j)):
        return False
    scale_i = max(match_tolerance, 0.04 * max(abs(pred_i), abs(last_i), abs(ki), 1.0))
    scale_j = max(match_tolerance, 0.04 * max(abs(pred_j), abs(last_j), abs(kj), 1.0))
    current_cost = abs(np.real(ki) - pred_i) / scale_i + abs(np.real(kj) - pred_j) / scale_j
    swapped_cost = abs(np.real(kj) - pred_i) / scale_i + abs(np.real(ki) - pred_j) / scale_j
    current_slope = _local_slope_cost(np.real(ki), last_i, slope_i) + _local_slope_cost(np.real(kj), last_j, slope_j)
    swapped_slope = _local_slope_cost(np.real(kj), last_i, slope_i) + _local_slope_cost(np.real(ki), last_j, slope_j)
    prev_shape_i = previous_branch_shape(mode_shapes_raw, root_index, freq_id, mode_i)
    prev_shape_j = previous_branch_shape(mode_shapes_raw, root_index, freq_id, mode_j)
    shape_i = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_i)
    shape_j = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_j)
    current_shape = modal_transition_cost(prev_shape_i, shape_i) + modal_transition_cost(prev_shape_j, shape_j)
    swapped_shape = modal_transition_cost(prev_shape_i, shape_j) + modal_transition_cost(prev_shape_j, shape_i)
    current_total = 0.50 * current_cost + 0.25 * current_slope + 0.25 * current_shape
    swapped_total = 0.50 * swapped_cost + 0.25 * swapped_slope + 0.25 * swapped_shape
    return bool(swapped_total + 0.25 < 0.70 * current_total)


def untangle_pairwise_mode_swaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair local branch swaps caused by close roots.

    The eigensolver returns unordered roots at each frequency. The tracer uses
    continuity and MAC, but close roots in anisotropic laminates can still
    exchange columns for one or more frequency points. This pass compares the
    current assignment with a pairwise swapped assignment and keeps the one
    that better follows each branch's local k(f) prediction.
    """

    if wave_number.shape[1] < 2 or wave_number.shape[0] < 3:
        return wave_number, root_index
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    max_iterations = 2 if wave_number.shape[0] > 1200 else 3
    for _ in range(max_iterations):
        changed = False
        for freq_id in range(1, wave_number.shape[0]):
            for mode_i in range(wave_number.shape[1] - 1):
                for mode_j in range(mode_i + 1, wave_number.shape[1]):
                    ki = wave_number[freq_id, mode_i]
                    kj = wave_number[freq_id, mode_j]
                    if not (np.isfinite(ki) and np.isfinite(kj)):
                        continue
                    if not quick_pairwise_swap_candidate(wave_number, freq_id, mode_i, mode_j, match_tolerance):
                        continue
                    pred_i, _, last_i, slope_i = branch_tracking_state(wave_number[:, mode_i], freq_id)
                    pred_j, _, last_j, slope_j = branch_tracking_state(wave_number[:, mode_j], freq_id)
                    if not (np.isfinite(pred_i) and np.isfinite(pred_j)):
                        continue
                    scale_i = max(match_tolerance, 0.04 * max(abs(pred_i), abs(last_i), abs(ki), 1.0))
                    scale_j = max(match_tolerance, 0.04 * max(abs(pred_j), abs(last_j), abs(kj), 1.0))
                    current_cost = abs(np.real(ki) - pred_i) / scale_i + abs(np.real(kj) - pred_j) / scale_j
                    swapped_cost = abs(np.real(kj) - pred_i) / scale_i + abs(np.real(ki) - pred_j) / scale_j
                    current_slope_cost = _local_slope_cost(np.real(ki), last_i, slope_i) + _local_slope_cost(np.real(kj), last_j, slope_j)
                    swapped_slope_cost = _local_slope_cost(np.real(kj), last_i, slope_i) + _local_slope_cost(np.real(ki), last_j, slope_j)
                    prev_shape_i = previous_branch_shape(mode_shapes_raw, root_index, freq_id, mode_i)
                    prev_shape_j = previous_branch_shape(mode_shapes_raw, root_index, freq_id, mode_j)
                    shape_i = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_i)
                    shape_j = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_j)
                    current_shape_cost = modal_transition_cost(prev_shape_i, shape_i) + modal_transition_cost(prev_shape_j, shape_j)
                    swapped_shape_cost = modal_transition_cost(prev_shape_i, shape_j) + modal_transition_cost(prev_shape_j, shape_i)
                    current_total = 0.42 * current_cost + 0.18 * current_slope_cost + 0.40 * current_shape_cost
                    swapped_total = 0.42 * swapped_cost + 0.18 * swapped_slope_cost + 0.40 * swapped_shape_cost
                    close_roots = abs(np.real(ki) - np.real(kj)) <= max(4.0 * match_tolerance, 0.08 * max(abs(np.real(ki)), abs(np.real(kj)), 1.0))
                    shape_prefers_swap = swapped_shape_cost + 0.25 < current_shape_cost
                    shape_rejects_swap = current_shape_cost + 0.20 < swapped_shape_cost
                    strong_improvement = swapped_total + 0.20 < 0.70 * current_total
                    abrupt_current = current_total > 2.0 and swapped_total < current_total - 0.75
                    if close_roots and not shape_rejects_swap and (shape_prefers_swap or strong_improvement or abrupt_current):
                        wave_number[freq_id, mode_i], wave_number[freq_id, mode_j] = wave_number[freq_id, mode_j], wave_number[freq_id, mode_i]
                        root_index[freq_id, mode_i], root_index[freq_id, mode_j] = root_index[freq_id, mode_j], root_index[freq_id, mode_i]
                        changed = True
        if not changed:
            break
    return wave_number, root_index


def quick_pairwise_swap_candidate(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> bool:
    """Cheap gate before expensive MAC/spline checks in row-swap repair."""

    if freq_id <= 0:
        return False
    pi = wave_number[freq_id - 1, mode_i]
    pj = wave_number[freq_id - 1, mode_j]
    ki = wave_number[freq_id, mode_i]
    kj = wave_number[freq_id, mode_j]
    if not (np.isfinite(pi) and np.isfinite(pj) and np.isfinite(ki) and np.isfinite(kj)):
        return False
    pi = float(np.real(pi))
    pj = float(np.real(pj))
    ki = float(np.real(ki))
    kj = float(np.real(kj))
    magnitude = max(abs(pi), abs(pj), abs(ki), abs(kj), 1.0)
    root_gap = abs(ki - kj)
    close_roots = root_gap <= max(3.0 * match_tolerance, 0.08 * magnitude)
    scale = max(match_tolerance, 0.035 * magnitude, 1.0)
    current_jump = (abs(ki - pi) + abs(kj - pj)) / scale
    swapped_jump = (abs(kj - pi) + abs(ki - pj)) / scale
    abrupt = current_jump > 1.35 and swapped_jump + 0.25 < 0.78 * current_jump
    return bool(abrupt or (close_roots and current_jump > 0.55 and swapped_jump + 0.15 < current_jump))


def previous_branch_shape(
    mode_shapes_raw: np.ndarray,
    root_index: np.ndarray,
    freq_id: int,
    mode_id: int,
) -> np.ndarray | None:
    previous = np.where(np.isfinite(root_index[:freq_id, mode_id]))[0]
    if previous.size == 0:
        return None
    return branch_shape_at(mode_shapes_raw, root_index, int(previous[-1]), mode_id)


def lock_branches_to_reference_polarization(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep branches tied to their early displacement-polarization family.

    In laminated composites, two close branches can form an avoided crossing:
    eigenvectors change continuously, but the engineering mode families
    (SH-like vs Lamb-like, or mostly in-plane vs out-of-plane) appear to swap.
    Dispersion plots are usually read in the family-locked convention, so this
    pass assigns each frequency-row root to the branch whose early polarization
    signature it most resembles.
    """

    if wave_number.shape[1] < 2:
        return wave_number, root_index
    references = branch_reference_signatures(root_index, mode_shapes_raw)
    if not any(ref is not None for ref in references):
        return wave_number, root_index
    branch_starts = branch_start_indices(root_index)

    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    max_iterations = 4
    for _ in range(max_iterations):
        changed = False
        for freq_id in range(wave_number.shape[0]):
            for mode_i in range(wave_number.shape[1] - 1):
                ref_i = references[mode_i]
                if ref_i is None or not np.isfinite(wave_number[freq_id, mode_i]):
                    continue
                sig_i = signature_at_assignment(mode_shapes_raw, root_index, freq_id, mode_i)
                if sig_i is None:
                    continue
                for mode_j in range(mode_i + 1, wave_number.shape[1]):
                    ref_j = references[mode_j]
                    if ref_j is None or not np.isfinite(wave_number[freq_id, mode_j]):
                        continue
                    if abs(branch_starts[mode_i] - branch_starts[mode_j]) > 80:
                        continue
                    if reference_signatures_too_similar(ref_i, ref_j):
                        continue
                    sig_j = signature_at_assignment(mode_shapes_raw, root_index, freq_id, mode_j)
                    if sig_j is None:
                        continue
                    ki = float(np.real(wave_number[freq_id, mode_i]))
                    kj = float(np.real(wave_number[freq_id, mode_j]))
                    close_roots = abs(ki - kj) <= max(220.0, 0.18 * max(abs(ki), abs(kj), 1.0))
                    if not close_roots:
                        continue
                    current_signature_cost = signature_array_distance(sig_i, ref_i) + signature_array_distance(sig_j, ref_j)
                    swapped_signature_cost = signature_array_distance(sig_j, ref_i) + signature_array_distance(sig_i, ref_j)
                    if swapped_signature_cost + 0.18 >= current_signature_cost:
                        continue
                    current_k_cost = local_row_k_cost(wave_number, freq_id, mode_i, mode_j, swapped=False)
                    swapped_k_cost = local_row_k_cost(wave_number, freq_id, mode_i, mode_j, swapped=True)
                    if swapped_k_cost > current_k_cost + 1.75 and current_signature_cost < 0.75:
                        continue
                    wave_number[freq_id, mode_i], wave_number[freq_id, mode_j] = wave_number[freq_id, mode_j], wave_number[freq_id, mode_i]
                    root_index[freq_id, mode_i], root_index[freq_id, mode_j] = root_index[freq_id, mode_j], root_index[freq_id, mode_i]
                    changed = True
        if not changed:
            break
    return wave_number, root_index


def repair_tail_mode_swaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair persistent branch exchanges by swapping the remaining tail.

    A close or avoided crossing can make two numerical columns exchange all
    subsequent roots. A row-by-row swap fixes only the current point and leaves
    vertical jumps in k(f). This pass detects a bad boundary where exchanging
    the two *tails* gives both branches a smoother continuation.
    """

    if wave_number.shape[1] < 2 or wave_number.shape[0] < 4:
        return wave_number, root_index
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    max_iterations = 3 if wave_number.shape[0] > 1200 else min(6, wave_number.shape[1] + 2)
    for _ in range(max_iterations):
        best_swap: tuple[float, int, int, int] | None = None
        best_score = 0.0
        for freq_id in range(1, wave_number.shape[0]):
            for mode_i in range(wave_number.shape[1] - 1):
                for mode_j in range(mode_i + 1, wave_number.shape[1]):
                    decision = tail_swap_improvement(
                        wave_number,
                        root_index,
                        mode_shapes_raw,
                        freq_id,
                        mode_i,
                        mode_j,
                        match_tolerance,
                    )
                    if decision is None:
                        continue
                    improvement = decision
                    if improvement > best_score:
                        best_score = improvement
                        best_swap = (improvement, freq_id, mode_i, mode_j)
        if best_swap is None:
            break
        _, freq_id, mode_i, mode_j = best_swap
        swap_branch_tails(wave_number, root_index, freq_id, mode_i, mode_j)
    return wave_number, root_index


def repair_polarization_tail_swaps(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    match_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Swap tails when two close branches exchange polarization identity.

    K-continuity alone follows the mathematical eigenvalue branch. In
    anisotropic laminates, near/avoided crossings can make the S-like and
    SH-like signatures exchange smoothly, so no sharp k jump is present. This
    pass keeps engineering families stable by detecting a persistent signature
    exchange and swapping the remaining branch tails near the closest approach.
    """

    if wave_number.shape[1] < 2 or wave_number.shape[0] < 4:
        return wave_number, root_index, 0
    wave_number = np.array(wave_number, copy=True)
    root_index = np.array(root_index, copy=True)
    max_iterations = 4
    swap_count = 0
    for _ in range(max_iterations):
        references = branch_reference_signatures(root_index, mode_shapes_raw)
        signatures = branch_signature_matrix(root_index, mode_shapes_raw)
        best: tuple[float, int, int, int] | None = None
        for mode_i in range(wave_number.shape[1] - 1):
            ref_i = references[mode_i]
            if ref_i is None:
                continue
            for mode_j in range(mode_i + 1, wave_number.shape[1]):
                ref_j = references[mode_j]
                if ref_j is None:
                    continue
                if reference_signatures_too_similar(ref_i, ref_j):
                    continue
                if abs(float(ref_i[4]) - float(ref_j[4])) < 0.15 and signature_array_distance(ref_i, ref_j) < 0.30:
                    continue
                sig_dist = signature_array_distance(ref_i, ref_j)
                candidate = polarization_tail_swap_candidate(
                    wave_number,
                    signatures,
                    ref_i,
                    ref_j,
                    mode_i,
                    mode_j,
                    match_tolerance,
                    sig_dist,
                )
                if candidate is None:
                    continue
                score, freq_id = candidate
                if best is None or score > best[0]:
                    best = (score, freq_id, mode_i, mode_j)
        if best is None:
            break
        _, freq_id, mode_i, mode_j = best
        swap_branch_tails(wave_number, root_index, freq_id, mode_i, mode_j)
        swap_count += 1
    return wave_number, root_index, swap_count


def branch_signature_matrix(root_index: np.ndarray, mode_shapes_raw: np.ndarray) -> np.ndarray:
    signatures = np.full((root_index.shape[0], root_index.shape[1], 5), np.nan, dtype=float)
    for mode_id in range(root_index.shape[1]):
        valid = np.where(np.isfinite(root_index[:, mode_id]))[0]
        for freq_id in valid:
            sig = signature_at_assignment(mode_shapes_raw, root_index, int(freq_id), mode_id)
            if sig is not None:
                signatures[int(freq_id), mode_id, :] = sig
    return signatures


def polarization_tail_swap_candidate(
    wave_number: np.ndarray,
    signatures: np.ndarray,
    ref_i: np.ndarray,
    ref_j: np.ndarray,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
    ref_signature_distance: float = 0.5,
) -> tuple[float, int] | None:
    valid = (
        np.isfinite(wave_number[:, mode_i])
        & np.isfinite(wave_number[:, mode_j])
        & np.all(np.isfinite(signatures[:, mode_i, :]), axis=1)
        & np.all(np.isfinite(signatures[:, mode_j, :]), axis=1)
    )
    rows = np.where(valid)[0]
    if rows.size < 8:
        return None

    # Adaptive improvement threshold: lower for clearly-different families
    if ref_signature_distance > 0.50:
        improvement_threshold = 0.10
        min_segment = 2
    elif ref_signature_distance > 0.35:
        improvement_threshold = 0.15
        min_segment = 3
    else:
        improvement_threshold = 0.22
        min_segment = 4

    current_cost = np.full(wave_number.shape[0], np.nan, dtype=float)
    swapped_cost = np.full(wave_number.shape[0], np.nan, dtype=float)
    close = np.zeros(wave_number.shape[0], dtype=bool)
    for freq_id in rows:
        sig_i = signatures[freq_id, mode_i, :]
        sig_j = signatures[freq_id, mode_j, :]
        current_cost[freq_id] = signature_array_distance(sig_i, ref_i) + signature_array_distance(sig_j, ref_j)
        swapped_cost[freq_id] = signature_array_distance(sig_j, ref_i) + signature_array_distance(sig_i, ref_j)
        ki = float(np.real(wave_number[freq_id, mode_i]))
        kj = float(np.real(wave_number[freq_id, mode_j]))
        magnitude = max(abs(ki), abs(kj), 1.0)
        close[freq_id] = abs(ki - kj) <= max(2.5 * match_tolerance, 0.22 * magnitude)

    improvement = current_cost - swapped_cost
    prefer_swap = close & np.isfinite(improvement) & (improvement > improvement_threshold)
    best: tuple[float, int] | None = None
    for segment in split_into_segments(np.where(prefer_swap)[0]):
        if segment.size < min_segment:
            continue
        score = float(np.nanmedian(improvement[segment]))
        if not np.isfinite(score) or score <= improvement_threshold:
            continue
        start = choose_polarization_swap_start(wave_number, current_cost, swapped_cost, segment, mode_i, mode_j, match_tolerance)
        if start is None:
            continue
        if best is None or score > best[0]:
            best = (score, start)
    return best


def choose_polarization_swap_start(
    wave_number: np.ndarray,
    current_cost: np.ndarray,
    swapped_cost: np.ndarray,
    segment: np.ndarray,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> int | None:
    first = int(segment[0])
    search_start = max(1, first - 10)
    search_end = min(wave_number.shape[0] - 1, first + 6)
    candidates = np.arange(search_start, search_end + 1)
    candidates = candidates[
        np.isfinite(wave_number[candidates, mode_i])
        & np.isfinite(wave_number[candidates, mode_j])
        & np.isfinite(wave_number[candidates - 1, mode_i])
        & np.isfinite(wave_number[candidates - 1, mode_j])
    ]
    if candidates.size == 0:
        return None
    gap = np.abs(np.real(wave_number[candidates, mode_i]) - np.real(wave_number[candidates, mode_j]))
    start = int(candidates[int(np.argmin(gap))])
    if not polarization_tail_boundary_is_reasonable(wave_number, start, mode_i, mode_j, match_tolerance):
        alternatives = candidates[np.argsort(gap)]
        for candidate in alternatives:
            candidate = int(candidate)
            if polarization_tail_boundary_is_reasonable(wave_number, candidate, mode_i, mode_j, match_tolerance):
                return candidate
        return None
    return start


def polarization_tail_boundary_is_reasonable(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> bool:
    prev_i = float(np.real(wave_number[freq_id - 1, mode_i]))
    prev_j = float(np.real(wave_number[freq_id - 1, mode_j]))
    curr_i = float(np.real(wave_number[freq_id, mode_i]))
    curr_j = float(np.real(wave_number[freq_id, mode_j]))
    magnitude = max(abs(prev_i), abs(prev_j), abs(curr_i), abs(curr_j), 1.0)
    scale = max(match_tolerance, 0.04 * magnitude, 1.0)
    current_jump = (abs(curr_i - prev_i) + abs(curr_j - prev_j)) / scale
    swapped_jump = (abs(curr_j - prev_i) + abs(curr_i - prev_j)) / scale
    return swapped_jump <= max(2.0, current_jump + 1.25)


def tail_swap_improvement(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    mode_shapes_raw: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> float | None:
    prev_i = wave_number[freq_id - 1, mode_i]
    prev_j = wave_number[freq_id - 1, mode_j]
    curr_i = wave_number[freq_id, mode_i]
    curr_j = wave_number[freq_id, mode_j]
    if not (np.isfinite(prev_i) and np.isfinite(prev_j) and np.isfinite(curr_i) and np.isfinite(curr_j)):
        return None
    if not quick_tail_swap_candidate(prev_i, prev_j, curr_i, curr_j, match_tolerance):
        return None
    if not (_tail_has_support(wave_number, freq_id, mode_i) and _tail_has_support(wave_number, freq_id, mode_j)):
        return None

    pred_i, _, last_i, slope_i = branch_tracking_state(wave_number[:, mode_i], freq_id)
    pred_j, _, last_j, slope_j = branch_tracking_state(wave_number[:, mode_j], freq_id)
    if not (np.isfinite(pred_i) and np.isfinite(pred_j)):
        return None

    ki = float(np.real(curr_i))
    kj = float(np.real(curr_j))
    pi = float(np.real(prev_i))
    pj = float(np.real(prev_j))
    scale_i = _tail_swap_scale(match_tolerance, ki, pi, pred_i, last_i)
    scale_j = _tail_swap_scale(match_tolerance, kj, pj, pred_j, last_j)

    current_k_cost = abs(ki - pred_i) / scale_i + abs(kj - pred_j) / scale_j
    swapped_k_cost = abs(kj - pred_i) / scale_i + abs(ki - pred_j) / scale_j
    current_jump_cost = abs(ki - pi) / scale_i + abs(kj - pj) / scale_j
    swapped_jump_cost = abs(kj - pi) / scale_i + abs(ki - pj) / scale_j
    current_slope_cost = _local_slope_cost(ki, last_i, slope_i) + _local_slope_cost(kj, last_j, slope_j)
    swapped_slope_cost = _local_slope_cost(kj, last_i, slope_i) + _local_slope_cost(ki, last_j, slope_j)

    prev_shape_i = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_i)
    prev_shape_j = branch_shape_at(mode_shapes_raw, root_index, freq_id - 1, mode_j)
    shape_i = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_i)
    shape_j = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_j)
    current_shape_cost = modal_transition_cost(prev_shape_i, shape_i) + modal_transition_cost(prev_shape_j, shape_j)
    swapped_shape_cost = modal_transition_cost(prev_shape_i, shape_j) + modal_transition_cost(prev_shape_j, shape_i)

    current_total = 0.42 * current_k_cost + 0.26 * current_jump_cost + 0.12 * current_slope_cost + 0.20 * current_shape_cost
    swapped_total = 0.42 * swapped_k_cost + 0.26 * swapped_jump_cost + 0.12 * swapped_slope_cost + 0.20 * swapped_shape_cost

    max_current_jump = max(abs(ki - pi) / scale_i, abs(kj - pj) / scale_j)
    max_swapped_jump = max(abs(kj - pi) / scale_i, abs(ki - pj) / scale_j)
    if max_current_jump < 1.15:
        return None
    if max_swapped_jump > 0.85 * max_current_jump and swapped_total > 0.55 * current_total:
        return None
    shape_strongly_rejects = swapped_shape_cost > current_shape_cost + 0.90 and current_total < 3.0
    if shape_strongly_rejects:
        return None
    improvement = current_total - swapped_total
    if improvement <= max(0.35, 0.18 * current_total):
        return None
    return float(improvement)


def quick_tail_swap_candidate(
    prev_i: complex,
    prev_j: complex,
    curr_i: complex,
    curr_j: complex,
    match_tolerance: float,
) -> bool:
    """Fast continuity check before expensive tail-swap scoring."""

    pi = float(np.real(prev_i))
    pj = float(np.real(prev_j))
    ki = float(np.real(curr_i))
    kj = float(np.real(curr_j))
    magnitude = max(abs(pi), abs(pj), abs(ki), abs(kj), 1.0)
    scale_i = _tail_swap_scale(match_tolerance, ki, pi)
    scale_j = _tail_swap_scale(match_tolerance, kj, pj)
    current_jump = abs(ki - pi) / scale_i + abs(kj - pj) / scale_j
    swapped_jump = abs(kj - pi) / scale_i + abs(ki - pj) / scale_j
    if current_jump < 1.20:
        return False
    if swapped_jump > 0.72 * current_jump:
        return False
    return abs(ki - kj) <= max(6.0 * match_tolerance, 0.45 * magnitude)


def _tail_has_support(wave_number: np.ndarray, freq_id: int, mode_id: int) -> bool:
    tail = wave_number[freq_id:, mode_id]
    return bool(np.sum(_finite_complex_mask(tail[: min(12, tail.size)])) >= 3)


def _tail_swap_scale(match_tolerance: float, *values: float) -> float:
    finite = [abs(float(value)) for value in values if np.isfinite(value)]
    magnitude = max(finite) if finite else 1.0
    return float(max(20.0, 0.25 * match_tolerance, 0.035 * magnitude))


def swap_branch_tails(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    smooth_transition_halfwidth: int = 5,
) -> None:
    """Swap two branch tails and locally blend the boundary for display.

    The traced roots after the swap are the authoritative modal data.  Any
    local blend is restricted to a short window and the corresponding
    ``root_index`` samples are marked synthetic, so later derivative
    calculations can skip them and use only real eigenpairs.
    """

    # Hard-swap tails from freq_id to end
    for arr in (wave_number, root_index):
        tail_i = np.array(arr[freq_id:, mode_i], copy=True)
        arr[freq_id:, mode_i] = arr[freq_id:, mode_j]
        arr[freq_id:, mode_j] = tail_i

    for mode_id in (mode_i, mode_j):
        _blend_swapped_boundary(wave_number, root_index, freq_id, mode_id, smooth_transition_halfwidth)


def _blend_swapped_boundary(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    freq_id: int,
    mode_id: int,
    smooth_transition_halfwidth: int,
) -> None:
    n_freq = wave_number.shape[0]
    local_halfwidth = max(1, min(int(smooth_transition_halfwidth), 3))
    pre_idx = None
    for f in range(freq_id - 1, -1, -1):
        val = float(np.real(wave_number[f, mode_id]))
        if np.isfinite(val) and val > 0:
            pre_idx = f
            break
    if pre_idx is None:
        return

    post_idx = min(n_freq - 1, freq_id + local_halfwidth)
    while post_idx < n_freq and not (np.isfinite(wave_number[post_idx, mode_id]) and np.real(wave_number[post_idx, mode_id]) > 0):
        post_idx += 1
    if post_idx >= n_freq or post_idx - pre_idx < 2:
        return

    start_value = float(np.real(wave_number[pre_idx, mode_id]))
    end_value = float(np.real(wave_number[post_idx, mode_id]))
    bridge = np.linspace(start_value, end_value, post_idx - pre_idx + 1)
    for row, value in zip(range(pre_idx + 1, post_idx), bridge[1:-1]):
        current = float(np.real(wave_number[row, mode_id]))
        if np.isfinite(current) and abs(current - value) <= 1e-9:
            continue
        wave_number[row, mode_id] = complex(float(value), 0.0)
        root_index[row, mode_id] = np.nan


def _enforce_monotonic(
    wave_number: np.ndarray,
    mode_id: int,
    window_start: int,
    window_end: int,
    min_slope_rad_per_m_per_step: float = 0.3,
) -> None:
    """Ensure k(ω) is strictly increasing with a minimum slope for *mode_id*.

    Without a minimum slope, a blended crossing can produce nearly-flat k(ω)
    segments where dk/dω ≈ 0, which makes group velocity cg = dω/dk spike to
    unphysically large values.  The default *min_slope_rad_per_m_per_step*
    corresponds to cg ≈ 6283 / 0.3 ≈ 21 km/s maximum.
    """
    n_freq = wave_number.shape[0]
    min_slope = max(0.01, float(min_slope_rad_per_m_per_step))
    check_start = max(0, window_start - 1)
    check_end = min(n_freq - 1, window_end + 1)

    for freq in range(check_start + 1, check_end + 1):
        prev = float(np.real(wave_number[freq - 1, mode_id]))
        curr = float(np.real(wave_number[freq, mode_id]))
        if not (np.isfinite(prev) and np.isfinite(curr)):
            continue

        needed = prev + min_slope
        if curr >= needed:
            continue

        # Look ahead to find a value that exceeds the ramp, so we can
        # connect with a steady slope rather than forcing a flat segment.
        next_val = None
        next_idx = None
        for future in range(freq + 1, min(n_freq, freq + 6)):
            future_k = float(np.real(wave_number[future, mode_id]))
            if np.isfinite(future_k) and future_k > prev:
                # Check if this future value is above the ramp from prev
                ramp_to_future = prev + min_slope * (future - freq + 1)
                if future_k >= ramp_to_future - 0.5:
                    next_val = future_k
                    next_idx = future
                    break

        if next_val is not None and next_val > needed:
            # Spread the adjustment across intermediate points with
            # at least the minimum slope.
            n_steps = next_idx - freq + 1
            raw_slope = (next_val - prev) / n_steps
            slope = max(raw_slope, min_slope)
            for offset in range(n_steps):
                wave_number[freq + offset, mode_id] = prev + slope * (offset + 1)
        else:
            wave_number[freq, mode_id] = needed


def branch_start_indices(root_index: np.ndarray) -> np.ndarray:
    starts = np.full(root_index.shape[1], np.inf)
    for mode_id in range(root_index.shape[1]):
        valid = np.where(np.isfinite(root_index[:, mode_id]))[0]
        if valid.size:
            starts[mode_id] = valid[0]
    return starts


def branch_reference_signatures(root_index: np.ndarray, mode_shapes_raw: np.ndarray) -> list[np.ndarray | None]:
    references: list[np.ndarray | None] = []
    for mode_id in range(root_index.shape[1]):
        signatures = []
        valid = np.where(np.isfinite(root_index[:, mode_id]))[0]
        for freq_id in valid[:18]:
            sig = signature_at_assignment(mode_shapes_raw, root_index, int(freq_id), mode_id)
            if sig is not None:
                signatures.append(sig)
            if len(signatures) >= 10:
                break
        if signatures:
            references.append(np.median(np.vstack(signatures), axis=0))
        else:
            references.append(None)
    return references


def signature_at_assignment(
    mode_shapes_raw: np.ndarray,
    root_index: np.ndarray,
    freq_id: int,
    mode_id: int,
) -> np.ndarray | None:
    shape = branch_shape_at(mode_shapes_raw, root_index, freq_id, mode_id)
    return modal_signature(shape)


def signature_array_distance(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    comp_distance = 0.5 * float(np.sum(np.abs(sig_a[:3] - sig_b[:3])))
    family_distance = abs(float(sig_a[4] - sig_b[4]))
    return float(np.clip(0.55 * comp_distance + 0.45 * family_distance, 0.0, 1.0))


def reference_signatures_too_similar(ref_i: np.ndarray, ref_j: np.ndarray) -> bool:
    return signature_array_distance(ref_i, ref_j) < 0.22


def local_row_k_cost(
    wave_number: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    swapped: bool,
) -> float:
    ki = float(np.real(wave_number[freq_id, mode_i]))
    kj = float(np.real(wave_number[freq_id, mode_j]))
    if swapped:
        ki, kj = kj, ki
    cost = 0.0
    count = 0
    for mode_id, value in ((mode_i, ki), (mode_j, kj)):
        prev = previous_finite_value(wave_number[:, mode_id], freq_id)
        nxt = next_finite_value(wave_number[:, mode_id], freq_id)
        scale = max(abs(value), abs(prev) if np.isfinite(prev) else 0.0, abs(nxt) if np.isfinite(nxt) else 0.0, 1.0)
        if np.isfinite(prev):
            cost += abs(value - prev) / scale
            count += 1
        if np.isfinite(nxt):
            cost += abs(nxt - value) / scale
            count += 1
    return cost / max(count, 1)


def previous_finite_value(values: np.ndarray, freq_id: int) -> float:
    valid = np.where(np.isfinite(values[:freq_id]))[0]
    if valid.size == 0:
        return np.nan
    return float(np.real(values[valid[-1]]))


def next_finite_value(values: np.ndarray, freq_id: int) -> float:
    valid = np.where(np.isfinite(values[freq_id + 1 :]))[0]
    if valid.size == 0:
        return np.nan
    idx = int(valid[0] + freq_id + 1)
    return float(np.real(values[idx]))


def _local_slope_cost(candidate: float, last_value: float, last_slope: float) -> float:
    if not np.isfinite(candidate) or not np.isfinite(last_value):
        return 0.0
    candidate_slope = candidate - last_value
    scale = max(abs(candidate_slope), abs(last_slope), 1.0)
    return float(min(abs(candidate_slope - last_slope) / scale, 3.0))


def branch_point_support(wave_number: np.ndarray, mode_id: int, freq_id: int) -> float:
    start = max(0, freq_id - 2)
    end = min(wave_number.shape[0], freq_id + 3)
    local = wave_number[start:end, mode_id]
    support = float(np.sum(_finite_complex_mask(local)))
    support += 1e-3 * float(np.sum(_finite_complex_mask(wave_number[:, mode_id])))
    return support


def discard_short_branches(wave_number: np.ndarray, root_index: np.ndarray, min_branch_points: int) -> tuple[np.ndarray, np.ndarray]:
    valid_counts = np.sum(_finite_complex_mask(wave_number), axis=0)
    keep = valid_counts >= min_branch_points
    if not np.any(keep) and np.any(valid_counts > 0):
        keep[int(np.argmax(valid_counts))] = True
    wave_number = wave_number[:, keep]
    root_index = root_index[:, keep]
    return sort_branches(wave_number, root_index)


def drop_empty_branches(wave_number: np.ndarray, root_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.any(_finite_complex_mask(wave_number), axis=0)
    return wave_number[:, keep], root_index[:, keep]


def sort_branches(wave_number: np.ndarray, root_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if wave_number.shape[1] == 0:
        return wave_number, root_index
    keys: list[tuple[float, float, int]] = []
    for mode_id in range(wave_number.shape[1]):
        valid = np.where(_finite_complex_mask(wave_number[:, mode_id]))[0]
        if valid.size:
            first = int(valid[0])
            first_value = float(np.real(wave_number[first, mode_id]))
        else:
            first = 10**12
            first_value = np.inf
        keys.append((first, first_value, mode_id))
    order = [item[2] for item in sorted(keys)]
    return wave_number[:, order], root_index[:, order]


def apply_tracking_continuity_guard(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    freq_hz: np.ndarray,
    enabled: bool = True,
    max_jump_rad_per_khz: float = 55.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Break implausible one-step branch jumps before velocity postprocessing."""

    if not enabled or wave_number.shape[0] < 2 or wave_number.shape[1] == 0:
        return wave_number, root_index, []
    freq_khz = np.asarray(freq_hz, dtype=float).reshape(-1) / 1e3
    if freq_khz.size != wave_number.shape[0]:
        return wave_number, root_index, []
    out_wave = np.array(wave_number, copy=True)
    out_root = np.array(root_index, copy=True)
    decisions: list[dict] = []
    max_jump_rad_per_khz = float(max_jump_rad_per_khz)
    if not np.isfinite(max_jump_rad_per_khz) or max_jump_rad_per_khz <= 0:
        return wave_number, root_index, []

    for mode_id in range(out_wave.shape[1]):
        k = np.real(out_wave[:, mode_id])
        finite = np.isfinite(k) & (k > 0.0)
        idx = np.where(finite)[0]
        for segment in split_into_segments(idx):
            if segment.size < 2:
                continue
            for left, right in zip(segment[:-1], segment[1:]):
                if not np.isfinite(out_wave[left, mode_id]):
                    continue
                step_khz = max(float(freq_khz[right] - freq_khz[left]), np.finfo(float).eps)
                jump = abs(float(k[right] - k[left]))
                local_limit = tracking_jump_limit(k, int(left), int(right), step_khz, max_jump_rad_per_khz)
                if jump <= local_limit:
                    continue
                out_wave[right, mode_id] = np.nan
                out_root[right, mode_id] = np.nan
                decisions.append(
                    {
                        "mode_id": int(mode_id + 1),
                        "frequency_khz": float(freq_khz[right]),
                        "jump_rad_per_m": float(jump),
                        "limit_rad_per_m": float(local_limit),
                        "action": "insert NaN branch break before this point",
                    }
                )
    return out_wave, out_root, decisions


def tracking_jump_limit(
    k: np.ndarray,
    left: int,
    right: int,
    step_khz: float,
    max_jump_rad_per_khz: float,
) -> float:
    absolute_limit = max_jump_rad_per_khz * max(step_khz, np.finfo(float).eps)
    return absolute_limit


def build_tracking_quality_diagnostics(
    wave_number: np.ndarray,
    root_index: np.ndarray,
    freq_hz: np.ndarray,
    group_velocity: np.ndarray | None = None,
    max_jump_rad_per_khz: float = 55.0,
    velocity_outlier_mask: np.ndarray | None = None,
    mode_shape_d: np.ndarray | None = None,
    min_mac: float = 0.50,
) -> dict:
    wave = np.asarray(wave_number, dtype=np.complex128)
    root = np.asarray(root_index, dtype=float)
    freq_khz = np.asarray(freq_hz, dtype=float).reshape(-1) / 1e3
    if wave.ndim != 2 or root.shape != wave.shape or freq_khz.size != wave.shape[0]:
        return {
            "large_k_jump_count": 0,
            "large_k_jumps": [],
            "branch_birth_count": 0,
            "branch_births": [],
            "branch_death_count": 0,
            "branch_deaths": [],
            "low_mac_assignment_count": 0,
            "low_mac_assignments": [],
            "velocity_outlier_count": 0,
        }

    large_jumps: list[dict] = []
    births: list[dict] = []
    deaths: list[dict] = []
    low_mac_assignments: list[dict] = []
    shapes = np.asarray(mode_shape_d, dtype=np.complex128) if mode_shape_d is not None else None
    shapes_available = (
        shapes is not None
        and shapes.ndim == 3
        and shapes.shape[1] == wave.shape[1]
        and shapes.shape[2] == wave.shape[0]
    )
    min_mac = float(min_mac)
    for mode_id in range(wave.shape[1]):
        valid = np.isfinite(wave[:, mode_id]) & (np.real(wave[:, mode_id]) > 0.0)
        segments = split_into_segments(np.where(valid)[0])
        for segment in segments:
            if segment.size == 0:
                continue
            start = int(segment[0])
            births.append(
                {
                    "mode_id": int(mode_id + 1),
                    "frequency_khz": float(freq_khz[start]),
                    "root_index": _finite_float_or_none(root[start, mode_id]),
                }
            )
            end = int(segment[-1])
            if end < wave.shape[0] - 1:
                deaths.append(
                    {
                        "mode_id": int(mode_id + 1),
                        "frequency_khz": float(freq_khz[end]),
                        "root_index": _finite_float_or_none(root[end, mode_id]),
                    }
                )
            for left, right in zip(segment[:-1], segment[1:]):
                step_khz = max(float(freq_khz[int(right)] - freq_khz[int(left)]), np.finfo(float).eps)
                jump = abs(float(np.real(wave[int(right), mode_id] - wave[int(left), mode_id])))
                limit = tracking_jump_limit(np.real(wave[:, mode_id]), int(left), int(right), step_khz, max_jump_rad_per_khz)
                if jump > limit:
                    large_jumps.append(
                        {
                            "mode_id": int(mode_id + 1),
                            "from_frequency_khz": float(freq_khz[int(left)]),
                            "to_frequency_khz": float(freq_khz[int(right)]),
                            "jump_rad_per_m": float(jump),
                            "limit_rad_per_m": float(limit),
                        }
                    )
                if shapes_available:
                    mac = modal_assurance(shapes[:, mode_id, int(left)], shapes[:, mode_id, int(right)])
                    if np.isfinite(mac) and mac < min_mac:
                        low_mac_assignments.append(
                            {
                                "mode_id": int(mode_id + 1),
                                "from_frequency_khz": float(freq_khz[int(left)]),
                                "to_frequency_khz": float(freq_khz[int(right)]),
                                "mac": float(mac),
                                "min_mac": float(min_mac),
                                "from_root_index": _finite_float_or_none(root[int(left), mode_id]),
                                "to_root_index": _finite_float_or_none(root[int(right), mode_id]),
                            }
                        )

    velocity_outlier_count = 0
    if velocity_outlier_mask is not None:
        velocity_outlier_count = int(np.sum(np.asarray(velocity_outlier_mask, dtype=bool)))
    elif group_velocity is not None:
        group = np.asarray(group_velocity)
        velocity_outlier_count = int(np.sum(~np.isfinite(group) & np.isfinite(wave)))

    return {
        "large_k_jump_count": len(large_jumps),
        "large_k_jumps": large_jumps[:120],
        "branch_birth_count": len(births),
        "branch_births": births[:120],
        "branch_death_count": len(deaths),
        "branch_deaths": deaths[:120],
        "low_mac_assignment_count": len(low_mac_assignments),
        "low_mac_assignments": low_mac_assignments[:120],
        "velocity_outlier_count": velocity_outlier_count,
    }


def _finite_float_or_none(value) -> float | None:
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def compute_group_velocity(
    omega: np.ndarray,
    wave_number: np.ndarray,
    root_index: np.ndarray | None = None,
    wave_number_all: np.ndarray | None = None,
    mode_shape_d: np.ndarray | None = None,
    k2: np.ndarray | None = None,
    k3: np.ndarray | None = None,
    mass: np.ndarray | None = None,
    max_synthetic_gap_points: int | None = 2,
) -> np.ndarray:
    if (
        root_index is None
        or wave_number_all is None
        or mode_shape_d is None
        or k2 is None
        or k3 is None
        or mass is None
    ):
        return _compute_group_velocity_from_display_curve(omega, wave_number)

    display_wave = np.asarray(wave_number, dtype=np.complex128)
    root_index = np.asarray(root_index, dtype=float)
    actual_wave = actual_wave_number_from_root_index(root_index, np.asarray(wave_number_all, dtype=np.complex128))
    group_velocity = np.full(display_wave.shape, np.nan, dtype=np.complex128)
    branch_start = np.full(display_wave.shape[1], np.nan, dtype=float)

    for mode_id in range(display_wave.shape[1]):
        display_valid = np.isfinite(display_wave[:, mode_id]) & (np.real(display_wave[:, mode_id]) > 0)
        actual_valid = (
            display_valid
            & np.isfinite(root_index[:, mode_id])
            & np.isfinite(actual_wave[:, mode_id])
            & (np.real(actual_wave[:, mode_id]) > 0)
        )
        idx = np.where(display_valid)[0]
        if idx.size < 2:
            continue
        branch_start[mode_id] = idx[0]

        for freq_id in np.where(actual_valid)[0]:
            shape = mode_shape_d[:, mode_id, int(freq_id)]
            cg_value = group_velocity_from_eigen_derivative(
                actual_wave[int(freq_id), mode_id],
                omega[int(freq_id)],
                shape,
                k2,
                k3,
                mass,
            )
            if np.isfinite(cg_value):
                group_velocity[int(freq_id), mode_id] = complex(cg_value, 0.0)

        # Fallback to a local numerical derivative on any remaining actual points.
        missing_actual = np.where(actual_valid & ~np.isfinite(group_velocity[:, mode_id]))[0]
        if missing_actual.size:
            for seg in split_into_segments(np.where(actual_valid)[0]):
                if seg.size < 2:
                    continue
                k_real = np.real(actual_wave[seg, mode_id])
                numeric = local_group_velocity(k_real, omega[seg])
                fill = np.isnan(np.real(group_velocity[seg, mode_id])) & np.isfinite(numeric)
                group_velocity[seg[fill], mode_id] = numeric[fill]

    group_velocity = fill_synthetic_group_velocity_segments(
        group_velocity,
        display_wave,
        root_index,
        max_gap_points=max_synthetic_gap_points,
    )
    group_velocity = enforce_zgv_birth_points(group_velocity, display_wave, branch_start)
    group_velocity[~np.isfinite(group_velocity)] = np.nan
    return group_velocity


def _compute_group_velocity_from_display_curve(omega: np.ndarray, wave_number: np.ndarray) -> np.ndarray:
    group_velocity = np.full_like(wave_number, np.nan, dtype=np.complex128)
    branch_start = np.full(wave_number.shape[1], np.nan, dtype=float)
    for mode_id in range(wave_number.shape[1]):
        valid = np.isfinite(wave_number[:, mode_id]) & (np.real(wave_number[:, mode_id]) > 0)
        idx = np.where(valid)[0]
        if idx.size < 2:
            continue
        branch_start[mode_id] = idx[0]
        for seg in split_into_segments(idx):
            if seg.size < 2:
                continue
            k_real = np.real(wave_number[seg, mode_id])
            group_velocity[seg, mode_id] = local_group_velocity(k_real, omega[seg])
    group_velocity = enforce_zgv_birth_points(group_velocity, wave_number, branch_start)
    group_velocity[~np.isfinite(group_velocity)] = np.nan
    return group_velocity


def actual_wave_number_from_root_index(root_index: np.ndarray, wave_number_all: np.ndarray) -> np.ndarray:
    actual = np.full(root_index.shape, np.nan + 0j, dtype=np.complex128)
    for freq_id in range(root_index.shape[0]):
        for mode_id in range(root_index.shape[1]):
            idx = root_index[freq_id, mode_id]
            if np.isfinite(idx):
                root_id = int(round(float(idx)))
                if 0 <= root_id < wave_number_all.shape[1]:
                    actual[freq_id, mode_id] = wave_number_all[freq_id, root_id]
    return actual


def group_velocity_from_eigen_derivative(
    k_value: complex,
    omega_value: float,
    mode_shape: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    mass: np.ndarray,
) -> float:
    if not np.isfinite(omega_value) or omega_value <= 0:
        return np.nan
    shape = np.asarray(mode_shape, dtype=np.complex128).reshape(-1)
    if shape.size == 0 or not np.all(np.isfinite(shape)):
        return np.nan
    norm = float(np.linalg.norm(shape))
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        return np.nan
    qk = 1j * np.asarray(k2, dtype=np.complex128) + 2.0 * complex(k_value) * np.asarray(k3, dtype=np.complex128)
    mass_matrix = np.asarray(mass, dtype=np.complex128)
    denom = 2.0 * float(omega_value) * np.vdot(shape, mass_matrix @ shape)
    if not np.isfinite(denom) or abs(denom) <= np.finfo(float).eps:
        return np.nan
    numer = np.vdot(shape, qk @ shape)
    cg = numer / denom
    if not np.isfinite(cg):
        return np.nan
    return float(np.real(cg))


def fill_synthetic_group_velocity_segments(
    actual_group_velocity: np.ndarray,
    wave_number: np.ndarray,
    root_index: np.ndarray,
    max_gap_points: int | None = None,
) -> np.ndarray:
    out = np.array(actual_group_velocity, copy=True)
    display_wave = np.asarray(wave_number, dtype=np.complex128)
    root_index = np.asarray(root_index, dtype=float)
    for mode_id in range(out.shape[1]):
        display_valid = np.isfinite(display_wave[:, mode_id]) & (np.real(display_wave[:, mode_id]) > 0)
        actual_valid = display_valid & np.isfinite(root_index[:, mode_id]) & np.isfinite(out[:, mode_id])
        synthetic = display_valid & ~np.isfinite(root_index[:, mode_id])
        for seg in split_into_segments(np.where(synthetic)[0]):
            if seg.size == 0:
                continue
            if max_gap_points is not None and seg.size > int(max_gap_points):
                continue
            left_candidates = np.where(actual_valid[: int(seg[0])])[0]
            right_candidates = np.where(actual_valid[int(seg[-1]) + 1 :])[0]
            left_idx = int(left_candidates[-1]) if left_candidates.size else None
            right_idx = int(right_candidates[0] + seg[-1] + 1) if right_candidates.size else None
            if left_idx is None and right_idx is None:
                continue
            if left_idx is None:
                out[seg, mode_id] = out[right_idx, mode_id]
                continue
            if right_idx is None:
                out[seg, mode_id] = out[left_idx, mode_id]
                continue

            left_val = float(np.real(out[left_idx, mode_id]))
            right_val = float(np.real(out[right_idx, mode_id]))
            left_root = root_index[left_idx, mode_id]
            right_root = root_index[right_idx, mode_id]
            same_root = np.isfinite(left_root) and np.isfinite(right_root) and int(round(float(left_root))) == int(round(float(right_root)))
            bridge_rows = np.arange(left_idx, right_idx + 1, dtype=int)

            if left_val * right_val <= 0.0:
                bridge = np.linspace(left_val, right_val, right_idx - left_idx + 1)
                for row, value in zip(range(left_idx + 1, right_idx), bridge[1:-1]):
                    out[row, mode_id] = complex(float(value), 0.0)
            elif min(abs(left_val), abs(right_val)) < 0.35:
                local_wave = np.real(display_wave[bridge_rows, mode_id])
                zero_idx = int(bridge_rows[int(np.argmin(local_wave))])
                if zero_idx <= left_idx:
                    zero_idx = left_idx + 1
                if zero_idx >= right_idx:
                    zero_idx = right_idx - 1
                left_bridge = np.linspace(left_val, 0.0, zero_idx - left_idx + 1)
                right_bridge = np.linspace(0.0, right_val, right_idx - zero_idx + 1)
                for row, value in zip(range(left_idx + 1, zero_idx + 1), left_bridge[1:]):
                    out[row, mode_id] = complex(float(value), 0.0)
                for row, value in zip(range(zero_idx + 1, right_idx), right_bridge[1:-1]):
                    out[row, mode_id] = complex(float(value), 0.0)
            else:
                if not same_root:
                    continue
                bridge = np.linspace(left_val, right_val, right_idx - left_idx + 1)
                for row, value in zip(range(left_idx + 1, right_idx), bridge[1:-1]):
                    out[row, mode_id] = complex(float(value), 0.0)
    return out


def compute_modal_ambiguity_mask(
    wave_number: np.ndarray,
    mode_shape_d: np.ndarray,
    match_tolerance: float,
) -> np.ndarray:
    """Mark near-degenerate regions where a unique modal identity is unsafe."""

    mask = np.zeros(wave_number.shape, dtype=bool)
    if wave_number.shape[1] < 2 or wave_number.shape[0] < 4:
        return mask
    signatures = traced_mode_signature_matrix(mode_shape_d)
    references = traced_mode_reference_signatures(signatures)
    wave_real = np.real(wave_number)
    for mode_i in range(wave_number.shape[1] - 1):
        ref_i = references[mode_i]
        if ref_i is None:
            continue
        for mode_j in range(mode_i + 1, wave_number.shape[1]):
            ref_j = references[mode_j]
            if ref_j is None or reference_signatures_too_similar(ref_i, ref_j):
                continue
            finite = (
                np.isfinite(wave_real[:, mode_i])
                & np.isfinite(wave_real[:, mode_j])
                & np.all(np.isfinite(signatures[:, mode_i, :]), axis=1)
                & np.all(np.isfinite(signatures[:, mode_j, :]), axis=1)
            )
            rows = np.where(finite)[0]
            if rows.size == 0:
                continue
            ki = wave_real[rows, mode_i]
            kj = wave_real[rows, mode_j]
            gap = np.abs(ki - kj)
            magnitude = np.maximum(np.maximum(np.abs(ki), np.abs(kj)), 1.0)
            close = gap <= np.maximum(1.20 * match_tolerance, 0.055 * magnitude)
            if not np.any(close):
                continue
            current_cost = np.array(
                [
                    signature_array_distance(signatures[row, mode_i, :], ref_i)
                    + signature_array_distance(signatures[row, mode_j, :], ref_j)
                    for row in rows
                ],
                dtype=float,
            )
            swapped_cost = np.array(
                [
                    signature_array_distance(signatures[row, mode_j, :], ref_i)
                    + signature_array_distance(signatures[row, mode_i, :], ref_j)
                    for row in rows
                ],
                dtype=float,
            )
            identity_competition = np.abs(current_cost - swapped_cost) < 0.18
            ambiguous_rows = rows[close & identity_competition]
            max_segment_points = max(8, min(80, int(round(0.04 * mask.shape[0]))))
            for segment in split_into_segments(ambiguous_rows):
                if segment.size == 0 or segment.size > max_segment_points:
                    continue
                start = max(0, int(segment[0]) - 2)
                end = min(mask.shape[0], int(segment[-1]) + 3)
                mask[start:end, mode_i] = True
                mask[start:end, mode_j] = True
    return mask


def traced_mode_reference_signatures(signatures: np.ndarray) -> list[np.ndarray | None]:
    references: list[np.ndarray | None] = []
    for mode_id in range(signatures.shape[1]):
        valid = np.where(np.all(np.isfinite(signatures[:, mode_id, :]), axis=1))[0]
        if valid.size == 0:
            references.append(None)
            continue
        sample = valid[: min(12, valid.size)]
        references.append(np.median(signatures[sample, mode_id, :], axis=0))
    return references


def traced_mode_signature_matrix(mode_shape_d: np.ndarray) -> np.ndarray:
    signatures = np.full((mode_shape_d.shape[2], mode_shape_d.shape[1], 5), np.nan, dtype=float)
    for mode_id in range(mode_shape_d.shape[1]):
        for freq_id in range(mode_shape_d.shape[2]):
            sig = modal_signature(mode_shape_d[:, mode_id, freq_id])
            if sig is not None:
                signatures[freq_id, mode_id, :] = sig
    return signatures


def split_into_segments(idx: np.ndarray) -> list[np.ndarray]:
    if idx.size == 0:
        return []
    cuts = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts + 1, idx.size]
    return [idx[start:end] for start, end in zip(starts, ends)]


def local_group_velocity(k_real: np.ndarray, omega_segment: np.ndarray) -> np.ndarray:
    cg = np.full(k_real.shape, np.nan, dtype=float)
    n = k_real.size
    if n == 2:
        dk = k_real[1] - k_real[0]
        if abs(dk) > np.finfo(float).eps:
            cg[:] = (omega_segment[1] - omega_segment[0]) / dk
        return cg
    radius = 2
    for point_id in range(n):
        left = max(0, point_id - radius)
        right = min(n - 1, point_id + radius)
        if right - left + 1 < 3:
            if left == 0:
                right = min(n - 1, left + 2)
            else:
                left = max(0, right - 2)
        k_window = k_real[left : right + 1]
        om_window = omega_segment[left : right + 1]
        _, unique_idx = np.unique(k_window, return_index=True)
        unique_idx = np.sort(unique_idx)
        k_unique = k_window[unique_idx]
        om_unique = om_window[unique_idx]
        if k_unique.size >= 3:
            center = float(np.mean(k_unique))
            scale = float(np.max(np.abs(k_unique - center)))
            if scale <= np.finfo(float).eps:
                continue
            degree = min(2, k_unique.size - 1)
            coeff = np.polyfit((k_unique - center) / scale, om_unique, degree)
            deriv = np.polyder(coeff)
            x0 = (k_real[point_id] - center) / scale
            cg[point_id] = np.polyval(deriv, x0) / scale
        elif k_unique.size == 2:
            dk = k_unique[1] - k_unique[0]
            if abs(dk) > np.finfo(float).eps:
                cg[point_id] = (om_unique[1] - om_unique[0]) / dk
    return cg


def fill_endpoint_group_velocity(group_segment: np.ndarray) -> np.ndarray:
    """Use nearest interior derivative when an endpoint derivative is missing."""

    values = np.array(group_segment, copy=True)
    finite = np.where(np.isfinite(values))[0]
    if finite.size == 0:
        return values
    if values.size >= 2:
        first_interior = finite[finite > 0]
        if first_interior.size and (not np.isfinite(values[0])):
            values[0] = values[int(first_interior[0])]
        last_interior = finite[finite < values.size - 1]
        if last_interior.size and (not np.isfinite(values[-1])):
            values[-1] = values[int(last_interior[-1])]
    return values


def enforce_zgv_birth_points(group_velocity: np.ndarray, wave_number: np.ndarray, branch_start: np.ndarray) -> np.ndarray:
    starts = branch_start[np.isfinite(branch_start) & (branch_start > 0)].astype(int)
    if starts.size == 0:
        return group_velocity
    for freq_id in np.unique(starts):
        modes_here = np.where(branch_start == freq_id)[0]
        partner_modes = np.where(np.abs(branch_start - freq_id) <= 1)[0]
        if modes_here.size >= 2 or partner_modes.size >= 2:
            for mode_id in modes_here:
                group_velocity[freq_id, mode_id] = 0.0
    for mode_id, freq_value in enumerate(branch_start):
        if not np.isfinite(freq_value) or freq_value <= 0:
            continue
        freq_id = int(freq_value)
        if np.isfinite(wave_number[freq_id, mode_id]) and np.real(wave_number[freq_id, mode_id]) > 20:
            group_velocity[freq_id, mode_id] = 0.0
    return group_velocity


def first_following_group_velocity(values: np.ndarray, freq_id: int) -> complex:
    current = values[freq_id]
    following = np.where(np.isfinite(values[freq_id + 1 :]))[0]
    if following.size == 0:
        return current
    next_value = values[int(following[0] + freq_id + 1)]
    if not np.isfinite(current) or abs(np.real(current)) <= 0.05 * max(abs(np.real(next_value)), 1.0):
        return next_value
    return current


def suppress_velocity_spikes(
    wave_number: np.ndarray,
    phase_velocity: np.ndarray,
    group_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase_velocity = np.array(phase_velocity, copy=True)
    group_velocity = np.array(group_velocity, copy=True)
    outlier_mask = np.zeros(wave_number.shape, dtype=bool)
    phase_km = np.abs(np.real(phase_velocity)) / 1e3
    group_km = np.abs(np.real(group_velocity)) / 1e3
    wave_real = np.real(wave_number)
    for mode_id in range(wave_number.shape[1]):
        valid = np.isfinite(wave_real[:, mode_id]) & (wave_real[:, mode_id] > 0)
        if np.sum(valid) < 3:
            continue
        k_values = wave_real[valid, mode_id]
        small_k = max(20.0, 0.015 * percentile_value(k_values, 90))
        phase_limit = robust_velocity_limit(phase_km[valid, mode_id], 18.0, 25.0)
        group_limit = robust_velocity_limit(group_km[valid, mode_id], 18.0, 25.0)
        mode_mask = np.zeros(valid.shape, dtype=bool)
        mode_mask[valid] = (
            (phase_km[valid, mode_id] > phase_limit)
            | (group_km[valid, mode_id] > group_limit)
            | ((wave_real[valid, mode_id] < small_k) & (phase_km[valid, mode_id] > 20.0))
        )
        mode_mask = expand_isolated_velocity_spikes(mode_mask, phase_km[:, mode_id], group_km[:, mode_id])
        outlier_mask[:, mode_id] = mode_mask
    phase_outlier_mask = outlier_mask.copy()
    group_velocity, birth_jump_mask = suppress_left_edge_group_jumps(group_velocity)
    outlier_mask |= birth_jump_mask
    phase_velocity[phase_outlier_mask] = np.nan
    group_velocity[outlier_mask] = np.nan
    return phase_velocity, group_velocity, outlier_mask


def robust_velocity_limit(values: np.ndarray, floor_value: float, ceiling_value: float) -> float:
    vals = np.sort(values[np.isfinite(values) & (values > 0)])
    if vals.size == 0:
        return floor_value
    core = vals[: max(1, int(np.floor(0.90 * vals.size)))]
    baseline = float(np.median(core))
    upper = percentile_value(core, 75)
    lower = percentile_value(core, 25)
    iqr = max(upper - lower, 0.25 * baseline)
    return float(min(max(floor_value, upper + 8.0 * iqr), ceiling_value))


def expand_isolated_velocity_spikes(mask: np.ndarray, phase_km: np.ndarray, group_km: np.ndarray) -> np.ndarray:
    mask = np.array(mask, copy=True)
    for idx in np.where(mask)[0]:
        window = slice(max(0, idx - 1), min(mask.size, idx + 2))
        if np.any(phase_km[window] > 60.0) or np.any(group_km[window] > 60.0):
            mask[window] = True
    return mask


def suppress_left_edge_group_jumps(group_velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace artificial left-edge zero-to-fast group-velocity line segments."""

    group_velocity = np.array(group_velocity, copy=True)
    mask = np.zeros(group_velocity.shape, dtype=bool)
    if group_velocity.size == 0:
        return group_velocity, mask
    group_km = np.abs(np.real(group_velocity)) / 1e3
    for mode_id in range(group_velocity.shape[1]):
        finite = np.where(np.isfinite(group_velocity[:, mode_id]))[0]
        if finite.size < 2:
            continue
        first = int(finite[0])
        second = int(finite[1])
        if first != 0:
            continue
        first_value = group_km[first, mode_id]
        second_value = group_km[second, mode_id]
        if first_value <= 0.15 and second_value >= 1.0:
            group_velocity[first, mode_id] = group_velocity[second, mode_id]
    return group_velocity, mask


def percentile_value(values: np.ndarray, pct: float) -> float:
    vals = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    if vals.size == 0:
        return np.nan
    position = (vals.size - 1) * pct / 100.0
    left = int(np.floor(position))
    right = int(np.ceil(position))
    if left == right:
        return float(vals[left])
    weight = position - left
    return float((1.0 - weight) * vals[left] + weight * vals[right])


def _repair_diabatic_group_velocity(
    group_velocity: np.ndarray,
    wave_number: np.ndarray,
    mode_shape_d: np.ndarray,
    match_tolerance: float,
) -> np.ndarray:
    """Swap group-velocity tails at avoided crossings so each physical family
    keeps a consistent cg identity, then smooth the transition.

    The wave_number curves are NOT modified — only the group_velocity array
    is repaired so that, e.g., the S1 mode does not show a spurious cg plunge
    at a veering where it briefly exchanges character with an SH mode.

    Returns a new group_velocity array (the input is not mutated).
    """
    if group_velocity.shape[1] < 2 or group_velocity.shape[0] < 4:
        return group_velocity

    cg = np.array(group_velocity, copy=True)
    signatures = _traced_mode_signature_matrix(mode_shape_d)
    references = _traced_mode_reference_signatures(signatures)
    n_freq, n_mode = cg.shape

    max_iterations = 4
    for _ in range(max_iterations):
        best = None  # (improvement, freq_id, mode_i, mode_j)
        for mode_i in range(n_mode - 1):
            ref_i = references[mode_i]
            if ref_i is None:
                continue
            for mode_j in range(mode_i + 1, n_mode):
                ref_j = references[mode_j]
                if ref_j is None:
                    continue
                if reference_signatures_too_similar(ref_i, ref_j):
                    continue
                if (
                    abs(float(ref_i[4]) - float(ref_j[4])) < 0.15
                    and signature_array_distance(ref_i, ref_j) < 0.30
                ):
                    continue
                candidate = _cg_tail_swap_candidate(
                    wave_number, signatures, ref_i, ref_j,
                    mode_i, mode_j, match_tolerance,
                )
                if candidate is None:
                    continue
                score, freq_id = candidate
                if best is None or score > best[0]:
                    best = (score, freq_id, mode_i, mode_j)
        if best is None:
            break
        _, freq_id, mode_i, mode_j = best
        # Swap CG tails from freq_id to end
        tail_i = np.array(cg[freq_id:, mode_i], copy=True)
        cg[freq_id:, mode_i] = cg[freq_id:, mode_j]
        cg[freq_id:, mode_j] = tail_i
        # Smooth the transition over a narrow window
        _smooth_cg_transition(cg, freq_id, mode_i, mode_j)

    return cg


def _cg_tail_swap_candidate(
    wave_number: np.ndarray,
    signatures: np.ndarray,
    ref_i: np.ndarray,
    ref_j: np.ndarray,
    mode_i: int,
    mode_j: int,
    match_tolerance: float,
) -> tuple[float, int] | None:
    """Mirrors ``polarization_tail_swap_candidate`` but uses wavenumber
    proximity only to gate the search; the score is based on signature
    distance improvement, same as the k-domain version."""
    valid = (
        np.isfinite(wave_number[:, mode_i])
        & np.isfinite(wave_number[:, mode_j])
        & np.all(np.isfinite(signatures[:, mode_i, :]), axis=1)
        & np.all(np.isfinite(signatures[:, mode_j, :]), axis=1)
    )
    rows = np.where(valid)[0]
    if rows.size < 8:
        return None

    ref_dist = signature_array_distance(ref_i, ref_j)
    if ref_dist > 0.50:
        improvement_threshold = 0.10
        min_segment = 2
    elif ref_dist > 0.35:
        improvement_threshold = 0.15
        min_segment = 3
    else:
        improvement_threshold = 0.22
        min_segment = 4

    current_cost = np.full(wave_number.shape[0], np.nan, dtype=float)
    swapped_cost = np.full(wave_number.shape[0], np.nan, dtype=float)
    close = np.zeros(wave_number.shape[0], dtype=bool)
    for freq_id in rows:
        sig_i = signatures[freq_id, mode_i, :]
        sig_j = signatures[freq_id, mode_j, :]
        current_cost[freq_id] = (
            signature_array_distance(sig_i, ref_i)
            + signature_array_distance(sig_j, ref_j)
        )
        swapped_cost[freq_id] = (
            signature_array_distance(sig_j, ref_i)
            + signature_array_distance(sig_i, ref_j)
        )
        ki = float(np.real(wave_number[freq_id, mode_i]))
        kj = float(np.real(wave_number[freq_id, mode_j]))
        magnitude = max(abs(ki), abs(kj), 1.0)
        close[freq_id] = abs(ki - kj) <= max(2.5 * match_tolerance, 0.22 * magnitude)

    improvement = current_cost - swapped_cost
    prefer_swap = close & np.isfinite(improvement) & (improvement > improvement_threshold)

    best = None
    for segment in split_into_segments(np.where(prefer_swap)[0]):
        if segment.size < min_segment:
            continue
        score = float(np.nanmedian(improvement[segment]))
        if not np.isfinite(score) or score <= improvement_threshold:
            continue
        start = choose_polarization_swap_start(
            wave_number, current_cost, swapped_cost, segment,
            mode_i, mode_j, match_tolerance,
        )
        if start is None:
            continue
        if best is None or score > best[0]:
            best = (score, start)
    return best


def _smooth_cg_transition(
    cg: np.ndarray,
    freq_id: int,
    mode_i: int,
    mode_j: int,
    halfwidth: int = 4,
) -> None:
    """Smooth the CG swap at *freq_id* with linear interpolation.

    The swap may leave a small jump.  We bridge the pre-swap and post-swap
    CG values with a straight-line ramp so the transition is invisible in
    the group-velocity plot.
    """
    n_freq = cg.shape[0]
    window_start = max(0, freq_id - halfwidth)
    window_end = min(n_freq - 1, freq_id + halfwidth)
    if window_end - window_start < 2:
        return

    for mode_id in (mode_i, mode_j):
        # Find the last pre-window and first post-window valid CG values
        pre_val = None
        pre_idx = None
        for f in range(window_start, freq_id):
            val = float(np.real(cg[f, mode_id]))
            if np.isfinite(val):
                pre_val = val
                pre_idx = f
        post_val = None
        post_idx = None
        for f in range(freq_id, window_end + 1):
            val = float(np.real(cg[f, mode_id]))
            if np.isfinite(val):
                post_val = val
                post_idx = f
                break
        if (
            pre_val is not None
            and post_val is not None
            and post_idx is not None
            and pre_idx is not None
            and post_idx > pre_idx
        ):
            n_steps = post_idx - pre_idx
            slope = (post_val - pre_val) / n_steps
            for offset in range(1, n_steps):
                cg[pre_idx + offset, mode_id] = pre_val + slope * offset


def _traced_mode_signature_matrix(mode_shape_d: np.ndarray) -> np.ndarray:
    """Signature matrix [n_freq, n_mode, 5] from traced mode shapes."""
    n_freq = mode_shape_d.shape[2]
    n_mode = mode_shape_d.shape[1]
    sigs = np.full((n_freq, n_mode, 5), np.nan, dtype=float)
    for m in range(n_mode):
        for f in range(n_freq):
            sig = modal_signature(mode_shape_d[:, m, f])
            if sig is not None:
                sigs[f, m, :] = sig
    return sigs


def _traced_mode_reference_signatures(signatures: np.ndarray) -> list[np.ndarray | None]:
    """Reference signatures from the first 10 valid samples of each mode."""
    refs: list[np.ndarray | None] = []
    for mode_id in range(signatures.shape[1]):
        valid = np.where(np.all(np.isfinite(signatures[:, mode_id, :]), axis=1))[0]
        if valid.size == 0:
            refs.append(None)
        else:
            sample = valid[: min(10, valid.size)]
            refs.append(np.median(signatures[sample, mode_id, :], axis=0))
    return refs
