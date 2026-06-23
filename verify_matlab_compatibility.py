"""Run the default laminate case in Python and MATLAB and compare curves.

The verification follows ``safe_laminated_composite.m``:

- 10 plies, all 0 deg, 0.20 mm each
- 1 kHz frequency step by default
- 0:10:90 deg propagation directions by default
- MATLAB-style complex linearization, greedy branch tracing, and numerical
  group velocity from the traced k-f curve
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from safe_dispersion.config import default_config
from safe_dispersion.solver import safe_run


PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent
MATLAB_SOURCE = REPO_ROOT / "safe_laminated_composite.m"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "matlab_compatibility"


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    directions = parse_direction_expr(args.directions)
    print(f"Python solve: directions={directions.tolist()}, step={args.step_khz:g} kHz, end={args.end_khz:g} kHz")
    python_result = run_python_reference(directions, args.step_khz, args.end_khz)

    matlab_summary_path = output_dir / "matlab_reference_summary.mat"
    matlab_script_path = output_dir / "run_matlab_reference_0_90.m"
    matlab_exe = args.matlab or find_matlab()
    if not matlab_exe:
        raise RuntimeError("MATLAB executable was not found. Pass --matlab D:/MATLAB/R2024a/bin/matlab.exe.")

    write_matlab_reference_script(
        matlab_script_path,
        matlab_summary_path,
        directions,
        args.step_khz,
        args.end_khz,
    )
    run_matlab(matlab_exe, matlab_script_path)
    matlab_summary = load_matlab_summary(matlab_summary_path)

    summary = compare_results(
        python_result,
        matlab_summary,
        wave_rtol=args.wave_rtol,
        velocity_rtol=args.velocity_rtol,
    )
    summary["python"] = {
        "directions": directions.tolist(),
        "step_khz": args.step_khz,
        "end_khz": args.end_khz,
    }
    summary["matlab"] = {
        "exe": str(matlab_exe),
        "script": str(matlab_script_path),
        "summary_mat": str(matlab_summary_path),
    }

    summary_path = output_dir / "compatibility_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Summary written to {summary_path}")
    return 0 if summary["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directions", default="0:10:90", help="MATLAB-style direction vector, default 0:10:90.")
    parser.add_argument("--step-khz", type=float, default=1.0)
    parser.add_argument("--end-khz", type=float, default=2000.0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--matlab", default=None, help="Path to matlab.exe. Defaults to PATH lookup.")
    parser.add_argument("--wave-rtol", type=float, default=1.0e-5)
    parser.add_argument("--velocity-rtol", type=float, default=1.0e-3)
    return parser.parse_args()


def parse_direction_expr(expr: str) -> np.ndarray:
    text = str(expr).strip()
    parts = [part.strip() for part in text.split(":")]
    if len(parts) == 3:
        start, step, stop = (float(part) for part in parts)
        count = int(np.floor((stop - start) / step + 1e-12)) + 1
        return start + step * np.arange(count, dtype=float)
    values = [float(part) for part in re.split(r"[,\s]+", text) if part]
    if not values:
        raise ValueError("At least one direction is required.")
    return np.asarray(values, dtype=float)


def run_python_reference(directions: np.ndarray, step_khz: float, end_khz: float) -> dict:
    config = default_config("laminate")
    config["frequency"]["stepKHz"] = float(step_khz)
    config["frequency"]["endKHz"] = float(end_khz)
    config["frequency"]["currentKHz"] = min(float(end_khz), 100.0)
    config["direction"]["mode"] = "multi"
    config["direction"]["displayDeg"] = float(directions[0])
    config["direction"]["scanDeg"] = directions
    config["solver"]["directionWorkers"] = 1
    return safe_run(config, progress=lambda _frac, _msg: None)


def find_matlab() -> str | None:
    found = shutil.which("matlab")
    if found:
        return found
    fallback = Path("D:/MATLAB/R2024a/bin/matlab.exe")
    return str(fallback) if fallback.exists() else None


def write_matlab_reference_script(
    script_path: Path,
    summary_path: Path,
    directions: np.ndarray,
    step_khz: float,
    end_khz: float,
) -> None:
    text = MATLAB_SOURCE.read_text(encoding="utf-8")
    text = re.sub(r"solve_mode\s*=\s*'[^']*';", "solve_mode = 'multi';", text, count=1)
    text = re.sub(r"direction_scan_deg\s*=\s*[^;]+;", f"direction_scan_deg = {matlab_vector(directions)};", text, count=1)
    text = re.sub(r"f_step_khz\s*=\s*[^;]+;", f"f_step_khz = {step_khz:.12g};", text, count=1)
    text = re.sub(r"f_end_khz\s*=\s*[^;]+;", f"f_end_khz = {end_khz:.12g};", text, count=1)

    plot_marker = "%% Plot results"
    export_marker = "%% Export results to workspace"
    before_plot, after_plot = text.split(plot_marker, 1)
    _plot_block, after_export_marker = after_plot.split(export_marker, 1)
    text = before_plot + plot_marker + "\npolar_data = [];\n\n" + export_marker + after_export_marker

    save_path = matlab_quote(summary_path)
    summary_code = f"""

matlab_summary = struct();
matlab_summary.direction_deg = reshape([directional_results.direction_deg], 1, []);
matlab_summary.frequency_vector_hz = freq_hz;
matlab_summary.directions = repmat(struct( ...
    'direction_deg', [], ...
    'wave_number_rad_per_m', [], ...
    'phase_velocity_m_per_s', [], ...
    'group_velocity_m_per_s', []), numel(directional_results), 1);
for direction_id = 1:numel(directional_results)
    matlab_summary.directions(direction_id).direction_deg = directional_results(direction_id).direction_deg;
    matlab_summary.directions(direction_id).wave_number_rad_per_m = directional_results(direction_id).wave_number_rad_per_m;
    matlab_summary.directions(direction_id).phase_velocity_m_per_s = directional_results(direction_id).phase_velocity_m_per_s;
    matlab_summary.directions(direction_id).group_velocity_m_per_s = directional_results(direction_id).group_velocity_m_per_s;
end
save('{save_path}', 'matlab_summary', '-v7');
"""
    text = text.replace(
        "assignin('base', 'safe_laminated_composite_results', results);\n\n\nfunction result = solve_laminate_direction",
        "assignin('base', 'safe_laminated_composite_results', results);\n"
        + summary_code
        + "\n\nfunction result = solve_laminate_direction",
        1,
    )
    script_path.write_text(text, encoding="utf-8")


def matlab_vector(values: np.ndarray) -> str:
    return "[" + " ".join(f"{float(value):.12g}" for value in values) + "]"


def matlab_quote(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def run_matlab(matlab_exe: str, script_path: Path) -> None:
    command = [str(matlab_exe), "-batch", f"run('{matlab_quote(script_path)}')"]
    print("MATLAB solve:", " ".join(command))
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def load_matlab_summary(path: Path) -> dict:
    try:
        from scipy.io import loadmat
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("scipy is required to load MATLAB verification output.") from exc
    payload = loadmat(path, simplify_cells=True)
    return payload["matlab_summary"]


def compare_results(
    python_result: dict,
    matlab_summary: dict,
    wave_rtol: float,
    velocity_rtol: float,
) -> dict:
    py_dirs = {
        round(float(item["direction_deg"]), 12): item
        for item in python_result["directional_results"]
    }
    mat_dirs = as_list(matlab_summary["directions"])
    comparisons: list[dict[str, Any]] = []
    passed = True

    for mat_item in mat_dirs:
        direction = round(float(mat_item["direction_deg"]), 12)
        py_item = py_dirs.get(direction)
        if py_item is None:
            comparisons.append({"direction_deg": direction, "passed": False, "reason": "missing Python direction"})
            passed = False
            continue
        direction_summary = {
            "direction_deg": direction,
            "wave_number_rad_per_m": compare_array(
                py_item["wave_number_rad_per_m"],
                mat_item["wave_number_rad_per_m"],
                wave_rtol,
            ),
            "phase_velocity_m_per_s": compare_array(
                py_item["phase_velocity_m_per_s"],
                mat_item["phase_velocity_m_per_s"],
                velocity_rtol,
            ),
            "group_velocity_m_per_s": compare_array(
                py_item["group_velocity_m_per_s"],
                mat_item["group_velocity_m_per_s"],
                velocity_rtol,
            ),
        }
        direction_summary["passed"] = all(
            direction_summary[key]["passed"]
            for key in ("wave_number_rad_per_m", "phase_velocity_m_per_s", "group_velocity_m_per_s")
        )
        passed = passed and direction_summary["passed"]
        comparisons.append(direction_summary)

    return {
        "passed": bool(passed),
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
    }


def as_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return [value.item()]
        return value.reshape(-1).tolist()
    return [value]


def compare_array(python_values: Any, matlab_values: Any, rtol: float) -> dict:
    py = np.real(np.asarray(python_values, dtype=np.complex128))
    mat = np.real(np.asarray(matlab_values, dtype=np.complex128))
    result = {
        "shape_python": list(py.shape),
        "shape_matlab": list(mat.shape),
        "rtol": float(rtol),
    }
    if py.shape != mat.shape:
        result.update(
            {
                "passed": False,
                "reason": "shape mismatch",
                "finite_mismatch_count": None,
                "max_abs_error": None,
                "max_relative_error": None,
            }
        )
        return result

    finite_py = np.isfinite(py)
    finite_mat = np.isfinite(mat)
    finite_mismatch = int(np.count_nonzero(finite_py != finite_mat))
    common = finite_py & finite_mat
    if np.any(common):
        abs_error = np.abs(py[common] - mat[common])
        scale = np.maximum(np.abs(mat[common]), 1.0)
        max_abs_error = float(np.max(abs_error))
        max_relative_error = float(np.max(abs_error / scale))
    else:
        max_abs_error = 0.0
        max_relative_error = 0.0
    result.update(
        {
            "passed": finite_mismatch == 0 and max_relative_error <= float(rtol),
            "finite_mismatch_count": finite_mismatch,
            "max_abs_error": max_abs_error,
            "max_relative_error": max_relative_error,
        }
    )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
