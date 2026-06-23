"""Time the default laminate SAFE solve for quick performance checks."""

from __future__ import annotations

import argparse
import time

import numpy as np

from safe_dispersion.config import default_config, parse_vector_expression
from safe_dispersion.solver import safe_run


def main() -> int:
    args = parse_args()
    directions = parse_vector_expression(args.directions)
    if args.compare_workers is not None:
        baseline_result, baseline_elapsed = run_case(args, directions, int(args.compare_workers))
        result, elapsed = run_case(args, directions, int(args.workers))
        comparison = compare_results(baseline_result, result)
        print(f"Baseline workers={args.compare_workers}: {baseline_elapsed:.3f} s")
        print(f"Candidate workers={args.workers}: {elapsed:.3f} s")
        print(f"Finite mismatch count: {comparison['finite_mismatch_count']}")
        print(f"Max wave abs error: {comparison['max_wave_abs_error']:.12g}")
        print(f"Max phase abs error: {comparison['max_phase_abs_error']:.12g}")
        print(f"Max group abs error: {comparison['max_group_abs_error']:.12g}")
        return 0 if comparison["finite_mismatch_count"] == 0 else 1

    result, elapsed = run_case(args, directions, int(args.workers))
    directional = result.get("directional_results", [result])
    finite_points = sum(int(np.sum(np.isfinite(item["wave_number_rad_per_m"]))) for item in directional)
    shapes = [tuple(np.asarray(item["wave_number_rad_per_m"]).shape) for item in directional]
    print(f"Elapsed: {elapsed:.3f} s")
    print(f"Finite curve points: {finite_points}")
    print(f"Shapes: {shapes}")
    return 0


def run_case(args: argparse.Namespace, directions: np.ndarray, workers: int) -> tuple[dict, float]:
    config = default_config("laminate")
    config["frequency"]["stepKHz"] = float(args.step_khz)
    config["frequency"]["endKHz"] = float(args.end_khz)
    config["frequency"]["currentKHz"] = min(float(args.end_khz), 100.0)
    config["direction"]["mode"] = "multi" if directions.size > 1 else "single"
    config["direction"]["displayDeg"] = float(directions[0])
    config["direction"]["scanDeg"] = directions
    config["solver"]["directionWorkers"] = int(workers)

    print(
        "SAFE performance run:",
        f"directions={directions.tolist()}",
        f"step={args.step_khz:g} kHz",
        f"end={args.end_khz:g} kHz",
        f"workers={workers}",
    )
    started = time.perf_counter()
    result = safe_run(config, progress=ConsoleProgress(args.progress_step))
    elapsed = time.perf_counter() - started
    return result, elapsed


def compare_results(reference: dict, candidate: dict) -> dict:
    finite_mismatch = 0
    max_wave = 0.0
    max_phase = 0.0
    max_group = 0.0
    ref_items = reference.get("directional_results", [reference])
    cand_items = candidate.get("directional_results", [candidate])
    for ref, cand in zip(ref_items, cand_items):
        for key, current_max in (
            ("wave_number_rad_per_m", "max_wave_abs_error"),
            ("phase_velocity_m_per_s", "max_phase_abs_error"),
            ("group_velocity_m_per_s", "max_group_abs_error"),
        ):
            ref_values = np.asarray(ref[key])
            cand_values = np.asarray(cand[key])
            finite_mismatch += int(np.sum(np.isfinite(ref_values) != np.isfinite(cand_values)))
            both = np.isfinite(ref_values) & np.isfinite(cand_values)
            if not np.any(both):
                error = 0.0
            else:
                error = float(np.nanmax(np.abs(ref_values[both] - cand_values[both])))
            if current_max == "max_wave_abs_error":
                max_wave = max(max_wave, error)
            elif current_max == "max_phase_abs_error":
                max_phase = max(max_phase, error)
            else:
                max_group = max(max_group, error)
    return {
        "finite_mismatch_count": int(finite_mismatch),
        "max_wave_abs_error": float(max_wave),
        "max_phase_abs_error": float(max_phase),
        "max_group_abs_error": float(max_group),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directions", default="0:10:90", help="Direction vector, for example 0:10:90.")
    parser.add_argument("--step-khz", type=float, default=1.0)
    parser.add_argument("--end-khz", type=float, default=200.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare-workers", type=int, default=None)
    parser.add_argument("--progress-step", type=int, default=25)
    return parser.parse_args()


class ConsoleProgress:
    def __init__(self, step_percent: int) -> None:
        self.step_percent = max(1, int(step_percent))
        self.last_percent = -1

    def __call__(self, fraction: float, message: str) -> None:
        percent = int(round(float(fraction) * 100.0))
        if percent >= self.last_percent + self.step_percent or percent in (0, 100):
            print(f"[{percent:3d}%] {message}")
            self.last_percent = percent


if __name__ == "__main__":
    raise SystemExit(main())
