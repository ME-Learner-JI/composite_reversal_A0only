"""Run phase5c single-layup finite-difference identifiability as a standalone job."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from generate_phase5c_single_layup_A0_dataset import run_finite_difference_identifiability
from phase5d_validation_utils import VALIDATION_OUT_DIR
from run_phase5c_single_layup_training import load_phase5c_data


def run_standalone_fd(root: str | Path, out_dir: str | Path, targets: list[str], cases: int, relative_step: float, workers: int, resume: bool) -> dict:
    data = load_phase5c_data(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "finite_difference_summary.csv"
    if resume and summary_path.exists():
        return {"skipped_existing": True, "summary": str(summary_path)}
    temp_root = out / "_tmp_fd"
    result = run_finite_difference_identifiability(
        root=temp_root,
        stiffness_gpa=data.targets["full_C9"],
        stack=data.stack[0, : int(data.layer_count[0])],
        directions=data.directions_deg,
        freq=data.frequency_khz,
        density_kg_m3=np.full(data.targets["full_C9"].shape[0], 1550.0),
        sample_count=int(cases),
        workers=int(workers),
        relative_step=float(relative_step),
    )
    src = temp_root / "identifiability"
    for name in ("finite_difference_summary.csv", "finite_difference_report.md", "finite_difference_report.json"):
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    if temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)
    return {"summary": str(summary_path), "cases": int(cases), "targets": targets, "relative_step": float(relative_step), "raw_result": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs") / "phase5c_single_layup_A0_C9")
    parser.add_argument("--targets", default="full_C9,lamina_constrained_C6,bending_D6")
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--relative-step", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path(VALIDATION_OUT_DIR) / "finite_difference")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    targets = [part.strip() for part in args.targets.split(",") if part.strip()]
    print(json.dumps(run_standalone_fd(args.root, args.out_dir, targets, args.cases, args.relative_step, args.workers, args.resume), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
