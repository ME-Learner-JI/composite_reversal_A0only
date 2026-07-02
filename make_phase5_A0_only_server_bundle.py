"""Create a portable phase5 A0-only server bundle.

The bundle intentionally contains code and instructions, not large generated
outputs. The server should already have, or receive separately, the source
`physical_cfrp_symmetric_dataset.npz` used by the pipeline.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


CODE_FILES = [
    "phase5_a0_utils.py",
    "phase5_a0_models.py",
    "run_phase5_A0_only_pipeline.py",
    "run_phase5_A0_only_training.py",
    "build_phase5_A0_only_report.py",
    "generate_random_laminate_dataset.py",
    "README.md",
    "requirements.txt",
    "tests/test_phase5_A0_only.py",
]


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def _write_bundle_texts(root: Path) -> None:
    (root / "README_PHASE5_A0_SERVER.md").write_text(
        """# Phase5 A0-only Server Bundle

This bundle runs the A0-only CFRP stiffness inversion study.

## Environment

Windows CMD/PowerShell:

```bat
conda create -n material_reversal python=3.10 -y
conda activate material_reversal
pip install -r requirements_phase5_server.txt
```

Install PyTorch according to the server CUDA driver. For CUDA 12.x drivers, the
current PyTorch CUDA 12.4 wheel is usually appropriate:

```bat
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Verify:

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## Required source data

Place the original dataset here, or edit the command path:

```text
outputs/physical_cfrp_symmetric_dataset_3000/physical_cfrp_symmetric_dataset.npz
```

## Smoke Test

```bat
python -m unittest tests.test_phase5_A0_only
```

If the source NPZ is not present, you can still test the pipeline machinery with
your own small NPZ plus `--mock-safe`.

## Phase5 Pilot Generation

```bat
python run_phase5_A0_only_pipeline.py ^
  --source outputs/physical_cfrp_symmetric_dataset_3000/physical_cfrp_symmetric_dataset.npz ^
  --out-dir outputs/phase5_A0_only ^
  --samples 500 ^
  --directions 0,15,30,45,60,75,90 ^
  --freq-start 1 ^
  --freq-end 200 ^
  --freq-step 1 ^
  --workers 4 ^
  --resume
```

## Lightweight Training

```bat
python run_phase5_A0_only_training.py ^
  --root outputs/phase5_A0_only ^
  --models ridge,M2_A0_CNN_embeddings,A0PolarFourierNet ^
  --targets full_C9,lamina_constrained_C6,bending_D6 ^
  --max-epochs 300 ^
  --patience 30 ^
  --batch-size 64 ^
  --seeds 20260624,20260625,20260626 ^
  --resume
```

## Report

```bat
python build_phase5_A0_only_report.py --root outputs/phase5_A0_only
```

Final outputs:

```text
outputs/phase5_A0_only/phase5_A0_only_report.md
outputs/phase5_A0_only/phase5_A0_only_report.json
```

## Runtime expectation

The 500-sample SAFE pilot requires 500 samples x 7 directions x 200 frequency
points. On a workstation this is very likely more than 10 hours. Run on the
A800 server; training is much cheaper than SAFE generation.
""",
        encoding="utf-8",
    )
    (root / "requirements_phase5_server.txt").write_text(
        "\n".join(
            [
                "numpy",
                "pandas",
                "scikit-learn",
                "matplotlib",
                "torch",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "run_phase5_A0_smoke.bat").write_text(
        "@echo off\r\n"
        "python -m unittest tests.test_phase5_A0_only\r\n"
        "python build_phase5_A0_only_report.py --root outputs/phase5_A0_only\r\n",
        encoding="utf-8",
    )
    (scripts / "run_phase5_A0_pipeline_training_report.bat").write_text(
        "@echo off\r\n"
        "set SOURCE=outputs\\physical_cfrp_symmetric_dataset_3000\\physical_cfrp_symmetric_dataset.npz\r\n"
        "python run_phase5_A0_only_pipeline.py --source %SOURCE% --out-dir outputs/phase5_A0_only --samples 500 --directions 0,15,30,45,60,75,90 --freq-start 1 --freq-end 200 --freq-step 1 --workers 4 --resume\r\n"
        "python run_phase5_A0_only_training.py --root outputs/phase5_A0_only --models ridge,M2_A0_CNN_embeddings,A0PolarFourierNet --targets full_C9,lamina_constrained_C6,bending_D6 --max-epochs 300 --patience 30 --batch-size 64 --seeds 20260624,20260625,20260626 --resume\r\n"
        "python build_phase5_A0_only_report.py --root outputs/phase5_A0_only\r\n",
        encoding="utf-8",
    )


def create_bundle(out_zip: str | Path = "outputs/server_bundles/phase5_A0_only_server_bundle.zip") -> dict[str, Any]:
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "phase5_A0_only_server_bundle"
        bundle.mkdir(parents=True)
        copied: list[str] = []
        missing: list[str] = []
        for rel in CODE_FILES:
            src = PROJECT_ROOT / rel
            if src.exists():
                _copy_file(src, bundle / rel)
                copied.append(rel)
            else:
                missing.append(rel)
        _copy_tree(PROJECT_ROOT / "safe_dispersion", bundle / "safe_dispersion")
        copied.append("safe_dispersion/")
        _write_bundle_texts(bundle)
        copied.extend(["README_PHASE5_A0_SERVER.md", "requirements_phase5_server.txt", "scripts/"])
        manifest = {
            "bundle": "phase5_A0_only_server_bundle",
            "copied": copied,
            "missing": missing,
            "contains_large_source_npz": False,
            "source_npz_expected": "outputs/physical_cfrp_symmetric_dataset_3000/physical_cfrp_symmetric_dataset.npz",
        }
        (bundle / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in bundle.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(bundle.parent)
                    text = str(rel).replace("\\", "/")
                    if ".git" in text or "__pycache__" in text or "300k" in text:
                        continue
                    zf.write(path, rel)
    return {"zip": str(out), "size_bytes": out.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-zip", type=Path, default=Path("outputs/server_bundles/phase5_A0_only_server_bundle.zip"))
    args = parser.parse_args()
    result = create_bundle(args.out_zip)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
