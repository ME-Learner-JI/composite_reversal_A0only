# Composite Material SAFE Stiffness Inversion

This repository contains the core Python workflow for generating SAFE dispersion
datasets from random composite laminate definitions, plus an example MLP
inversion notebook for estimating the 9 independent stiffness entries.

## Core Files

- `safe_dispersion/`: SAFE solver, laminate configuration helpers, GUI helpers,
  post-processing, and IO utilities.
- `generate_random_laminate_dataset.py`: random laminate dataset generator.
- `mlp_stiffness_inversion.ipynb`: example PyTorch MLP inversion workflow that
  reads the generated `.npz` dataset.
- `tests/`: focused unit and smoke tests for the SAFE implementation and dataset
  generator.

## Dataset Generation

Run from the repository root:

```bash
python generate_random_laminate_dataset.py
```

By default this writes:

- `outputs/random_laminate_dataset/random_laminate_dataset.npz`
- `outputs/random_laminate_dataset/random_laminate_metadata.jsonl`
- `outputs/random_laminate_dataset/random_laminate_dataset_info.json`
- optional `outputs/random_laminate_dataset/random_laminate_curves.csv` when
  `--curves-csv` is passed

Default dataset settings:

- 1000 successful random samples
- directions: `0, 30, 60, 90` degrees
- nominal frequency range: `0..200 kHz`
- stored frequency grid: `2, 4, ..., 200 kHz` because the SAFE solver skips
  the zero-frequency point
- stored modes per direction: `A0, S0`
- default `wave_number_rad_per_m` shape: `(1000, 4, 100, 2)`
- target stiffness order:
  `C11, C12, C13, C22, C23, C33, C44, C55, C66`

The generated `.npz` contains `wave_number_rad_per_m`, `valid_mask`,
`mode_labels`, `stiffness_gpa`, `frequency_khz`, `directions_deg`, laminate stack
metadata, and density values.

For a quick smoke dataset:

```bash
python generate_random_laminate_dataset.py --samples 1 --freq-end-khz 3 --workers 1 --no-curves-csv
```

## Inversion Example

Open `mlp_stiffness_inversion.ipynb` after generating the dataset. The notebook
expects:

```text
outputs/random_laminate_dataset/random_laminate_dataset.npz
```

The notebook uses SAFE wavenumber-frequency curves and validity masks as MLP
features, and predicts the 9 stiffness values in GPa.

## Development

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

Generated datasets, plots, MAT/CSV exports, notebook checkpoints, and Python
caches are intentionally ignored by git.
