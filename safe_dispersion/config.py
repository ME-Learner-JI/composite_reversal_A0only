"""Configuration helpers matching the MATLAB SAFE GUI defaults."""

from __future__ import annotations

from copy import deepcopy
import math
import os
import re
from typing import Iterable

import numpy as np


def default_laminate_stiffness_gpa() -> np.ndarray:
    return np.array(
        [
            [71.428, 2.644, 2.644, 0.0, 0.0, 0.0],
            [2.644, 9.599, 2.644, 0.0, 0.0, 0.0],
            [2.644, 2.644, 9.599, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.703, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.3, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.3],
        ],
        dtype=float,
    )


def default_laminate_stack() -> np.ndarray:
    return np.array(
        [
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
            [0.2, 0.0],
        ],
        dtype=float,
    )


def default_direction_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def default_config(material_type: str = "laminate") -> dict:
    material_type = str(material_type or "laminate").lower()
    config = {
        "materialType": material_type,
        "frequency": {
            "stepKHz": 1.0,
            "endKHz": 1000.0,
            "currentKHz": 100.0,
        },
        "direction": {
            "mode": "single",
            "displayDeg": 0.0,
            "scanDeg": np.arange(0.0, 91.0, 10.0),
            "polarFrequencyKHz": 200.0,
            "polarModeIds": np.array([], dtype=int),
            "polarGroupVelocityUseAbsolute": True,
            "polarSymmetry": "periodic",
        },
        "solver": {
            "minRealWavenumber": 1.0,
            "angleThresholdDeg": 2.0,
            "matchTolerance": 80.0,
            "directionWorkers": default_direction_workers(),
        },
        "display": {
            "showSHModes": True,
        },
        "aluminum": {
            "thicknessMm": 4.0,
            "youngsModulusGPa": 72.4,
            "poissonRatio": 0.33,
            "density": 2780.0,
            "dampingRatio": 0.0,
            "numelem": 20,
        },
        "laminate": {
            "stiffnessGPa": default_laminate_stiffness_gpa(),
            "density": 1685.8,
            "dampingRatio": 0.0,
            "defaultElementsPerLayer": 1,
            "stack": default_laminate_stack(),
        },
    }

    if material_type == "laminate":
        config["frequency"].update({"stepKHz": 1.0, "endKHz": 2000.0, "currentKHz": 100.0})
        config["direction"].update(
            {
                "displayDeg": 10.0,
                "scanDeg": np.arange(0.0, 91.0, 10.0),
                "polarFrequencyKHz": 200.0,
                "polarSymmetry": "periodic",
            }
        )
        config["solver"]["matchTolerance"] = 180.0
    elif material_type != "aluminum":
        raise ValueError("material_type must be 'aluminum' or 'laminate'.")
    return config


def clone_config(config: dict) -> dict:
    return deepcopy(config)


def parse_laminate_stack(value: str | Iterable[Iterable[float]] | np.ndarray) -> np.ndarray:
    if isinstance(value, np.ndarray):
        stack = np.asarray(value, dtype=float)
        return _validate_stack(stack)
    if not isinstance(value, str):
        stack = np.asarray(list(value), dtype=float)
        return _validate_stack(stack)

    text = value.strip()
    if not text:
        raise ValueError("Laminate stack command is empty.")

    repeat_match = re.match(r"^repeat\s+(\d+)\s+([\s\S]+)$", text, flags=re.IGNORECASE)
    if repeat_match:
        count = int(repeat_match.group(1))
        if count < 1:
            raise ValueError("repeat count must be a positive integer.")
        base = parse_laminate_stack(repeat_match.group(2))
        return np.tile(base, (count, 1))

    if text.lower().startswith("sym "):
        base = parse_laminate_stack(text[4:])
        return np.vstack([base, np.flipud(base)])

    return _parse_numeric_stack(text)


def _parse_numeric_stack(text: str) -> np.ndarray:
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    text = text.replace(",", " ")
    rows = re.split(r";|\r?\n", text)
    parsed: list[list[float]] = []
    for row in rows:
        row = row.strip()
        if not row:
            continue
        numbers = [float(item) for item in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", row)]
        if not numbers:
            raise ValueError(f"Could not parse laminate stack row: {row}")
        parsed.append(numbers)
    if not parsed:
        raise ValueError("Laminate stack command did not contain any numeric rows.")
    widths = {len(row) for row in parsed}
    if len(widths) != 1:
        raise ValueError("All laminate stack rows must have the same number of columns.")
    width = widths.pop()
    if width not in (2, 3):
        raise ValueError("Laminate stack rows must have two or three numeric columns.")
    return _validate_stack(np.asarray(parsed, dtype=float))


def _validate_stack(stack: np.ndarray) -> np.ndarray:
    stack = np.asarray(stack, dtype=float)
    if stack.ndim == 1:
        stack = stack.reshape(1, -1)
    if stack.size == 0 or stack.shape[1] not in (2, 3):
        raise ValueError("Laminate stack must be an N-by-2 or N-by-3 matrix.")
    if not np.all(np.isfinite(stack)):
        raise ValueError("Laminate stack contains non-finite values.")
    if np.any(stack[:, 0] <= 0):
        raise ValueError("Every layer thickness must be positive.")
    if stack.shape[1] == 3:
        elements = stack[:, 2]
        if np.any(elements < 1) or np.any(elements != np.round(elements)):
            raise ValueError("The optional third column must contain positive integer element counts.")
    return stack


def ensure_stack_has_elements(stack: np.ndarray, default_elements: int = 1) -> np.ndarray:
    stack = _validate_stack(stack)
    if stack.shape[1] == 3:
        return stack.copy()
    elements = max(1, int(round(default_elements)))
    return np.column_stack([stack, np.full(stack.shape[0], elements, dtype=float)])


def stack_to_text(stack: np.ndarray) -> str:
    stack = _validate_stack(stack)
    lines = [" ".join(f"{value:.12g}" for value in row) for row in stack]
    return "[" + ";\n".join(lines) + "]"


def parse_vector_expression(text: str) -> np.ndarray:
    text = str(text).strip()
    if not text:
        raise ValueError("Direction scan must be a finite numeric vector.")
    compact = text.strip("[]")
    colon = re.fullmatch(
        r"\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*:\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*:\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*",
        compact,
    )
    if colon:
        start, step, stop = map(float, colon.groups())
        if step == 0:
            raise ValueError("Direction scan step cannot be zero.")
        count = int(math.floor((stop - start) / step + 1e-12)) + 1
        if count <= 0:
            raise ValueError("Direction scan has no values.")
        values = start + step * np.arange(count, dtype=float)
        if (step > 0 and values[-1] < stop - 1e-9) or (step < 0 and values[-1] > stop + 1e-9):
            values = np.append(values, stop)
        return values
    numbers = [float(item) for item in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", compact)]
    values = np.asarray(numbers, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Direction scan must be a finite numeric vector, for example 0:10:350.")
    return values


def vector_to_expr(values: Iterable[float]) -> str:
    arr = np.asarray(list(values), dtype=float).reshape(-1)
    if arr.size >= 3:
        diffs = np.diff(arr)
        if np.allclose(diffs, diffs[0], atol=1e-12, rtol=0):
            return f"{arr[0]:.12g}:{diffs[0]:.12g}:{arr[-1]:.12g}"
    return "[" + " ".join(f"{value:.12g}" for value in arr) + "]"


def symmetric_preset_pattern(name: str) -> np.ndarray:
    patterns = {
        "all0": [0.0],
        "0_90": [0.0, 90.0],
        "0_45": [0.0, 45.0],
        "0_m45": [0.0, -45.0],
        "0_30_60": [0.0, 30.0, 60.0],
        "0_45_m45": [0.0, 45.0, -45.0],
        "0_45_m45_90": [0.0, 45.0, -45.0, 90.0],
        "45_m45_0": [45.0, -45.0, 0.0],
    }
    if name not in patterns:
        raise ValueError("Unknown symmetric laminate preset.")
    return np.asarray(patterns[name], dtype=float)


def build_symmetric_angles(pattern: Iterable[float], total_layers: int) -> np.ndarray:
    total_layers = int(round(total_layers))
    if total_layers < 1:
        raise ValueError("Total layers must be a positive integer.")
    base = np.asarray(list(pattern), dtype=float).reshape(-1)
    if base.size == 0:
        raise ValueError("Symmetric preset pattern is empty.")
    first_half_count = int(math.ceil(total_layers / 2))
    repeated = np.tile(base, int(math.ceil(first_half_count / base.size)))[:first_half_count]
    if total_layers % 2 == 0:
        angles = np.concatenate([repeated, repeated[::-1]])
    else:
        angles = np.concatenate([repeated, repeated[-2::-1]])
    return angles.reshape(-1)


def build_symmetric_stack(
    preset_name: str,
    total_layers: int,
    ply_thickness_mm: float,
    elements_per_layer: int,
) -> np.ndarray:
    if ply_thickness_mm <= 0 or not np.isfinite(ply_thickness_mm):
        raise ValueError("Ply thickness must be positive.")
    elements = int(round(elements_per_layer))
    if elements < 1:
        raise ValueError("Elements/layer must be a positive integer.")
    angles = build_symmetric_angles(symmetric_preset_pattern(preset_name), total_layers)
    return np.column_stack(
        [
            np.full(angles.size, float(ply_thickness_mm)),
            angles,
            np.full(angles.size, float(elements)),
        ]
    )


def stack_is_symmetric(stack: np.ndarray, default_elements: int = 1) -> bool:
    stack3 = ensure_stack_has_elements(stack, default_elements)
    return bool(np.max(np.abs(stack3 - np.flipud(stack3))) < 1e-10)
