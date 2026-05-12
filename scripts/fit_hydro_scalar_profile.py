#!/usr/bin/env python3
"""Fit Plankton scalar hydrodynamic profile values from measured matrices."""

import argparse
import json
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover - JSON still works without PyYAML.
    yaml = None


PROFILE_KEYS = (
    "fluid_density",
    "added_mass_scaling",
    "damping_scaling",
    "added_mass_offset",
    "linear_damping_offset",
    "linear_forward_speed_damping_offset",
    "nonlinear_damping_offset",
)


def _load_mapping(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.endswith(".json") or yaml is None:
        return json.loads(text)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("input root must be a mapping")
    return data


def _as_matrix(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape == (6,):
        return np.diag(arr)
    if arr.shape == (36,):
        return arr.reshape((6, 6))
    if arr.shape == (6, 6):
        return arr
    raise ValueError(f"{name} must have 6 diagonal values, 36 flat values, or a 6x6 matrix")


def _optional_matrix(env: Dict[str, Any], key: str, env_name: str) -> Optional[np.ndarray]:
    if key not in env or env[key] is None:
        return None
    return _as_matrix(env[key], f"{env_name}.{key}")


def _fit_scale_and_identity_offset(base: np.ndarray, target: np.ndarray) -> Tuple[float, float, float]:
    x = base.reshape(-1)
    y = target.reshape(-1)
    ident = np.eye(6).reshape(-1)
    design = np.column_stack([x, ident])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    scale = float(coef[0])
    scaled_offset = float(coef[1])
    if scale < 0.0:
        scale = 0.0
    offset = 0.0 if abs(scale) < 1e-12 else scaled_offset / scale
    pred = scale * (base + offset * np.eye(6))
    rmse = float(math.sqrt(np.mean((pred - target) ** 2)))
    return scale, offset, rmse


def _fit_damping(
    base_groups: Sequence[Tuple[str, np.ndarray]],
    target_groups: Sequence[Tuple[str, np.ndarray]],
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    if len(base_groups) != len(target_groups):
        raise ValueError("base and target damping groups must have the same length")

    rows: List[List[float]] = []
    values: List[float] = []
    group_index = {name: i for i, (name, _) in enumerate(base_groups)}
    ident = np.eye(6).reshape(-1)

    for name, base in base_groups:
        target = dict(target_groups)[name]
        for base_value, ident_value, target_value in zip(base.reshape(-1), ident, target.reshape(-1)):
            row = [float(base_value)] + [0.0] * len(base_groups)
            row[1 + group_index[name]] = float(ident_value)
            rows.append(row)
            values.append(float(target_value))

    design = np.asarray(rows, dtype=float)
    y = np.asarray(values, dtype=float)
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    scale = float(coef[0])
    if scale < 0.0:
        scale = 0.0

    offsets: Dict[str, float] = {}
    rmses: Dict[str, float] = {}
    for name, base in base_groups:
        raw_offset = float(coef[1 + group_index[name]])
        offset = 0.0 if abs(scale) < 1e-12 else raw_offset / scale
        offsets[name] = offset
        target = dict(target_groups)[name]
        pred = scale * (base + offset * np.eye(6))
        rmses[name] = float(math.sqrt(np.mean((pred - target) ** 2)))

    return scale, offsets, rmses


def _format_scalar(value: float) -> float:
    if abs(float(value)) < 1e-12:
        return 0.0
    return float(f"{float(value):.12g}")


def _dump_yaml(data: Dict[str, Any]) -> str:
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False)
    return json.dumps(data, indent=2)


def fit_profiles(data: Dict[str, Any]) -> Dict[str, Any]:
    water = data.get("water")
    glycerol = data.get("glycerol")
    if not isinstance(water, dict) or not isinstance(glycerol, dict):
        raise ValueError("input must contain water and glycerol mappings")

    water_added = _optional_matrix(water, "added_mass", "water")
    glycerol_added = _optional_matrix(glycerol, "added_mass", "glycerol")
    if water_added is None or glycerol_added is None:
        added_scale = 1.0
        added_offset = 0.0
        added_rmse = None
    else:
        added_scale, added_offset, added_rmse = _fit_scale_and_identity_offset(water_added, glycerol_added)

    damping_keys = (
        ("linear_damping", "linear_damping_offset"),
        ("linear_forward_speed_damping", "linear_forward_speed_damping_offset"),
        ("quadratic_damping", "nonlinear_damping_offset"),
    )
    base_groups = []
    target_groups = []
    for matrix_key, offset_key in damping_keys:
        base = _optional_matrix(water, matrix_key, "water")
        target = _optional_matrix(glycerol, matrix_key, "glycerol")
        if base is None and target is None:
            continue
        if base is None or target is None:
            raise ValueError(f"{matrix_key} must be present in both water and glycerol, or neither")
        base_groups.append((offset_key, base))
        target_groups.append((offset_key, target))

    if base_groups:
        damping_scale, damping_offsets, damping_rmses = _fit_damping(base_groups, target_groups)
    else:
        damping_scale = 1.0
        damping_offsets = {}
        damping_rmses = {}

    water_profile = {
        "fluid_density": _format_scalar(float(water.get("fluid_density", 1028.0))),
        "added_mass_scaling": 1.0,
        "damping_scaling": 1.0,
        "added_mass_offset": 0.0,
        "linear_damping_offset": 0.0,
        "linear_forward_speed_damping_offset": 0.0,
        "nonlinear_damping_offset": 0.0,
    }
    glycerol_profile = {
        "fluid_density": _format_scalar(float(glycerol.get("fluid_density", water_profile["fluid_density"]))),
        "added_mass_scaling": _format_scalar(added_scale),
        "damping_scaling": _format_scalar(damping_scale),
        "added_mass_offset": _format_scalar(added_offset),
        "linear_damping_offset": _format_scalar(damping_offsets.get("linear_damping_offset", 0.0)),
        "linear_forward_speed_damping_offset": _format_scalar(
            damping_offsets.get("linear_forward_speed_damping_offset", 0.0)
        ),
        "nonlinear_damping_offset": _format_scalar(damping_offsets.get("nonlinear_damping_offset", 0.0)),
    }

    return {
        "hydro_env_water": water_profile,
        "hydro_env_glycerol": glycerol_profile,
        "fit_error_rmse": {
            "added_mass": None if added_rmse is None else _format_scalar(added_rmse),
            **{key: _format_scalar(value) for key, value in damping_rmses.items()},
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fit rt_bridge hydro_env scalar profiles from hydrodynamic matrices.")
    parser.add_argument("input", help="YAML or JSON file with water and glycerol matrix data")
    parser.add_argument("--output", "-o", help="Write fitted YAML/JSON to this file instead of stdout")
    args = parser.parse_args(argv)

    result = fit_profiles(_load_mapping(args.input))
    text = _dump_yaml(result)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
