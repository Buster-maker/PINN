"""Utilities for the NACA0012 Re=1000, angle-of-attack 7 degree airfoil PINN case.

This file is intentionally independent from the synthetic Navier-Stokes examples in
``utils/data_generators.py`` because the NACA0012 case uses CFD data on an irregular
masked domain and explicit airfoil wall boundary points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


@dataclass
class NACA0012Data:
    """Container for the NACA0012 CFD and boundary data."""

    domain_X: np.ndarray
    domain_Y: np.ndarray
    left_X: np.ndarray
    left_Y: np.ndarray
    right_X: np.ndarray
    right_Y: np.ndarray
    top_bottom_X: np.ndarray
    top_bottom_Y: np.ndarray
    airfoil_X: np.ndarray
    airfoil_Y: np.ndarray
    x_l: float
    x_u: float
    y_l: float
    y_u: float
    dx: float


def naca0012_thickness(x: np.ndarray, thickness: float = 0.12) -> np.ndarray:
    """Return the symmetric NACA0012 half-thickness distribution."""
    x = np.asarray(x)
    x_safe = np.clip(x, 0.0, None)
    return 5 * thickness * (
        0.2969 * np.sqrt(x_safe)
        - 0.1260 * x_safe
        - 0.3516 * x_safe**2
        + 0.2843 * x_safe**3
        - 0.1015 * x_safe**4
    )


def rotate_points(
    x: np.ndarray,
    y: np.ndarray,
    angle_deg: float,
    center_x: float = 0.5,
    center_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate points around the airfoil center."""
    angle_rad = np.deg2rad(angle_deg)
    x_trans = x - center_x
    y_trans = y - center_y
    x_rot = x_trans * np.cos(angle_rad) - y_trans * np.sin(angle_rad)
    y_rot = x_trans * np.sin(angle_rad) + y_trans * np.cos(angle_rad)
    return x_rot + center_x, y_rot + center_y


def sample_points_on_airfoil(
    num_points: int = 400,
    thickness: float = 0.12,
    angle_deg: float = -7.0,
    equal_spacing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample points on a rotated NACA0012 airfoil surface.

    The uploaded reference code rotates the wing by ``-7`` degrees, which corresponds
    to the 7-degree angle-of-attack setup used by the CFD file.
    """
    x_dense = np.linspace(0.0, 1.0, 1000)
    y_dense = naca0012_thickness(x_dense, thickness)

    x_upper, y_upper = x_dense[::-1], y_dense[::-1]
    x_lower, y_lower = x_dense[1:], -y_dense[1:]
    x_all = np.concatenate([x_upper, x_lower])
    y_all = np.concatenate([y_upper, y_lower])

    if equal_spacing:
        ds = np.sqrt(np.diff(x_all) ** 2 + np.diff(y_all) ** 2)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        s_uniform = np.linspace(0.0, s[-1], num_points)
        fx = interp1d(s, x_all)
        fy = interp1d(s, y_all)
        x_sampled = fx(s_uniform)
        y_sampled = fy(s_uniform)
    else:
        half = num_points // 2
        x_half = np.linspace(0.0, 1.0, half)
        y_half = naca0012_thickness(x_half, thickness)
        x_sampled = np.concatenate([x_half, x_half])
        y_sampled = np.concatenate([y_half, -y_half])

    return rotate_points(x_sampled, y_sampled, angle_deg)


def load_naca0012_data(
    csv_path: str | Path,
    airfoil_points: int = 400,
    thickness: float = 0.12,
    angle_deg: float = -7.0,
) -> NACA0012Data:
    """Load the NACA0012 CFD file and construct boundary datasets.

    Expected columns in the CFD file:
    ``x, y, phi, u, v, p``. The file in the original reference code is named
    ``naca0012_atk7_Re1000_801x401_ls.csv`` and is whitespace separated.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find NACA0012 CFD file: {csv_path}\n"
            "Please place naca0012_atk7_Re1000_801x401_ls.csv under data/naca0012/ "
            "or pass --data_path explicitly."
        )

    sim = pd.read_csv(csv_path, sep=r"\s+", engine="python")
    required_cols = {"x", "y", "phi", "u", "v", "p"}
    missing = required_cols.difference(sim.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    sim_x = sim["x"].values.reshape(-1, 1)
    sim_y = sim["y"].values.reshape(-1, 1)
    sim_ls = sim["phi"].values.reshape(-1, 1)
    sim_u = sim["u"].values.reshape(-1, 1)
    sim_v = sim["v"].values.reshape(-1, 1)
    sim_p = sim["p"].values.reshape(-1, 1)

    x_l = float(np.min(sim_x))
    x_u = float(np.max(sim_x))
    y_l = float(np.min(sim_y))
    y_u = float(np.max(sim_y))

    data_X = np.hstack([sim_x, sim_y]).astype(np.float32)
    data_Y = np.hstack([sim_u, sim_v, sim_p]).astype(np.float32)

    unique_x = np.unique(data_X[:, 0])
    if len(unique_x) > 1:
        dx = float(unique_x[1] - unique_x[0])
    else:
        dx = 1.0

    # Same mask as the uploaded reference code: keep the flow domain and points
    # close to the level-set boundary to stabilize wall learning.
    inner = (sim_ls[:, 0] <= 0.0) | (np.abs(sim_ls[:, 0]) <= 0.1 * dx)
    data_X = data_X[inner]
    data_Y = data_Y[inner]

    left = data_X[:, 0] == x_l
    right = data_X[:, 0] == x_u
    top_bottom = (data_X[:, 1] == y_l) | (data_X[:, 1] == y_u)

    airfoil_x, airfoil_y = sample_points_on_airfoil(
        num_points=airfoil_points,
        thickness=thickness,
        angle_deg=angle_deg,
        equal_spacing=True,
    )
    airfoil_X = np.hstack([airfoil_x.reshape(-1, 1), airfoil_y.reshape(-1, 1)]).astype(np.float32)
    airfoil_Y = np.zeros((airfoil_X.shape[0], 3), dtype=np.float32)

    return NACA0012Data(
        domain_X=data_X,
        domain_Y=data_Y,
        left_X=data_X[left],
        left_Y=data_Y[left],
        right_X=data_X[right],
        right_Y=data_Y[right],
        top_bottom_X=data_X[top_bottom],
        top_bottom_Y=data_Y[top_bottom],
        airfoil_X=airfoil_X,
        airfoil_Y=airfoil_Y,
        x_l=x_l,
        x_u=x_u,
        y_l=y_l,
        y_u=y_u,
        dx=dx,
    )


def make_airfoil_outline(
    num_points: int = 100,
    thickness: float = 0.12,
    angle_deg: float = -7.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, upper y, lower y for plotting the rotated airfoil."""
    x = np.linspace(0.0, 1.0, num_points).reshape(-1, 1)
    yt = naca0012_thickness(x, thickness)
    xu, yu = rotate_points(x, +yt, angle_deg)
    xl, yl = rotate_points(x, -yt, angle_deg)
    return xu.reshape(-1), yu.reshape(-1), yl.reshape(-1)
