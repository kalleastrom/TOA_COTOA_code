"""Reproducible synthetic data generator for the three measurement models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Model = Literal["toa", "tdoa", "cotoa"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SyntheticData:
    measurements: FloatArray
    receivers: FloatArray
    senders: FloatArray
    offsets: FloatArray
    distances: FloatArray
    clean_measurements: FloatArray
    inliers: BoolArray
    missing: BoolArray
    outliers: BoolArray


def generate_synthetic_data(
    n_receivers: int = 15,
    n_senders: int = 30,
    model: Model = "tdoa",
    noise_std: float = 1e-8,
    missing_ratio: float = 0.0,
    outlier_ratio: float = 0.0,
    outlier_range: tuple[float, float] = (-2.0, 6.0),
    seed: int | None = None,
) -> SyntheticData:
    """Create 3D measurements ``distance + offset`` with noise and outliers."""
    if n_receivers < 1 or n_senders < 1:
        raise ValueError("receiver and sender counts must be positive")
    if model not in ("toa", "tdoa", "cotoa"):
        raise ValueError("model must be 'toa', 'tdoa', or 'cotoa'")
    if noise_std < 0:
        raise ValueError("noise_std cannot be negative")
    if not 0 <= missing_ratio <= 1 or not 0 <= outlier_ratio <= 1:
        raise ValueError("missing_ratio and outlier_ratio must be in [0, 1]")
    low, high = outlier_range
    if low > high:
        raise ValueError("outlier_range lower bound must not exceed upper bound")

    rng = np.random.default_rng(seed)
    receivers = rng.standard_normal((n_receivers, 3))
    senders = rng.standard_normal((n_senders, 3))
    if model == "toa":
        offsets = np.zeros(n_senders)
    elif model == "tdoa":
        offsets = rng.standard_normal(n_senders)
    else:
        offsets = np.full(n_senders, rng.standard_normal())

    distances = np.linalg.norm(
        receivers[:, None, :] - senders[None, :, :], axis=2
    )
    clean_measurements = distances + offsets[None, :]
    measurements = clean_measurements + noise_std * rng.standard_normal(
        (n_receivers, n_senders)
    )

    missing = rng.random((n_receivers, n_senders)) < missing_ratio
    outliers = (~missing) & (
        rng.random((n_receivers, n_senders)) < outlier_ratio
    )
    measurements[outliers] = rng.uniform(
        low, high, size=int(np.count_nonzero(outliers))
    )
    measurements[missing] = np.nan
    inliers = ~missing & ~outliers

    return SyntheticData(
        measurements=measurements,
        receivers=receivers,
        senders=senders,
        offsets=offsets,
        distances=distances,
        clean_measurements=clean_measurements,
        inliers=inliers,
        missing=missing,
        outliers=outliers,
    )
