"""Sparse nonlinear least-squares estimators for TOA/TDOA measurements."""

from .solver import (
    LMOptions,
    OptimizationResult,
    linearize_cotoa,
    linearize_toa,
    linearize_tdoa,
    optimize_cotoa,
    optimize_toa,
    optimize_tdoa,
)
from .synthetic import SyntheticData, generate_synthetic_data

__all__ = [
    "LMOptions",
    "OptimizationResult",
    "SyntheticData",
    "generate_synthetic_data",
    "linearize_cotoa",
    "linearize_toa",
    "linearize_tdoa",
    "optimize_cotoa",
    "optimize_toa",
    "optimize_tdoa",
]
