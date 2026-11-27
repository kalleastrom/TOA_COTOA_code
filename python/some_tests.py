#!/usr/bin/env python3
"""Run three small synthetic optimization demonstrations, like MATLAB some_tests.m."""

from __future__ import annotations

import numpy as np

from toa_cotoa import (
    generate_synthetic_data,
    optimize_cotoa,
    optimize_toa,
    optimize_tdoa,
)


def main() -> int:
    rng = np.random.default_rng(42)
    for model, optimizer in (
        ("toa", optimize_toa),
        ("tdoa", optimize_tdoa),
        ("cotoa", optimize_cotoa),
    ):
        data = generate_synthetic_data(
            n_receivers=15,
            n_senders=30,
            model=model,
            noise_std=1e-4,
            missing_ratio=0.05,
            seed=10,
        )
        receivers_initial = data.receivers + 0.1 * rng.standard_normal(
            data.receivers.shape
        )
        senders_initial = data.senders + 0.1 * rng.standard_normal(
            data.senders.shape
        )
        if model == "toa":
            result = optimizer(
                data.measurements, receivers_initial, senders_initial, data.inliers
            )
        elif model == "tdoa":
            result = optimizer(
                data.measurements,
                receivers_initial,
                senders_initial,
                np.zeros(data.senders.shape[0]),
                data.inliers,
            )
        else:
            result = optimizer(
                data.measurements,
                receivers_initial,
                senders_initial,
                0.0,
                data.inliers,
            )
        print(
            f"{model.upper():5s}: cost={result.cost:.8g}, "
            f"gradient={np.linalg.norm(result.jacobian.T @ result.residuals):.3g}, "
            f"iterations={result.iterations}, converged={result.converged}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
