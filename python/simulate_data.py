#!/usr/bin/env python3
"""Generate a reproducible synthetic TOA, TDOA, or COTOA data set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from toa_cotoa import generate_synthetic_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("toa", "tdoa", "cotoa"), default="tdoa")
    parser.add_argument("--receivers", type=int, default=15)
    parser.add_argument("--senders", type=int, default=30)
    parser.add_argument("--noise", type=float, default=1e-8, help="Gaussian noise std")
    parser.add_argument("--missing", type=float, default=0.0, help="missing fraction [0, 1]")
    parser.add_argument("--outliers", type=float, default=0.0, help="outlier fraction [0, 1]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path("synthetic_data.npz"), help="output .npz path"
    )
    args = parser.parse_args()

    generated = generate_synthetic_data(
        n_receivers=args.receivers,
        n_senders=args.senders,
        model=args.model,
        noise_std=args.noise,
        missing_ratio=args.missing,
        outlier_ratio=args.outliers,
        seed=args.seed,
    )
    np.savez_compressed(
        args.output,
        measurements=generated.measurements,
        model=np.asarray(args.model),
        receivers=generated.receivers,
        senders=generated.senders,
        offsets=generated.offsets,
        distances=generated.distances,
        clean_measurements=generated.clean_measurements,
        inliers=generated.inliers,
        missing=generated.missing,
        outliers=generated.outliers,
    )
    print(f"Generated {args.model.upper()} data: {args.output}")
    print(
        f"Shape: {generated.measurements.shape}; "
        f"inliers: {np.count_nonzero(generated.inliers)}; "
        f"missing: {np.count_nonzero(generated.missing)}; "
        f"outliers: {np.count_nonzero(generated.outliers)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
