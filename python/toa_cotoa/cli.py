"""Shared command-line helpers for synthetic-data optimizer scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np

from .solver import optimize_cotoa, optimize_toa, optimize_tdoa

Model = Literal["toa", "tdoa", "cotoa"]


def build_optimizer_parser(model: Model) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Optimize {model.upper()} parameters from a synthetic .npz file."
    )
    parser.add_argument("input", type=Path, help="input .npz file from simulate_data.py")
    parser.add_argument(
        "--initial-noise",
        type=float,
        default=0.1,
        help="standard deviation of perturbations to stored true positions",
    )
    parser.add_argument("--seed", type=int, default=0, help="initialization RNG seed")
    parser.add_argument("--output", type=Path, help="optional result .npz output")
    parser.add_argument("--debug", action="store_true", help="print LM iteration details")
    return parser


def run_optimizer_cli(model: Model, argv: list[str] | None = None) -> int:
    parser = build_optimizer_parser(model)
    args = parser.parse_args(argv)
    if args.initial_noise < 0:
        parser.error("--initial-noise must be non-negative")

    with np.load(args.input, allow_pickle=False) as data:
        measurements = data["measurements"]
        receivers_true = data["receivers"]
        senders_true = data["senders"]
        inliers = data["inliers"].astype(bool)
        source_model = str(data["model"].item())
        offsets_true = data["offsets"]
    if source_model != model:
        parser.error(f"input contains {source_model.upper()} data, not {model.upper()}")

    rng = np.random.default_rng(args.seed)
    receivers_initial = receivers_true + args.initial_noise * rng.standard_normal(
        receivers_true.shape
    )
    senders_initial = senders_true + args.initial_noise * rng.standard_normal(
        senders_true.shape
    )
    observed = measurements[inliers]
    distance_initial = np.linalg.norm(
        receivers_initial[:, None, :] - senders_initial[None, :, :], axis=2
    )
    difference = measurements - distance_initial

    if model == "toa":
        initial_cost = _initial_cost(model, inliers, difference)
        result = optimize_toa(
            measurements, receivers_initial, senders_initial, inliers, debug=args.debug
        )
    elif model == "tdoa":
        offsets_initial = np.zeros(senders_true.shape[0])
        for sender_idx in range(senders_true.shape[0]):
            mask = inliers[:, sender_idx]
            if np.any(mask):
                offsets_initial[sender_idx] = np.mean(difference[mask, sender_idx])
        initial_cost = _initial_cost(model, inliers, difference, offsets_initial)
        result = optimize_tdoa(
            measurements,
            receivers_initial,
            senders_initial,
            offsets_initial,
            inliers,
            debug=args.debug,
        )
    else:
        offset_initial = float(np.mean(observed - distance_initial[inliers]))
        initial_cost = _initial_cost(model, inliers, difference, offset_initial)
        result = optimize_cotoa(
            measurements,
            receivers_initial,
            senders_initial,
            offset_initial,
            inliers,
            debug=args.debug,
        )

    print(f"Model: {model.upper()}")
    print(f"Measurements used: {int(np.count_nonzero(inliers))}")
    print(f"Initial cost: {initial_cost:.8g}")
    print(f"Final cost:   {result.cost:.8g}")
    print(f"Iterations:   {result.iterations}")
    print(f"Converged:    {result.converged} ({result.message})")
    if model == "tdoa":
        print(
            f"Offset RMSE:  "
            f"{np.sqrt(np.mean((result.offsets - offsets_true) ** 2)):.8g}"
        )
    elif model == "cotoa":
        print(f"Offset:       {result.offsets:.8g} (true {offsets_true[0]:.8g})")

    output = args.output or args.input.with_name(
        f"{args.input.stem}_optimized_{model}.npz"
    )
    payload: dict[str, np.ndarray] = {
        "receivers": result.receivers,
        "senders": result.senders,
        "residuals": result.residuals,
    }
    if model == "tdoa":
        payload["offsets"] = np.asarray(result.offsets)
    elif model == "cotoa":
        payload["offset"] = np.asarray(result.offsets)
    np.savez_compressed(output, **payload)
    print(f"Saved estimates: {output}")
    return 0


def _initial_cost(
    model: Model,
    inliers: np.ndarray,
    difference: np.ndarray,
    offsets: np.ndarray | float | None = None,
) -> float:
    if model == "toa":
        residual = -difference[inliers]
    elif model == "tdoa":
        residual = (
            offsets[None, :] - difference
        )[inliers]
    else:
        residual = (float(offsets) - difference)[inliers]
    return 0.5 * float(residual @ residual)
