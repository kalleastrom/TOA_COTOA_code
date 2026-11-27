#!/usr/bin/env python3
"""Optimize positions from TOA measurements in a synthetic .npz data set."""

from toa_cotoa.cli import run_optimizer_cli


if __name__ == "__main__":
    raise SystemExit(run_optimizer_cli("toa"))
