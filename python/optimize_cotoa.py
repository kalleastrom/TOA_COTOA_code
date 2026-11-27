#!/usr/bin/env python3
"""Optimize positions and one constant offset from COTOA measurements."""

from toa_cotoa.cli import run_optimizer_cli


if __name__ == "__main__":
    raise SystemExit(run_optimizer_cli("cotoa"))
