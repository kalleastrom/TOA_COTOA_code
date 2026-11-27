# Python TOA/TDOA/COTOA

This folder contains a 3D Python implementation of the three MATLAB estimation
models. The optimizers use analytic sparse Jacobians and an adaptive
Levenberg-Marquardt iteration. Measurements can contain `NaN` values; optional
inlier masks let callers exclude known outliers.

## Install

From the repository root:

```sh
python3 -m venv python/.venv
source python/.venv/bin/activate
python -m pip install -r python/requirements.txt
```

## Generate synthetic measurements

```sh
python3 python/simulate_data.py --model tdoa --noise 1e-4 \
  --missing 0.05 --outliers 0.02 --seed 10 --output /tmp/tdoa_data.npz
```

The generator accepts `toa`, `tdoa`, or `cotoa`. Its NPZ output contains the
measurements, ground-truth positions and offsets, and masks. These truth
positions are used by the optimizer scripts to create perturbed initial
positions, so the scripts are convenient reproducible benchmarks rather than
examples of initializing a real deployment.

## Optimize

```sh
python3 python/optimize_toa.py /tmp/toa_data.npz
python3 python/optimize_tdoa.py /tmp/tdoa_data.npz
python3 python/optimize_cotoa.py /tmp/cotoa_data.npz
```

Each optimizer script supports `--initial-noise`, `--seed`, `--output`, and
`--debug`; estimates are saved to a new NPZ file by default. TDOA initializes
each sender offset from its observed measurements, while COTOA initializes the
single offset from the observed mean range discrepancy.

## Run the examples and tests

```sh
python3 python/some_tests.py
python3 -m unittest discover -s python -p 'test_*.py' -v
```

The tests compare each analytic Jacobian with centered finite differences and
exercise optimization, missing data, and explicit inlier masks.

As in the MATLAB implementation, the points are determined only up to a global
rigid transform (and reflection). No coordinate gauge is imposed; estimates
remain in the frame established by their initial positions.
