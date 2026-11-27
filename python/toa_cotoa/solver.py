"""Analytic-Jacobian sparse Levenberg-Marquardt solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix, diags, spmatrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

Model = Literal["toa", "tdoa", "cotoa"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LMOptions:
    """Controls for the adaptive Levenberg-Marquardt iteration."""

    max_iterations: int = 100
    initial_damping: float = 1e-3
    gradient_tolerance: float = 1e-10
    step_tolerance: float = 1e-10
    cost_tolerance: float = 1e-12
    max_damping: float = 1e16

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        numeric_options = (
            self.initial_damping,
            self.gradient_tolerance,
            self.step_tolerance,
            self.cost_tolerance,
            self.max_damping,
        )
        if not np.all(np.isfinite(numeric_options)):
            raise ValueError("LM damping and tolerances must be finite")
        if self.initial_damping <= 0 or self.max_damping <= 0:
            raise ValueError("damping values must be positive")
        if min(
            self.gradient_tolerance,
            self.step_tolerance,
            self.cost_tolerance,
        ) < 0:
            raise ValueError("tolerances cannot be negative")


@dataclass(frozen=True)
class OptimizationResult:
    """Estimated state and diagnostics; Jacobian is evaluated at the estimate."""

    receivers: FloatArray
    senders: FloatArray
    offsets: FloatArray | float | None
    residuals: FloatArray
    jacobian: spmatrix
    cost: float
    iterations: int
    converged: bool
    message: str


def _validate_positions(
    receivers: ArrayLike, senders: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    r = np.asarray(receivers, dtype=float)
    s = np.asarray(senders, dtype=float)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("receivers must have shape (m, 3)")
    if s.ndim != 2 or s.shape[1] != 3:
        raise ValueError("senders must have shape (n, 3)")
    if r.shape[0] == 0 or s.shape[0] == 0:
        raise ValueError("at least one receiver and sender are required")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(s)):
        raise ValueError("initial positions must be finite")
    return r, s


def _prepare_observations(
    measurements: ArrayLike, inliers: ArrayLike | None
) -> tuple[FloatArray, NDArray[np.int64], NDArray[np.int64], tuple[int, int]]:
    data = np.asarray(measurements, dtype=float)
    if data.ndim != 2:
        raise ValueError("measurements must be a two-dimensional array")
    valid = np.isfinite(data)
    if inliers is not None:
        mask = np.asarray(inliers, dtype=bool)
        if mask.shape != data.shape:
            raise ValueError("inliers must have the same shape as measurements")
        valid &= mask
    receiver_idx, sender_idx = np.nonzero(valid)
    if receiver_idx.size == 0:
        raise ValueError("at least one finite inlier measurement is required")
    values = data[receiver_idx, sender_idx]
    return values, receiver_idx, sender_idx, data.shape


def _linearize(
    model: Model,
    measurements: FloatArray,
    receiver_idx: NDArray[np.int64],
    sender_idx: NDArray[np.int64],
    receivers: FloatArray,
    senders: FloatArray,
    offsets: FloatArray | float | None,
) -> tuple[FloatArray, spmatrix]:
    n_observations = measurements.size
    n_receivers = receivers.shape[0]
    n_senders = senders.shape[0]
    difference = receivers[receiver_idx] - senders[sender_idx]
    distance = np.linalg.norm(difference, axis=1)
    direction = np.zeros_like(difference)
    nonzero = distance > 0
    direction[nonzero] = difference[nonzero] / distance[nonzero, None]

    n_position_parameters = 3 * (n_receivers + n_senders)
    row = np.repeat(np.arange(n_observations), 6)
    receiver_columns = (
        3 * receiver_idx[:, None] + np.arange(3)[None, :]
    )
    sender_columns = (
        3 * n_receivers
        + 3 * sender_idx[:, None]
        + np.arange(3)[None, :]
    )
    position_columns = np.concatenate((receiver_columns, sender_columns), axis=1)
    position_values = np.concatenate((direction, -direction), axis=1)

    if model == "toa":
        residuals = distance - measurements
        columns = position_columns
        values = position_values
        n_parameters = n_position_parameters
    elif model == "tdoa":
        if offsets is None:
            raise ValueError("tdoa requires one initial offset per sender")
        offset_values = np.asarray(offsets, dtype=float).reshape(-1)
        if offset_values.shape != (n_senders,) or not np.all(
            np.isfinite(offset_values)
        ):
            raise ValueError("tdoa offsets must be a finite vector of length n")
        residuals = distance + offset_values[sender_idx] - measurements
        columns = np.column_stack(
            (position_columns, n_position_parameters + sender_idx)
        )
        values = np.column_stack((position_values, np.ones(n_observations)))
        row = np.repeat(np.arange(n_observations), 7)
        n_parameters = n_position_parameters + n_senders
    elif model == "cotoa":
        if offsets is None:
            raise ValueError("cotoa requires one initial scalar offset")
        offset_values = np.asarray(offsets, dtype=float)
        if offset_values.size != 1 or not np.all(np.isfinite(offset_values)):
            raise ValueError("cotoa offset must be a finite scalar")
        residuals = distance + float(offset_values.reshape(-1)[0]) - measurements
        columns = np.column_stack(
            (
                position_columns,
                np.full(n_observations, n_position_parameters, dtype=int),
            )
        )
        values = np.column_stack((position_values, np.ones(n_observations)))
        row = np.repeat(np.arange(n_observations), 7)
        n_parameters = n_position_parameters + 1
    else:
        raise ValueError(f"unknown model {model!r}")

    jacobian = coo_matrix(
        (values.reshape(-1), (row, columns.reshape(-1))),
        shape=(n_observations, n_parameters),
    ).tocsr()
    return residuals, jacobian


def _linearize_public(
    model: Model,
    measurements: ArrayLike,
    receivers: ArrayLike,
    senders: ArrayLike,
    offsets: ArrayLike | float | None = None,
    inliers: ArrayLike | None = None,
) -> tuple[FloatArray, spmatrix]:
    r, s = _validate_positions(receivers, senders)
    values, receiver_idx, sender_idx, shape = _prepare_observations(
        measurements, inliers
    )
    if shape != (r.shape[0], s.shape[0]):
        raise ValueError("measurement shape must be (n_receivers, n_senders)")
    return _linearize(model, values, receiver_idx, sender_idx, r, s, offsets)


def linearize_toa(
    measurements: ArrayLike,
    receivers: ArrayLike,
    senders: ArrayLike,
    inliers: ArrayLike | None = None,
) -> tuple[FloatArray, spmatrix]:
    """Return TOA residuals and analytic sparse Jacobian."""
    return _linearize_public("toa", measurements, receivers, senders, inliers=inliers)


def linearize_tdoa(
    measurements: ArrayLike,
    receivers: ArrayLike,
    senders: ArrayLike,
    offsets: ArrayLike,
    inliers: ArrayLike | None = None,
) -> tuple[FloatArray, spmatrix]:
    """Return per-sender-offset TDOA residuals and analytic sparse Jacobian."""
    return _linearize_public(
        "tdoa", measurements, receivers, senders, offsets, inliers
    )


def linearize_cotoa(
    measurements: ArrayLike,
    receivers: ArrayLike,
    senders: ArrayLike,
    offset: float,
    inliers: ArrayLike | None = None,
) -> tuple[FloatArray, spmatrix]:
    """Return shared-constant-offset residuals and analytic sparse Jacobian."""
    return _linearize_public(
        "cotoa", measurements, receivers, senders, offset, inliers
    )


def _optimize(
    model: Model,
    measurements: ArrayLike,
    receivers_initial: ArrayLike,
    senders_initial: ArrayLike,
    offsets_initial: ArrayLike | float | None,
    inliers: ArrayLike | None,
    options: LMOptions | None,
    debug: bool,
) -> OptimizationResult:
    receivers, senders = _validate_positions(receivers_initial, senders_initial)
    values, receiver_idx, sender_idx, shape = _prepare_observations(
        measurements, inliers
    )
    if shape != (receivers.shape[0], senders.shape[0]):
        raise ValueError("measurement shape must be (n_receivers, n_senders)")

    n_r = receivers.shape[0]
    n_s = senders.shape[0]
    n_position_parameters = 3 * (n_r + n_s)
    if model == "toa":
        offsets: FloatArray | float | None = None
        parameters = np.concatenate((receivers.ravel(), senders.ravel()))
    elif model == "tdoa":
        if offsets_initial is None:
            raise ValueError("tdoa requires offsets_initial")
        offsets = np.asarray(offsets_initial, dtype=float).reshape(-1)
        if offsets.shape != (n_s,) or not np.all(np.isfinite(offsets)):
            raise ValueError("tdoa offsets_initial must be a finite vector of length n")
        parameters = np.concatenate((receivers.ravel(), senders.ravel(), offsets))
    else:
        if offsets_initial is None:
            raise ValueError("cotoa requires offsets_initial")
        scalar_offset = np.asarray(offsets_initial, dtype=float)
        if scalar_offset.size != 1 or not np.all(np.isfinite(scalar_offset)):
            raise ValueError("cotoa offsets_initial must be a finite scalar")
        offsets = float(scalar_offset.reshape(-1)[0])
        parameters = np.concatenate(
            (receivers.ravel(), senders.ravel(), [offsets])
        )

    settings = options or LMOptions()
    p = parameters.copy()

    def evaluate(current: FloatArray) -> tuple[FloatArray, spmatrix]:
        r = current[: 3 * n_r].reshape(n_r, 3)
        s = current[3 * n_r : n_position_parameters].reshape(n_s, 3)
        if model == "toa":
            current_offsets: FloatArray | float | None = None
        elif model == "tdoa":
            current_offsets = current[n_position_parameters:]
        else:
            current_offsets = float(current[-1])
        return _linearize(
            model, values, receiver_idx, sender_idx, r, s, current_offsets
        )

    residuals, jacobian = evaluate(p)
    cost = 0.5 * float(residuals @ residuals)
    damping = settings.initial_damping
    multiplier = 2.0
    converged = False
    message = "maximum iterations reached"
    iterations = 0

    for iteration in range(1, settings.max_iterations + 1):
        iterations = iteration
        gradient = np.asarray(jacobian.T @ residuals).reshape(-1)
        hessian = (jacobian.T @ jacobian).tocsc()
        diagonal = np.asarray(hessian.diagonal())
        diagonal_floor = max(float(diagonal.max(initial=0.0)), 1.0) * 1e-12
        diagonal = np.maximum(diagonal, diagonal_floor)

        if np.linalg.norm(gradient, ord=np.inf) <= settings.gradient_tolerance * max(
            1.0, np.linalg.norm(residuals)
        ):
            converged = True
            message = "gradient tolerance reached"
            break

        damped = hessian + diags(damping * diagonal, format="csc")
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            step = -np.asarray(spsolve(damped, gradient)).reshape(-1)
        if not np.all(np.isfinite(step)):
            damping *= multiplier
            multiplier *= 2.0
            if damping > settings.max_damping:
                message = "maximum damping reached after a non-finite step"
                break
            continue

        trial_residuals, trial_jacobian = evaluate(p + step)
        trial_cost = 0.5 * float(trial_residuals @ trial_residuals)
        predicted_reduction = -float(
            gradient @ step + 0.5 * step @ (hessian @ step)
        )
        actual_reduction = cost - trial_cost
        rho = (
            actual_reduction / predicted_reduction
            if predicted_reduction > 0
            else -np.inf
        )

        if np.isfinite(rho) and rho > 0 and actual_reduction > 0:
            previous_cost = cost
            p += step
            residuals = trial_residuals
            jacobian = trial_jacobian
            cost = trial_cost
            damping *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
            multiplier = 2.0

            if debug:
                print(
                    f"LM {iteration:3d}: cost={cost:.6g}, "
                    f"rho={rho:.3g}, damping={damping:.3g}"
                )
            if np.linalg.norm(step) <= settings.step_tolerance * (
                np.linalg.norm(p) + settings.step_tolerance
            ):
                converged = True
                message = "step tolerance reached"
                break
            if previous_cost - cost <= settings.cost_tolerance * max(
                np.finfo(float).eps, previous_cost
            ):
                converged = True
                message = "cost tolerance reached"
                break
        else:
            damping *= multiplier
            multiplier *= 2.0
            if debug:
                print(
                    f"LM {iteration:3d}: rejected step, "
                    f"cost={cost:.6g}, damping={damping:.3g}"
                )
            if damping > settings.max_damping:
                message = "maximum damping reached"
                break

    residuals, jacobian = evaluate(p)
    receivers = p[: 3 * n_r].reshape(n_r, 3).copy()
    senders = p[3 * n_r : n_position_parameters].reshape(n_s, 3).copy()
    if model == "toa":
        result_offsets: FloatArray | float | None = None
    elif model == "tdoa":
        result_offsets = p[n_position_parameters:].copy()
    else:
        result_offsets = float(p[-1])
    return OptimizationResult(
        receivers=receivers,
        senders=senders,
        offsets=result_offsets,
        residuals=residuals,
        jacobian=jacobian,
        cost=0.5 * float(residuals @ residuals),
        iterations=iterations,
        converged=converged,
        message=message,
    )


def optimize_toa(
    measurements: ArrayLike,
    receivers_initial: ArrayLike,
    senders_initial: ArrayLike,
    inliers: ArrayLike | None = None,
    options: LMOptions | None = None,
    debug: bool = False,
) -> OptimizationResult:
    """Optimize receiver/sender positions from TOA measurements."""
    return _optimize(
        "toa",
        measurements,
        receivers_initial,
        senders_initial,
        None,
        inliers,
        options,
        debug,
    )


def optimize_tdoa(
    measurements: ArrayLike,
    receivers_initial: ArrayLike,
    senders_initial: ArrayLike,
    offsets_initial: ArrayLike,
    inliers: ArrayLike | None = None,
    options: LMOptions | None = None,
    debug: bool = False,
) -> OptimizationResult:
    """Optimize positions and one additive offset per sender."""
    return _optimize(
        "tdoa",
        measurements,
        receivers_initial,
        senders_initial,
        offsets_initial,
        inliers,
        options,
        debug,
    )


def optimize_cotoa(
    measurements: ArrayLike,
    receivers_initial: ArrayLike,
    senders_initial: ArrayLike,
    offset_initial: float,
    inliers: ArrayLike | None = None,
    options: LMOptions | None = None,
    debug: bool = False,
) -> OptimizationResult:
    """Optimize positions and one shared additive offset."""
    return _optimize(
        "cotoa",
        measurements,
        receivers_initial,
        senders_initial,
        offset_initial,
        inliers,
        options,
        debug,
    )
