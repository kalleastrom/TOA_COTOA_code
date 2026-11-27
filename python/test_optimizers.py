"""Unit tests for analytic Jacobians and all three optimizers."""

from __future__ import annotations

import unittest

import numpy as np

from toa_cotoa import (
    generate_synthetic_data,
    linearize_cotoa,
    linearize_toa,
    linearize_tdoa,
    optimize_cotoa,
    optimize_toa,
    optimize_tdoa,
)


class OptimizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = generate_synthetic_data(
            n_receivers=8,
            n_senders=11,
            model="tdoa",
            noise_std=1e-5,
            seed=17,
        )

    def _check_jacobian(self, model: str) -> None:
        r = self.data.receivers + 0.03
        s = self.data.senders - 0.02
        if model == "toa":
            residual, jacobian = linearize_toa(
                self.data.measurements, r, s, self.data.inliers
            )
            parameters = np.concatenate((r.ravel(), s.ravel()))
            linearize = lambda p: linearize_toa(  # noqa: E731
                self.data.measurements,
                p[: r.size].reshape(r.shape),
                p[r.size :].reshape(s.shape),
                self.data.inliers,
            )[0]
        elif model == "tdoa":
            offsets = np.zeros(s.shape[0])
            residual, jacobian = linearize_tdoa(
                self.data.measurements, r, s, offsets, self.data.inliers
            )
            parameters = np.concatenate((r.ravel(), s.ravel(), offsets))
            linearize = lambda p: linearize_tdoa(  # noqa: E731
                self.data.measurements,
                p[: r.size].reshape(r.shape),
                p[r.size : r.size + s.size].reshape(s.shape),
                p[r.size + s.size :],
                self.data.inliers,
            )[0]
        else:
            residual, jacobian = linearize_cotoa(
                self.data.measurements, r, s, 0.2, self.data.inliers
            )
            parameters = np.concatenate((r.ravel(), s.ravel(), [0.2]))
            linearize = lambda p: linearize_cotoa(  # noqa: E731
                self.data.measurements,
                p[: r.size].reshape(r.shape),
                p[r.size : r.size + s.size].reshape(s.shape),
                p[-1],
                self.data.inliers,
            )[0]

        dense_jacobian = jacobian.toarray()
        finite_difference = np.empty_like(dense_jacobian)
        epsilon = 1e-6
        for column in range(parameters.size):
            step = np.zeros_like(parameters)
            step[column] = epsilon
            finite_difference[:, column] = (
                linearize(parameters + step) - linearize(parameters - step)
            ) / (2 * epsilon)
        np.testing.assert_allclose(
            dense_jacobian, finite_difference, rtol=2e-6, atol=2e-7
        )
        self.assertEqual(residual.size, int(np.count_nonzero(self.data.inliers)))

    def test_toa_jacobian(self) -> None:
        self._check_jacobian("toa")

    def test_tdoa_jacobian(self) -> None:
        self._check_jacobian("tdoa")

    def test_cotoa_jacobian(self) -> None:
        self._check_jacobian("cotoa")

    def test_all_optimizers_reduce_cost_and_return_final_jacobian(self) -> None:
        rng = np.random.default_rng(23)
        toa = generate_synthetic_data(
            8, 11, model="toa", noise_std=1e-4, seed=18
        )
        tdoa = generate_synthetic_data(
            8, 11, model="tdoa", noise_std=1e-4, seed=19
        )
        cotoa = generate_synthetic_data(
            8, 11, model="cotoa", noise_std=1e-4, seed=20
        )
        cases = (
            (
                "toa",
                toa,
                optimize_toa(
                    toa.measurements,
                    toa.receivers + 0.1 * rng.standard_normal(toa.receivers.shape),
                    toa.senders + 0.1 * rng.standard_normal(toa.senders.shape),
                    toa.inliers,
                ),
            ),
            (
                "tdoa",
                tdoa,
                optimize_tdoa(
                    tdoa.measurements,
                    tdoa.receivers + 0.1 * rng.standard_normal(tdoa.receivers.shape),
                    tdoa.senders + 0.1 * rng.standard_normal(tdoa.senders.shape),
                    np.zeros(tdoa.senders.shape[0]),
                    tdoa.inliers,
                ),
            ),
            (
                "cotoa",
                cotoa,
                optimize_cotoa(
                    cotoa.measurements,
                    cotoa.receivers + 0.1 * rng.standard_normal(cotoa.receivers.shape),
                    cotoa.senders + 0.1 * rng.standard_normal(cotoa.senders.shape),
                    0.0,
                    cotoa.inliers,
                ),
            ),
        )
        for model, data, result in cases:
            self.assertTrue(np.isfinite(result.cost))
            self.assertLess(result.cost, 1e-5)
            self.assertEqual(result.jacobian.shape[0], result.residuals.size)
            self.assertTrue(np.all(np.isfinite(result.jacobian.data)))
            if model == "toa":
                expected_residuals, expected_jacobian = linearize_toa(
                    data.measurements, result.receivers, result.senders, data.inliers
                )
            elif model == "tdoa":
                expected_residuals, expected_jacobian = linearize_tdoa(
                    data.measurements,
                    result.receivers,
                    result.senders,
                    result.offsets,
                    data.inliers,
                )
            else:
                expected_residuals, expected_jacobian = linearize_cotoa(
                    data.measurements,
                    result.receivers,
                    result.senders,
                    result.offsets,
                    data.inliers,
                )
            np.testing.assert_allclose(result.residuals, expected_residuals)
            np.testing.assert_allclose(
                result.jacobian.toarray(), expected_jacobian.toarray()
            )

    def test_missing_and_outlier_mask_is_honored(self) -> None:
        data = generate_synthetic_data(
            7, 9, model="cotoa", missing_ratio=0.2, outlier_ratio=0.2, seed=21
        )
        result = optimize_cotoa(
            data.measurements,
            data.receivers + 0.05,
            data.senders - 0.03,
            0.0,
            data.inliers,
        )
        self.assertEqual(result.residuals.size, np.count_nonzero(data.inliers))
        self.assertLess(result.cost, 1e-10)

    def test_empty_inlier_set_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            optimize_toa(np.full((2, 3), np.nan), np.zeros((2, 3)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
