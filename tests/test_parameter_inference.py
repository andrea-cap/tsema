"""Analytical sandwich/HAC and independent complex-step IV-AR checks."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    ErrorSpec,
    IdentificationError,
    ModelValidationError,
    fit_linear,
    infer_parameters,
)

pytestmark = pytest.mark.requirement("PM-019", "PM-020", "PM-021")


def test_conditional_and_hc0_hac_match_exact_ols_matrices():
    x = np.column_stack([np.ones(4), [-3, -1, 1, 3]])
    fit = fit_linear([-4, -1, 3, 8], x)
    conditional = infer_parameters(fit)
    np.testing.assert_allclose(
        conditional.covariance, np.diag([1 / 8, 1 / 40]), atol=1e-15
    )
    assert conditional.distribution == "student_t(df=2)"
    hc = fit.infer(method="sandwich")
    np.testing.assert_allclose(hc.covariance, np.diag([1 / 16, 1 / 80]), atol=1e-11)
    corrected = fit.infer(method="sandwich", correction=True)
    np.testing.assert_allclose(corrected.covariance, conditional.covariance, atol=1e-11)
    g = x * fit.residuals[:, None]
    meat = g.T @ g + 0.5 * (g[1:].T @ g[:-1] + g[:-1].T @ g[1:])
    inverse = np.linalg.solve(x.T @ x, np.eye(2))
    hac = fit.infer(method="sandwich", lags=1)
    np.testing.assert_allclose(hac.covariance, inverse @ meat @ inverse, atol=1e-11)
    assert hac.distribution == "asymptotic_normal"
    assert np.linalg.eigvalsh(hac.covariance).min() > 0
    with pytest.raises(ValueError):
        hc.covariance.setflags(write=True)


def test_joint_beta_phi_covariance_has_exact_nonzero_cross_block():
    fit = fit_linear([5, 6, 3, 6, 5], np.ones((5, 1)), error=ErrorSpec(order=1))
    inference = fit.infer(method="sandwich")
    assert inference.names == ("coefficient_1", "ar[1]")
    np.testing.assert_allclose(inference.estimates, [5, -2 / 3], atol=1e-14)
    # Bread diag(-25/9,-3/2), score cross-product [[250/27,10/3],[10/3,8/3]].
    expected = np.array([[3 / 40, 1 / 20], [1 / 20, 2 / 27]])
    np.testing.assert_allclose(inference.covariance, expected, rtol=1e-8, atol=1e-10)
    assert inference.intervals.shape == (2, 2)
    assert np.all(inference.intervals[:, 0] < inference.estimates)
    assert np.all(inference.estimates < inference.intervals[:, 1])
    assert fit.infer().names == ("coefficient_1",)
    report = fit.summary(inference=inference)
    assert report.equations["regression"].ar[0].standard_error == pytest.approx(
        np.sqrt(2 / 27)
    )
    conditional = fit.summary().equations["regression"]
    assert conditional.ar[0].standard_error is None
    assert conditional.conditioning_periods == ()  # array fit has no invented dates
    assert any("not included" in warning for warning in conditional.warnings)


@pytest.mark.parametrize("policy", ["filtered", "levels"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("restricted", [False, True])
def test_iv_ar_sandwich_matches_independent_complex_step_bread(
    policy, order, restricted
):
    rng = np.random.default_rng(92641)
    n = 220
    z = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    u = np.zeros(n)
    for j in range(2, n):
        u[j] = 0.4 * u[j - 1] - 0.1 * u[j - 2] + rng.normal(scale=0.25)
    x = np.column_stack([np.ones(n), z[:, 1] + 0.2 * z[:, 2] + 0.3 * u])
    y = x @ [1.0, 0.7] + u
    result = fit_linear(
        y,
        x,
        instruments=z,
        error=ErrorSpec(order=order, instrument_policy=policy),
        restrictions=([[1.0, 0.0]], [1.0]) if restricted else None,
    )
    actual = result.infer(method="sandwich", lags=2, correction=True)
    b0 = np.array([1.0, 0.0]) if restricted else np.zeros(2)
    N = np.array([[0.0], [1.0]]) if restricted else np.eye(2)
    d = N.shape[1]
    point = np.r_[N.T @ (result.coefficients - b0), result.ar]

    def scores(v):
        beta = b0 + N @ v[:d]
        phi = v[d:]

        def white(a):
            return a[order:] - sum(
                phi[j - 1] * a[order - j : len(a) - j] for j in range(1, order + 1)
            )

        residual = y - x @ beta
        e = white(residual)
        wx = white(x) @ N
        instruments = white(z) if policy == "filtered" else z[order:]
        # Real moment map analytically continued with ordinary transposes.
        hat = instruments @ np.linalg.solve(
            instruments.T @ instruments, instruments.T @ wx
        )
        L = np.column_stack(
            [residual[order - j : len(y) - j] for j in range(1, order + 1)]
        )
        return np.column_stack([hat * e[:, None], L * e[:, None]])

    G = scores(point)
    G -= G.mean(axis=0)
    m = len(G)
    B = np.column_stack(
        [
            np.imag(
                scores(point.astype(complex) + 1e-20j * np.eye(len(point))[j]).mean(
                    axis=0
                )
            )
            / 1e-20
            for j in range(len(point))
        ]
    )
    M = G.T @ G / m
    for lag in (1, 2):
        cross = G[lag:].T @ G[:-lag] / m
        M += (1 - lag / 3) * (cross + cross.T)
    inv = np.linalg.solve(B, np.eye(len(point)))
    free = inv @ M @ inv.T / m * m / (m - len(point))
    transform = np.zeros((2 + order, d + order))
    transform[:2, :d] = N
    transform[2:, d:] = np.eye(order)
    np.testing.assert_allclose(
        actual.covariance, transform @ free @ transform.T, rtol=2e-6, atol=1e-10
    )
    assert result.instrument_policy == policy
    if restricted:
        np.testing.assert_array_equal(actual.covariance[0], np.zeros(2 + order))


@pytest.mark.parametrize(
    "options",
    [
        {"method": "unknown"},
        {"confidence_level": 0},
        {"confidence_level": True},
        {"method": "sandwich", "lags": -1},
        {"method": "sandwich", "lags": True},
        {"lags": 1},
        {"correction": True},
        {"method": "sandwich", "derivative_rtol": 0},
        {"method": "sandwich", "rank_rtol": -1},
    ],
)
def test_inference_rejects_invalid_or_inapplicable_options(options):
    result = fit_linear([1, 3, 4, 7], np.column_stack([np.ones(4), np.arange(4)]))
    with pytest.raises(ModelValidationError):
        result.infer(**options)


def test_joint_inference_rejects_missing_sample_and_local_nonidentification():
    result = fit_linear(np.ones(5), np.ones((5, 1)))
    with pytest.raises(ModelValidationError, match="sample"):
        replace(result, sample=None).infer(method="sandwich")
    degenerate = replace(
        result,
        coefficients=np.array([1.0]),
        ar=np.array([0.5]),
        innovations=np.zeros(4),
        error_spec=ErrorSpec(order=1),
    )
    with pytest.raises(IdentificationError, match="unidentified"):
        degenerate.infer(method="sandwich")
    with pytest.raises(ModelValidationError):
        result.infer(method="sandwich", lags=5)


def test_confidence_level_next_to_one_has_finite_intervals():
    result = fit_linear([-4, -1, 3, 8], np.column_stack([np.ones(4), [-3, -1, 1, 3]]))
    inference = result.infer(confidence_level=float(np.nextafter(1.0, 0.0)))
    assert np.isfinite(inference.intervals).all()
