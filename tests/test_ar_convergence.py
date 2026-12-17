"""Synthetic checks for explicit AR stopping rules and independent tolerances."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts

pytestmark = pytest.mark.requirement("PM-018", "PM-019")


def observations():
    rng = np.random.default_rng(24108)
    n = 120
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    u = np.zeros(n)
    for i in range(1, n):
        u[i] = 0.65 * u[i - 1] + rng.normal(scale=0.4)
    return x @ [1.4, 0.8] + u, x


def test_ar_only_uses_consecutive_estimates_and_returns_a_consistent_fit():
    y, x = observations()
    # With this deliberately loose AR tolerance, two fitted AR vectors suffice.
    error = ts.ErrorSpec(order=1, convergence="ar", ar_atol=10.0, ar_rtol=0.0)
    result = ts.fit_linear(y, x, error=error)
    assert len(result.history) == 2
    assert result.diagnostics()["ar_convergence"] == "ar"
    assert result.diagnostics()["ar_iterations"] == 2
    np.testing.assert_array_equal(result.coefficients, result.history[-1][:-1])
    np.testing.assert_array_equal(result.ar, result.history[-1][-1:])
    np.testing.assert_allclose(result.residuals, y - x @ result.coefficients)
    np.testing.assert_allclose(
        result.innovations, result.residuals[1:] - result.ar[0] * result.residuals[:-1]
    )
    whitened_x = x[1:] - result.ar[0] * x[:-1]
    np.testing.assert_allclose(whitened_x.T @ result.innovations, 0, atol=1e-12)
    # An AR estimate close to its predecessor is not necessarily a fixed point.
    residual = result.residuals
    next_phi = residual[:-1] @ residual[1:] / (residual[:-1] @ residual[:-1])
    assert abs(next_phi - result.ar[0]) > 1e-8
    joint = ts.fit_linear(y, x, error=replace(error, convergence="joint", ar_atol=None))
    assert len(joint.history) > len(result.history)
    residual = joint.residuals
    next_phi = residual[:-1] @ residual[1:] / (residual[:-1] @ residual[:-1])
    assert abs(next_phi - joint.ar[0]) < 2e-8


def test_separate_ar_tolerances_override_coefficient_tolerances():
    y, x = observations()
    loose = ts.fit_linear(
        y, x, error=ts.ErrorSpec(order=1, convergence="ar", atol=10.0, rtol=0.0)
    )
    strict = ts.fit_linear(
        y,
        x,
        error=ts.ErrorSpec(
            order=1, convergence="ar", atol=10.0, rtol=0.0, ar_atol=1e-12
        ),
    )
    assert len(strict.history) > len(loose.history)
    assert abs(strict.history[-1][-1] - strict.history[-2][-1]) <= 1e-12
    np.testing.assert_allclose(
        strict.coefficients,
        ts.fit_linear(y, x, error=ts.ErrorSpec(order=1)).coefficients,
        atol=1e-8,
    )


@pytest.mark.parametrize("policy", ["joint", "ar"])
@pytest.mark.parametrize(
    "tolerances", [{"atol": 1e-9, "rtol": 0.0}, {"atol": 0.0, "rtol": 1e-9}]
)
def test_absolute_only_and_relative_only_stopping(policy, tolerances):
    y, x = observations()
    result = ts.fit_linear(
        y, x, error=ts.ErrorSpec(order=1, convergence=policy, **tolerances)
    )
    np.testing.assert_allclose(
        result.coefficients,
        ts.fit_linear(y, x, error=ts.ErrorSpec(order=1)).coefficients,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"convergence": "beta"},
        {"convergence": None},
        {"convergence": []},
        {"atol": 0.0, "rtol": 0.0},
        {"ar_atol": 0.0, "ar_rtol": 0.0},
        {"ar_atol": -1.0},
        {"ar_rtol": float("nan")},
        {"ar_atol": float("inf")},
        {"ar_rtol": True},
        {"atol": None},
        {"order": 0, "convergence": "ar"},
        {"order": 0, "ar_atol": 0.1},
    ],
)
def test_invalid_stopping_configuration(options):
    with pytest.raises(ts.ModelValidationError):
        ts.ErrorSpec(**{"order": 1, **options})


def test_ar_only_never_silently_accepts_iteration_exhaustion():
    y, x = observations()
    with pytest.raises(ts.ConvergenceError):
        ts.fit_linear(
            y,
            x,
            error=ts.ErrorSpec(
                order=1, convergence="ar", ar_atol=10.0, max_iterations=1
            ),
        )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("instrument_policy", ["filtered", "levels"])
def test_iv_ar_stopping_preserves_selected_instrument_moments(order, instrument_policy):
    y, x = observations()
    z = np.column_stack([x, np.random.default_rng(62).normal(size=len(y))])
    result = ts.fit_linear(
        y,
        x,
        instruments=z,
        error=ts.ErrorSpec(
            order=order,
            convergence="ar",
            ar_atol=10.0,
            instrument_policy=instrument_policy,
        ),
    )
    assert len(result.history) == 2
    assert result.instrument_policy == instrument_policy
    assert result.df == len(y) - order - x.shape[1]

    def whiten(a):
        out = a[order:].copy()
        for j, phi in enumerate(result.ar, 1):
            out -= phi * a[order - j : len(a) - j]
        return out

    wx = whiten(x)
    wz = whiten(z) if instrument_policy == "filtered" else z[order:]
    projected_design = wz @ np.linalg.lstsq(wz, wx, rcond=None)[0]
    np.testing.assert_allclose(projected_design.T @ result.innovations, 0, atol=1e-12)
    np.testing.assert_allclose(result.innovations, whiten(y - x @ result.coefficients))


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_model_round_trip_preserves_stopping_policy_and_numerical_results(
    tmp_path, layout
):
    y, x = observations()
    error = ts.ErrorSpec(
        order=1, convergence="ar", atol=0.005, rtol=0.0, ar_atol=1e-7, ar_rtol=0.0
    )
    spec = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (ts.Equation("y", ts.parse_expression("a+b*x")),),
        parameters=(ts.Parameter("a"), ts.Parameter("b")),
        regressions=(ts.RegressionSpec("y", ("a", "b"), error=error),),
    )
    data = ts.Dataset(
        {
            n: ts.Series(v, start=(2000, 1), freq="Q")
            for n, v in {"y": y, "x": x[:, 1]}.items()
        }
    )
    model = ts.Model(spec, data)
    before = model.fit(index=data["y"].index)
    path = model.to_file(tmp_path / "model.toml", layout=layout)
    loaded = ts.Model.from_file(path)
    assert loaded.spec.regressions[0].error == error
    after = loaded.fit(index=loaded.data["y"].index)
    np.testing.assert_array_equal(
        before.equations["y"].coefficients, after.equations["y"].coefficients
    )
    np.testing.assert_array_equal(before.equations["y"].ar, after.equations["y"].ar)
    assert before.equations["y"].history == after.equations["y"].history


def test_non_ar_diagnostics_do_not_claim_ar_convergence():
    y, x = observations()
    diagnostics = ts.fit_linear(y, x).diagnostics()
    assert diagnostics["ar_convergence"] == "not_applicable"
    assert diagnostics["ar_iterations"] == 0
