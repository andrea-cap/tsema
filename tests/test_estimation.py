"""Original analytical M14 A01–A04 and independently generated AR checks."""

import numpy as np
import pytest

from tsema import (
    Calendar,
    Equation,
    ModelSpec,
    Parameter,
    PeriodIndex,
    RegressionSpec,
    Series,
    Variable,
    parse_expression,
)
from tsema.diagnostics import (
    chow_test,
    coefficient_stability_test,
    coefficient_tests,
    goodness_of_fit,
    nested_model_test,
    predictive_stability_test,
)
from tsema.errors import ConvergenceError, DomainError, IdentificationError
from tsema.estimation import fit, fit_linear
from tsema.model import ErrorSpec

pytestmark = pytest.mark.requirement("PM-018", "PM-019", "PM-020", "PM-021")


def sample():
    """A01: b=(1.5,2), residuals=(.5,-.5,-.5,.5), SSE=1."""
    return np.array([-4, -1, 3, 8.0]), np.column_stack([np.ones(4), [-3, -1, 1, 3]])


def test_ols_restrictions_covariance_and_immutability():
    y, x = sample()
    result = fit_linear(y, x)
    np.testing.assert_allclose(result.coefficients, [1.5, 2])
    np.testing.assert_allclose(result.covariance, np.diag([1 / 8, 1 / 40]), atol=1e-15)
    np.testing.assert_allclose(x.T @ result.residuals, 0, atol=1e-13)
    assert result.sse == pytest.approx(1)
    assert result.df == 2
    restricted = fit_linear(y, x, restrictions=([[0, 1]], [1]))
    np.testing.assert_allclose(restricted.coefficients, [1.5, 1])
    np.testing.assert_allclose(restricted.covariance, np.diag([7 / 4, 0]))
    assert restricted.sse == pytest.approx(21)
    assert nested_model_test(result, restricted).statistic == pytest.approx(40)
    assert goodness_of_fit(result, y, centered=True)["r_squared"] == pytest.approx(
        80 / 81
    )
    assert coefficient_tests(result)[0][0] == pytest.approx(1.5 / np.sqrt(1 / 8))
    with pytest.raises(ValueError):
        result.coefficients.setflags(write=True)
    fixed = fit_linear(y, x, restrictions=(np.eye(2), [1.5, 2]))
    assert fixed.df == 4 and fixed.free_dimension == 0
    np.testing.assert_array_equal(fixed.covariance, np.zeros((2, 2)))


def test_iv_uses_structural_residual_variance():
    z = np.column_stack([np.ones(4), [-3, -1, 1, 3]])
    x = np.column_stack([np.ones(4), [-2, 0, 1, 5]])
    y = np.array([-5, 2, 4, 11.0])
    result = fit_linear(y, x, instruments=z)
    np.testing.assert_allclose(result.coefficients, [8 / 11, 25 / 11])
    assert result.sse == pytest.approx(np.sum((y - x @ result.coefficients) ** 2))
    assert "asymptotic" in result.diagnostics()["inference"]


@pytest.mark.parametrize("kind", ["rank", "instrument", "missing", "restriction"])
def test_invalid_identification_and_nonfinite_data(kind):
    y, x = sample()
    if kind == "rank":
        x[:, 1] = 1
    if kind == "missing":
        y[0] = np.nan
    kwargs = (
        {"instruments": np.ones((4, 1))}
        if kind == "instrument"
        else {"restrictions": ([[0, 1], [0, 1]], [1, 2])}
        if kind == "restriction"
        else {}
    )
    with pytest.raises((IdentificationError, DomainError)):
        fit_linear(y, x, **kwargs)


def test_conditional_ar_matches_its_fixed_point_equations():
    rng = np.random.default_rng(46213)
    n = 500
    driver = rng.normal(size=n)
    disturbance = np.zeros(n)
    for i in range(1, n):
        disturbance[i] = 0.35 * disturbance[i - 1] + rng.normal(scale=0.2)
    x = np.column_stack([np.ones(n), driver])
    y = x @ np.array([1.2, 0.7]) + disturbance
    result = fit_linear(y, x, error=ErrorSpec(order=1))
    residual = y - x @ result.coefficients
    expected = np.linalg.lstsq(residual[:-1, None], residual[1:], rcond=None)[0]
    np.testing.assert_allclose(result.ar, expected, atol=2e-8)
    np.testing.assert_allclose(
        result.innovations, residual[1:] - result.ar[0] * residual[:-1]
    )
    assert result.df == n - 1 - 2
    assert abs(result.ar[0] - 0.35) < 0.1
    with pytest.raises(ConvergenceError):
        fit_linear(y, x, error=ErrorSpec(order=1, max_iterations=1))


def test_model_design_assembly_pdl_and_external_parameter_mapping():
    index = PeriodIndex(Calendar.fixed(1), start=(2000, 1), length=6)
    observed = PeriodIndex(Calendar.fixed(1), start=(1998, 1), length=8)
    driver = Series([1, 4, 2, 7, 3, 9, 5, 8], index=observed)
    values = []
    for p in index:
        values.append(
            2 * driver.at(p) + 1.5 * driver.at(p.shift(-1)) + driver.at(p.shift(-2))
        )
    spec = RegressionSpec("y", ("a", "b"))
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("poly_lag(x,3,a,b)")),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(spec,),
    )
    result = fit(model, {"y": Series(values, index=index), "x": driver}, index=index)
    assert dict(result.parameters) == pytest.approx({"a": 2, "b": -1})
    assert model.parameters[0].value is None


def test_stability_statistics_follow_direct_formulas():
    x = np.column_stack([np.ones(12), np.arange(12.0)])
    y = 1 + 2 * x[:, 1] + np.array([1, -1, 0, 1, -1, 0] * 2) * 0.3
    pooled, left, right = (
        fit_linear(y, x),
        fit_linear(y[:6], x[:6]),
        fit_linear(y[6:], x[6:]),
    )
    expected = (pooled.sse - left.sse - right.sse) / 2 / ((left.sse + right.sse) / 8)
    assert chow_test(y, x, split=6).statistic == pytest.approx(
        max(0, expected), abs=1e-12
    )
    assert predictive_stability_test(left, y[6:], x[6:]).statistic >= 0
    assert coefficient_stability_test(left, right).statistic >= 0


def test_model_masks_restrictions_and_lag_covariance_are_explicit():
    from tsema import LagBasis, LinearRestriction

    index = PeriodIndex(Calendar.fixed(1), start=(2000, 1), length=8)
    x = Series([-3, -1, 1, 3, 5, 7, 9, 11], index=index)
    y = Series(1.5 + 2 * x.values + np.tile([0.5, -0.5, -0.5, 0.5], 2), index=index)
    spec = RegressionSpec(
        "y",
        ("a", "b"),
        restrictions=("slope",),
        conditional_sample=parse_expression("x<4"),
    )
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a+b*x")),),
        parameters=(Parameter("a"), Parameter("b")),
        restrictions=(LinearRestriction("slope", {"b": 1}, 1),),
        regressions=(spec,),
    )
    result = fit(model, {"y": y, "x": x}, index=index)
    np.testing.assert_allclose(result.equations["y"].coefficients, [1.5, 1])
    assert len(result.sample_periods["y"]) == 4
    assert not result.error_states()
    weights, cov = result.equations["y"].expanded_lag(
        LagBasis(("a", "b"), 3), parameters=("a", "b")
    )
    np.testing.assert_allclose(weights, [1.5, 2, 2.5])
    assert cov.shape == (3, 3)


def test_fit_to_forecast_ar_bridge_uses_original_residual_history():
    from tsema import prepare, solve

    rng = np.random.default_rng(617)
    n = 150
    index = PeriodIndex(Calendar.fixed(4), start=(1990, 1), length=n)
    x = rng.normal(size=n)
    noise = rng.normal(scale=0.1, size=n)
    for i in range(1, n):
        noise[i] += 0.2 * noise[i - 1]
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a+b*x")),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(RegressionSpec("y", ("a", "b"), error=ErrorSpec(order=1)),),
    )
    fitted = fit(
        model,
        {"y": Series(1 + 2 * x + noise, index=index), "x": Series(x, index=index)},
        index=index,
    )
    future = PeriodIndex(index.calendar, start=index.last.shift(1).label, length=2)
    result = solve(
        prepare(
            model,
            {"x": 0.0},
            index=future,
            mode="forecast",
            parameters=fitted.parameters,
            error_state=fitted.error_states(),
        )
    )
    regression = fitted.equations["y"]
    expected = fitted.parameters["a"] + regression.residuals[-1] * regression.ar[
        0
    ] ** np.array([1, 2])
    np.testing.assert_allclose(result.trajectory["y"].values, expected, atol=1e-9)


def test_conditional_predictive_quadratic_uses_whitened_observed_history():
    from tsema import LinearFit, ModelValidationError, predictive_stability_test

    # A conditional-GLS summary at fixed phi: innovations and structural
    # disturbances agree, and the regressor precision is 31.25.
    innovation = np.array([1, -1, 1, -1, 1.0])
    white_x = np.array([np.sqrt(31.25 / 2), np.sqrt(31.25 / 2), 0, 0, 0])
    structural, design = [0.0], [0.0]
    for e, x in zip(innovation, white_x, strict=True):
        structural.append(0.5 * structural[-1] + e)
        design.append(0.5 * design[-1] + x)
    fitted = LinearFit(
        np.array([1.0]),
        np.array([[0.04]]),
        np.array(design),
        np.array(structural),
        innovation,
        np.array([0.5]),
        1,
        4,
        "ols",
        (),
        np.array([np.sqrt(31.25)]),
    )
    with pytest.raises(ModelValidationError):
        predictive_stability_test(fitted, [4, 8], [[2], [4]])
    result = predictive_stability_test(
        fitted,
        [4, 8],
        [[2], [4]],
        history=([2], [[1]]),
        inference="conditional_asymptotic",
    )
    # Whitened regressors/errors are (1.5,3). H=1.25 I+0.04 xx'.
    assert result.statistic == pytest.approx(11.25 / 1.7)
    assert result.degrees == (2,) and "asymptotic" in result.reference
