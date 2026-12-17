"""Analytical designs, domain boundaries and batch-invariant sample contracts."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema.estimation import _assemble_regression

pytestmark = pytest.mark.requirement("PM-018", "PM-019", "PM-020")


def linear(expression="a+b*x", *, regression=None, transform="identity"):
    regression = regression or ts.RegressionSpec("y", ("a", "b"))
    return ts.ModelSpec(
        (
            ts.Variable("y", "endo"),
            ts.Variable("x", "exo"),
            ts.Variable("z", "exo"),
        ),
        (ts.Equation("y", ts.parse_expression(expression), transform=transform),),
        parameters=(ts.Parameter("a"), ts.Parameter("b")),
        regressions=(regression,),
    )


def test_small_regressor_is_not_lost_in_a_large_calibrated_offset():
    x = np.arange(1, 7) / 4
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), len(x))
    spec = ts.RegressionSpec("y", ("b",))
    model = linear("1e20+b*x", regression=spec)
    y = 1e20 + 2**20 * x
    fitted = ts.fit(
        model,
        {"x": ts.Series(x, index=index), "y": ts.Series(y, index=index)},
        index=index,
    )
    assert fitted.parameters["b"] == pytest.approx(2**20, rel=1e-14)
    np.testing.assert_array_equal(fitted.equations["y"].sample.design[:, 0], x)


@pytest.mark.parametrize("n", [8, 8193])
def test_affine_arithmetic_and_scientific_functions_across_batches(n):
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (1900, 1), n)
    x = np.linspace(0.5, 2, n)
    # The regressor multiplies an affine numerator, and the denominator is fixed.
    column = np.log(x) + np.sqrt(x) / 2
    y = 4 + 1.5 * column
    model = linear("a+b*(log(x)+sqrt(x)/2)")
    fitted = ts.fit(
        model,
        {"x": ts.Series(x, index=index), "y": ts.Series(y, index=index)},
        index=index,
    )
    np.testing.assert_allclose(list(fitted.parameters.values()), [4, 1.5], atol=1e-12)
    np.testing.assert_allclose(
        fitted.equations["y"].sample.design, np.column_stack([np.ones(n), column])
    )
    assert len(fitted.sample_periods["y"]) == n


def test_conditional_branches_evaluate_only_selected_real_domains():
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), 4)
    spec = ts.RegressionSpec(
        "y", ("a", "b"), conditional_sample=ts.parse_expression("true")
    )
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(
                        ts.parse_expression("x>0"), ts.parse_expression("a+b*log(x)")
                    ),
                    ts.Branch(
                        ts.parse_expression("x<0"), ts.parse_expression("a+b*sqrt(-x)")
                    ),
                ),
            ),
        ),
        parameters=(ts.Parameter("a"), ts.Parameter("b")),
        regressions=(spec,),
    )
    data = {
        "x": ts.Series([-9, -4, 1, np.e], index=index),
        "y": ts.Series([11, 8, 2, 5], index=index),
    }
    result = ts.fit(model, data, index=index)
    np.testing.assert_allclose(list(result.parameters.values()), [2, 3], atol=1e-12)
    np.testing.assert_allclose(
        result.equations["y"].sample.design[:, 1], [3, 2, 0, 1], atol=1e-15
    )


def test_short_circuit_mask_does_not_read_an_inactive_invalid_logarithm():
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), 6)
    spec = ts.RegressionSpec(
        "y", ("a", "b"), conditional_sample=ts.parse_expression("x>0 and log(x)>0")
    )
    data = {
        "x": ts.Series([-2, 0, 1, 2, 3, 4], index=index),
        "y": ts.Series([np.nan, np.nan, np.nan, 7, 9, 11], index=index),
    }
    result = ts.fit(linear(regression=spec), data, index=index)
    np.testing.assert_allclose(list(result.parameters.values()), [3, 2], atol=1e-12)
    assert result.sample_periods["y"] == (index.at(3), index.at(4), index.at(5))


def test_noncontiguous_sample_uses_calendar_history_for_transformed_response():
    full = ts.PeriodIndex(ts.Calendar.fixed(1), (1998, 1), 10)
    index = ts.PeriodIndex(full.calendar, (2000, 1), 8)
    x = np.arange(1.0, 9)
    y = [10.0, 20.0]
    for value in x:
        y.append(y[-2] + 2 + 3 * value)
    spec = ts.RegressionSpec(
        "y",
        ("a", "b"),
        conditional_sample=ts.parse_expression("x==1 or x==3 or x==6 or x==8"),
    )
    model = linear(regression=spec, transform=ts.ObservationTransform("difference", 2))
    fit = ts.fit(
        model,
        {"x": ts.Series(x, index=index), "y": ts.Series(y, index=full)},
        index=index,
    )
    np.testing.assert_allclose(list(fit.parameters.values()), [2, 3], atol=1e-12)
    assert fit.sample_periods["y"] == tuple(index.at(i) for i in [0, 2, 5, 7])
    with pytest.raises(ts.ModelValidationError, match="contiguous"):
        ts.fit(
            model,
            {"x": ts.Series(x, index=index), "y": ts.Series(y, index=full)},
            index=index,
            regressions=(replace(spec, error=ts.ErrorSpec(order=1)),),
        )


@pytest.mark.parametrize("policy", ["filtered", "levels"])
def test_iv_ar_sample_matches_explicit_array_problem(policy):
    rng = np.random.default_rng(338)
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 100)
    z = rng.normal(size=100)
    x = z + 0.1 * rng.normal(size=100)
    u = rng.normal(scale=0.1, size=100)
    for i in range(1, 100):
        u[i] += 0.3 * u[i - 1]
    y = 2 + 0.5 * x + u
    error = ts.ErrorSpec(order=1, instrument_policy=policy)
    spec = ts.RegressionSpec(
        "y",
        ("a", "b"),
        method="iv",
        instruments=(ts.Constant(1), ts.Reference("z")),
        sample_start="2001-P01",
        sample_end="2023-P04",
        error=error,
    )
    fit = ts.fit(
        linear(regression=spec),
        {
            "x": ts.Series(x, index=index),
            "y": ts.Series(y, index=index),
            "z": ts.Series(z, index=index),
        },
        index=index,
    ).equations["y"]
    expected = ts.fit_linear(
        y[4:96],
        np.column_stack([np.ones(92), x[4:96]]),
        instruments=np.column_stack([np.ones(92), z[4:96]]),
        error=error,
    )
    for name in ["coefficients", "ar", "covariance", "residuals", "innovations"]:
        np.testing.assert_allclose(
            getattr(fit, name), getattr(expected, name), atol=1e-12
        )
    assert fit.sample.periods == tuple(index)[4:96]
    assert len(fit.sample.exclusions) == 8


def test_polynomial_lag_can_use_estimated_operand_and_calibrated_basis():
    full = ts.PeriodIndex(ts.Calendar.fixed(1), (1998, 1), 10)
    index = ts.PeriodIndex(full.calendar, (2000, 1), 8)
    x = np.array([2, 4, 1, 7, 3, 8, 6, 2, 9, 5.0])
    design = x[2:] + 0.75 * x[1:-1] + 0.5 * x[:-2]
    spec = ts.RegressionSpec("y", ("a",))
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (ts.Equation("y", ts.parse_expression("2+poly_lag(a*x,3,c,d)")),),
        parameters=(ts.Parameter("a"), ts.Parameter("c", 1), ts.Parameter("d", -0.5)),
        regressions=(spec,),
    )
    fit = ts.fit(
        model,
        {"x": ts.Series(x, index=full), "y": ts.Series(2 + 3 * design, index=index)},
        index=index,
    )
    assert fit.parameters["a"] == pytest.approx(3, abs=1e-12)
    np.testing.assert_allclose(fit.equations["y"].sample.design[:, 0], design)


def test_window_reduction_preserves_small_terms_and_affine_intercept():
    full = ts.PeriodIndex(ts.Calendar.fixed(1), (1998, 1), 6)
    index = ts.PeriodIndex(full.calendar, (2000, 1), 4)
    x = ts.Series([1e16, 1, -1e16, 4, 2, 3], index=full)
    model = linear("window_sum(a+b*x,-2,0)")
    observed = _assemble_regression(
        model,
        {"x": x, "y": ts.Series([1, 2, 3, 4], index=index)},
        index,
        model.regressions[0],
        {},
    )
    assert observed.design[0, 1] == 1
    np.testing.assert_array_equal(observed.design[:, 0], 3)


@pytest.mark.parametrize(
    "expression,exception",
    [
        ("a+0*log(x)", ts.DomainError),
        ("a+0*lag(x,1)", ts.BoundaryError),
        ("a+0*x", ts.MissingObservation),
    ],
)
def test_zero_multiplier_does_not_hide_invalid_observations(expression, exception):
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), 3)
    spec = ts.RegressionSpec("y", ("a",))
    x = ts.Series(
        [np.nan, 2, 3] if exception is ts.MissingObservation else [-1, 2, 3],
        index=index,
    )
    with pytest.raises(exception):
        ts.fit(
            linear(expression, regression=spec),
            {"x": x, "y": ts.Series([1, 2, 3], index=index)},
            index=index,
        )


def test_structural_validation_count_does_not_grow_with_observations(monkeypatch):
    import tsema._array_evaluation as observed

    check = observed.validate_expression
    count = 0

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return check(*args, **kwargs)

    monkeypatch.setattr(observed, "validate_expression", counted)
    model = linear()
    counts = []
    for n in [8, 8193]:
        index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), n)
        x = np.arange(n, dtype=float)
        before = count
        ts.fit(
            model,
            {"x": ts.Series(x, index=index), "y": ts.Series(2 + 3 * x, index=index)},
            index=index,
        )
        counts.append(count - before)
    assert counts[0] == counts[1]


@pytest.mark.parametrize(
    "kind", ["identity", "log", "exp", "difference", "percent_change", "log_difference"]
)
def test_batched_response_map_matches_scalar_definition(kind):
    values = np.linspace(0.5, 2, 101)
    transform = ts.ObservationTransform(
        kind, 2 if kind in {"difference", "percent_change", "log_difference"} else 1
    )
    history = np.array([0.25, 0.375]) if transform.temporal else None
    previous = np.r_[history, values][: len(values)] if history is not None else None
    expected = np.array(
        [
            transform.apply(
                float(v), previous=float(previous[i]) if previous is not None else None
            )
            for i, v in enumerate(values)
        ]
    )
    actual = transform.observations(values, history=history)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
    assert not np.shares_memory(actual, values)


@pytest.mark.parametrize(
    "kind,values,history",
    [
        ("log", [0, 1], None),
        ("log", [-1, 1], None),
        ("exp", [10000], None),
        ("identity", [np.nan], None),
        ("difference", [1], [np.nan]),
        ("percent_change", [1], [0]),
        ("log_difference", [1], [-1]),
    ],
)
def test_vector_response_preserves_domain_rejections(kind, values, history):
    with pytest.raises(ts.DomainError):
        ts.ObservationTransform(kind).observations(values, history=history)


def test_model_expression_limits_are_used_for_observed_assembly():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 5)
    future = ts.PeriodIndex(index.calendar, index.first.shift(10001).label, 5)
    limits = ts.ExpressionLimits(offset=20000)
    expression = ts.parse_expression("a+b*lead(x,10001)", limits=limits)
    model = replace(linear(), equations=(ts.Equation("y", expression),), limits=limits)
    x = np.array([1, 2, 3, 5, 7.0])
    result = ts.fit(
        model,
        {"x": ts.Series(x, index=future), "y": ts.Series(2 + 3 * x, index=index)},
        index=index,
    )
    np.testing.assert_allclose(list(result.parameters.values()), [2, 3], atol=1e-12)


def test_inactive_writer_does_not_require_its_observations():
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), 5)
    spec = ts.RegressionSpec(
        "y", ("a", "b"), conditional_sample=ts.parse_expression("true")
    )
    model = ts.ModelSpec(
        (
            ts.Variable("y", "endo"),
            ts.Variable("x", "exo"),
            ts.Variable("unused", "exo"),
        ),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(ts.parse_expression("x>0"), ts.parse_expression("a+b*x")),
                    ts.Branch(
                        ts.parse_expression("x<=0"),
                        ts.parse_expression("a+b*log(unused)"),
                    ),
                ),
            ),
        ),
        parameters=(ts.Parameter("a"), ts.Parameter("b")),
        regressions=(spec,),
    )
    x = np.arange(1, 6.0)
    result = ts.fit(
        model,
        {"x": ts.Series(x, index=index), "y": ts.Series(1 + 2 * x, index=index)},
        index=index,
    )
    np.testing.assert_allclose(list(result.parameters.values()), [1, 2], atol=1e-12)
