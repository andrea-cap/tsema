"""Original response-unit, stock-endpoint and transformed forecast problems."""

from dataclasses import FrozenInstanceError
from datetime import date

import numpy as np
import pytest

from tsema import (
    BoundaryError,
    Calendar,
    DomainError,
    Equation,
    ErrorSpec,
    ModelSpec,
    ModelValidationError,
    ObservationTransform,
    Parameter,
    PeriodIndex,
    RegressionSpec,
    ResourceLimitError,
    Series,
    SolverOptions,
    Variable,
    analyze_model,
    evaluate_equation,
    evaluate_residuals,
    fit,
    fit_linear,
    goodness_of_fit,
    parse_expression,
    parse_model_spec,
    predictive_stability_test,
    prepare,
    resample,
    solve,
    tracking_adjustments,
)
from tsema.simulation import _jacobian, _system

pytestmark = pytest.mark.requirement(
    "PM-011", "PM-016", "PM-018", "PM-020", "PM-023", "PM-024", "PM-032"
)


@pytest.mark.parametrize(
    "kind,value,previous,expected",
    [
        ("identity", 3, None, 3),
        ("log", np.e, None, 1),
        ("exp", 1, None, np.e),
        ("difference", 11, 5, 6),
        ("percent_change", 12, 8, 50),
        ("log_difference", 8, 2, np.log(4)),
    ],
)
def test_observation_maps_and_inverse_preserve_units(kind, value, previous, expected):
    transform = ObservationTransform(kind)
    actual = transform.apply(value, previous=previous)
    assert actual == pytest.approx(expected)
    assert transform.apply(actual, previous=previous, inverse=True) == pytest.approx(
        value
    )
    with pytest.raises(FrozenInstanceError):
        transform.kind = "identity"


@pytest.mark.parametrize(
    "kind,value,previous",
    [
        ("log", 0, None),
        ("exp", 10000, None),
        ("percent_change", 1, 0),
        ("log_difference", 1, -1),
        ("difference", 1, None),
        ("identity", np.inf, None),
    ],
)
def test_observation_domains_are_not_silently_changed(kind, value, previous):
    with pytest.raises(DomainError):
        ObservationTransform(kind).apply(value, previous=previous)


def test_transform_lag_and_declarations_are_typed_and_bounded():
    for kind, periods in [
        ("unknown", 1),
        ("log", 2),
        ("difference", True),
        ("difference", 0),
    ]:
        with pytest.raises(ModelValidationError):
            ObservationTransform(kind, periods)
    transform = ObservationTransform("difference", 2)
    np.testing.assert_allclose(transform.observations([9, 12], history=[2, 3]), [7, 9])
    with pytest.raises(ModelValidationError):
        transform.observations([9], history=[2])
    with pytest.raises(ModelValidationError):
        ObservationTransform().observations([9], history=[2])
    with pytest.raises(DomainError):
        ObservationTransform().observations([True])
    with pytest.raises(ResourceLimitError):
        ModelSpec(
            (Variable("y", "endo"),),
            (
                Equation(
                    "y",
                    parse_expression("1"),
                    transform=ObservationTransform("difference", 10001),
                ),
            ),
        )
    tiny = ObservationTransform("log_difference").apply(
        1000, previous=1e-300, inverse=True
    )
    assert np.isfinite(tiny) and np.log(tiny) == pytest.approx(np.log(1e-300) + 1000)


@pytest.mark.parametrize("method", ["newton", "gauss_seidel"])
@pytest.mark.parametrize(
    "kind,rhs,expected",
    [
        ("difference", 10, [110, 120]),
        ("percent_change", 10, [110, 121]),
        ("log_difference", np.log(1.1), [110, 121]),
    ],
)
def test_temporal_simulations_and_tracking_use_equation_units(
    method, kind, rhs, expected
):
    cal = Calendar.fixed(1)
    index = PeriodIndex(cal, (2030, 1), 2)
    transform = ObservationTransform(kind)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("x"), transform=transform),),
    )
    history = Series([100, 200, 999], index=PeriodIndex(cal, (2029, 1), 3))
    problem = prepare(model, {"y": history, "x": rhs}, index=index)
    options = SolverOptions(method=method, linear_solver="sparse")
    root = solve(problem, solver=options)
    np.testing.assert_allclose(root.trajectory["y"].values, expected, rtol=1e-9)
    assert analyze_model(model).required_offsets["y"] == frozenset({-1})
    target = {"y": Series([120, 144], index=index)}
    adjustments = tracking_adjustments(problem, target)
    expected_rates = transform.observations([120, 144], history=[100])
    np.testing.assert_allclose(
        adjustments["y"].values, expected_rates - rhs, atol=1e-10
    )
    reproduced = solve(
        prepare(model, problem.data, index=index, adjustments=adjustments),
        solver=options,
    )
    np.testing.assert_allclose(reproduced.trajectory["y"].values, [120, 144], rtol=1e-9)
    np.testing.assert_allclose(
        evaluate_residuals(problem, root.trajectory)["y"].values, 0, atol=1e-7
    )
    assert evaluate_equation(
        model, "y", {"y": history, "x": rhs}, period=index.first
    ) == pytest.approx(expected[0])
    with pytest.raises(BoundaryError):
        solve(prepare(model, {"x": rhs}, index=index), solver=options)


def test_left_history_participates_in_static_mode_and_structural_jacobian():
    cal = Calendar.fixed(1)
    index = PeriodIndex(cal, (2030, 1), 2)
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                parse_expression("10"),
                transform=ObservationTransform("percent_change"),
            ),
        ),
    )
    history = Series([100, 200, 999], index=PeriodIndex(cal, (2029, 1), 3))
    problem = prepare(model, {"y": history}, index=index)
    point = np.array([110.0, 121.0])
    matrix = _jacobian(problem, point, _system(problem, point)[0], True).toarray()
    np.testing.assert_allclose(matrix, [[1, 0], [-1, 100 / 110]], rtol=1e-6, atol=1e-7)
    static = solve(prepare(model, {"y": history}, index=index, mode="static"))
    np.testing.assert_allclose(static.trajectory["y"].values, [110, 220], rtol=1e-8)


def test_temporal_transform_document_roundtrips_a_programmatic_model():
    document = """name="observed-rate"
[[variables]]
name="y"
role="endo"
[[equations]]
output="y"
expression="2"
transform={kind="difference",periods=2}
"""
    model = parse_model_spec(document)
    assert model.equation("y").observation_transform == ObservationTransform(
        "difference", 2
    )
    assert analyze_model(model).max_lag == 2
    with pytest.raises(ModelValidationError):
        parse_model_spec(document.replace("periods=2", "periods=2,unknown=true"))


def test_percentage_fit_matches_explicit_transformed_regression_and_forecast():
    rng = np.random.default_rng(78961)
    n = 80
    cal = Calendar.fixed(4)
    index = PeriodIndex(cal, (2020, 1), n)
    x = rng.normal(size=n)
    error = rng.normal(scale=0.1, size=n)
    for i in range(1, n):
        error[i] += 0.25 * error[i - 1]
    rates = 2 + 0.5 * x + error
    levels = np.r_[100, 100 * np.cumprod(1 + rates / 100)]
    observations = Series(levels, index=PeriodIndex(cal, index.first.shift(-1), n + 1))
    transform = ObservationTransform("percent_change")
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a+b*x"), transform=transform),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(RegressionSpec("y", ("a", "b"), error=ErrorSpec(order=1)),),
    )
    fitted = fit(model, {"y": observations, "x": Series(x, index=index)}, index=index)
    actual = fitted.equations["y"]
    baseline = fit_linear(
        rates, np.column_stack([np.ones(n), x]), error=ErrorSpec(order=1)
    )
    np.testing.assert_allclose(actual.coefficients, baseline.coefficients, atol=1e-12)
    np.testing.assert_allclose(actual.covariance, baseline.covariance, atol=1e-12)
    np.testing.assert_allclose(actual.residuals, baseline.residuals, atol=1e-12)
    assert actual.observation_transform == transform
    assert goodness_of_fit(
        actual, levels[1:], centered=True, observation_history=[100]
    )["r_squared"] == pytest.approx(
        goodness_of_fit(baseline, rates, centered=True)["r_squared"]
    )
    future = PeriodIndex(cal, index.last.shift(1), 3)
    forecast = solve(
        prepare(
            model,
            {"y": observations, "x": 0.0},
            index=future,
            mode="forecast",
            parameters=fitted.parameters,
            error_state=fitted.error_states(),
        ),
        solver=SolverOptions(linear_solver="sparse"),
    )
    expected_rates = actual.coefficients[0] + actual.residuals[-1] * actual.ar[
        0
    ] ** np.arange(1, 4)
    expected_levels = levels[-1] * np.cumprod(1 + expected_rates / 100)
    np.testing.assert_allclose(
        forecast.trajectory["y"].values, expected_levels, rtol=1e-9
    )
    future_x = np.column_stack([np.ones(3), np.zeros(3)])
    history = ([rates[-1]], [[1, x[-1]]])
    prediction = predictive_stability_test(
        actual,
        expected_levels,
        future_x,
        history=history,
        observation_history=[levels[-1]],
        inference="conditional_asymptotic",
    )
    reference = predictive_stability_test(
        baseline,
        expected_rates,
        future_x,
        history=history,
        inference="conditional_asymptotic",
    )
    assert prediction.statistic == pytest.approx(reference.statistic, abs=1e-9)


def test_percentage_observation_fit_is_not_a_weighted_level_rewrite():
    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 3)
    y = Series([10, 20, 10, 30], index=PeriodIndex(index.calendar, (2029, 1), 4))
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                parse_expression("b"),
                transform=ObservationTransform("percent_change"),
            ),
        ),
        parameters=(Parameter("b"),),
        regressions=(RegressionSpec("y", ("b",)),),
    )
    fitted = fit(model, {"y": y}, index=index)
    assert fitted.parameters["b"] == pytest.approx(250 / 3)
    np.testing.assert_allclose(fitted.equations["y"].fitted, np.full(3, 250 / 3))


def test_stock_endpoint_is_distinct_from_last_valid_and_window_missing():
    values = np.full(24, 4.0)
    values[0] = values[-1] = np.nan
    source = Series(values, index=PeriodIndex(Calendar.fixed(12), (2030, 1), 24))
    endpoint = resample(source, calendar=Calendar.fixed(1), reduction="stock")
    available = resample(
        source,
        calendar=Calendar.fixed(1),
        reduction="stock",
        stock_policy="last_observed",
    )
    np.testing.assert_equal(endpoint.values, [4, np.nan])
    np.testing.assert_equal(available.values, [4, 4])
    # Existing flow/window policies retain their separate meaning.
    assert np.all(
        np.isnan(resample(source, calendar=Calendar.fixed(1), reduction="sum").values)
    )
    np.testing.assert_allclose(
        resample(
            source, calendar=Calendar.fixed(1), reduction="sum", missing="skip"
        ).values,
        [44, 44],
    )


def test_stock_requires_a_source_endpoint_and_preserves_empty_cells():
    daily = Series(
        [1, 2], index=PeriodIndex(Calendar.gregorian_day(), date(2032, 1, 1), 2)
    )
    np.testing.assert_equal(
        resample(
            daily,
            calendar=Calendar.fixed(12),
            reduction="stock",
            completeness="partial",
        ).values,
        [np.nan],
    )
    np.testing.assert_equal(
        resample(
            daily,
            calendar=Calendar.fixed(12),
            reduction="stock",
            stock_policy="last_observed",
            completeness="partial",
        ).values,
        [2],
    )
    empty = Series([np.nan] * 12, index=PeriodIndex(Calendar.fixed(12), (2030, 1), 12))
    assert np.isnan(
        resample(
            empty,
            calendar=Calendar.fixed(1),
            reduction="stock",
            stock_policy="last_observed",
        ).values[0]
    )
    with pytest.raises(ValueError):
        resample(
            daily,
            calendar=Calendar.fixed(12),
            reduction="sum",
            stock_policy="last_observed",
        )


@pytest.mark.parametrize(
    "kind,value,previous,inverse",
    [
        ("identity", True, None, False),
        ("difference", 3.0, np.bool_(True), False),
        ("exp", 0.0, None, True),
        ("log", -1.0, None, False),
        ("difference", 1.0, np.nan, False),
        ("difference", 1.0, np.inf, True),
        ("difference", 1e308, -1e308, False),
        ("difference", 1e308, 1e308, True),
        ("percent_change", 1e308, 1e-308, False),
        ("percent_change", 1e308, 1e308, True),
    ],
)
def test_transform_invalid_inputs_and_overflow_never_become_finite_results(
    kind, value, previous, inverse
):
    with pytest.raises(DomainError):
        ObservationTransform(kind).apply(value, previous=previous, inverse=inverse)


@pytest.mark.parametrize("values", [1.0, [[1.0]], [1 + 2j], [True], [np.inf], [np.nan]])
def test_response_vectors_require_finite_real_one_dimensional_observations(values):
    with pytest.raises(DomainError):
        ObservationTransform().observations(values)


@pytest.mark.parametrize("history", [None, [True], [1 + 2j], [1, 2], [np.nan]])
def test_temporal_response_vectors_validate_history_before_producing_values(history):
    with pytest.raises((ModelValidationError, DomainError)):
        ObservationTransform("difference").observations([3.0], history=history)


@pytest.mark.parametrize("kind", [[], {}, ["log"], 1, True])
def test_observation_transform_kind_must_be_a_name(kind):
    with pytest.raises(ModelValidationError):
        ObservationTransform(kind)


def test_declarative_transform_rejects_a_non_scalar_kind_as_a_validation_error():
    document = """[[variables]]
name="y"
role="endo"
[[equations]]
output="y"
expression="1"
transform={kind=["log"]}
"""
    with pytest.raises(ModelValidationError):
        parse_model_spec(document)


@pytest.mark.parametrize("method", ["newton", "gauss_seidel"])
def test_longer_lag_preserves_separate_historical_paths_through_fit_and_forecast(
    method,
):
    calendar = Calendar.fixed(1)
    index = PeriodIndex(calendar, (2030, 1), 4)
    observed = Series(
        [10, 100, 12, 102, 14, 104], index=PeriodIndex(calendar, (2028, 1), 6)
    )
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                parse_expression("b"),
                transform=ObservationTransform("difference", 2),
            ),
        ),
        parameters=(Parameter("b"),),
        regressions=(RegressionSpec("y", ("b",)),),
    )
    fitted = fit(model, {"y": observed}, index=index)
    assert fitted.parameters["b"] == pytest.approx(2.0)
    np.testing.assert_allclose(fitted.equations["y"].residuals, 0, atol=1e-12)
    horizon = PeriodIndex(calendar, (2034, 1), 2)
    forecast = solve(
        prepare(
            model,
            {"y": observed},
            index=horizon,
            mode="forecast",
            parameters=fitted.parameters,
        ),
        solver=SolverOptions(method=method, linear_solver="sparse"),
    )
    np.testing.assert_allclose(forecast.trajectory["y"].values, [16, 106], atol=1e-10)
    np.testing.assert_allclose(
        evaluate_residuals(
            prepare(
                model, {"y": observed}, index=horizon, parameters=fitted.parameters
            ),
            forecast.trajectory,
        )["y"].values,
        0,
        atol=1e-10,
    )


def test_static_temporal_response_requires_observed_in_horizon_lags():
    calendar = Calendar.fixed(1)
    index = PeriodIndex(calendar, (2030, 1), 2)
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y", parse_expression("2"), transform=ObservationTransform("difference")
            ),
        ),
    )
    history = Series([5.0], index=PeriodIndex(calendar, (2029, 1), 1))
    dynamic = solve(prepare(model, {"y": history}, index=index))
    np.testing.assert_allclose(dynamic.trajectory["y"].values, [7, 9])
    with pytest.raises(BoundaryError):
        solve(prepare(model, {"y": history}, index=index, mode="static"))


@pytest.mark.parametrize("missing_observation", [False, True])
def test_temporal_history_distinguishes_absent_support_from_a_missing_value(
    missing_observation,
):
    from tsema import MissingObservation

    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 1)
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y", parse_expression("2"), transform=ObservationTransform("difference")
            ),
        ),
    )
    if missing_observation:
        data = Series([np.nan, 7], index=PeriodIndex(index.calendar, (2029, 1), 2))
        expected = MissingObservation
    else:
        data = Series([7], index=index)
        expected = BoundaryError
    with pytest.raises(expected):
        solve(prepare(model, {"y": data}, index=index))


def test_fully_fixed_temporal_writers_need_no_disabled_equation_history():
    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 2)
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                parse_expression("2"),
                transform=ObservationTransform("log_difference"),
            ),
        ),
    )
    path = Series([7.0, 8.0], index=index)
    problem = prepare(model, {}, index=index, exogenized={"y": path})
    solved = solve(problem)
    np.testing.assert_allclose(solved.trajectory["y"].values, path.values)
    np.testing.assert_array_equal(
        tracking_adjustments(problem, {"y": path}, fixed="zero")["y"].values, [0, 0]
    )


def test_ar_response_masks_cannot_turn_calendar_gaps_into_adjacent_observations():
    calendar = Calendar.fixed(1)
    index = PeriodIndex(calendar, (2030, 1), 6)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (
            Equation(
                "y", parse_expression("b"), transform=ObservationTransform("difference")
            ),
        ),
        parameters=(Parameter("b"),),
        regressions=(
            RegressionSpec(
                "y",
                ("b",),
                error=ErrorSpec(order=1),
                conditional_sample=parse_expression("x>0"),
            ),
        ),
    )
    observations = Series(np.arange(7.0), index=PeriodIndex(calendar, (2029, 1), 7))
    with pytest.raises(ModelValidationError, match="contiguous"):
        fit(
            model,
            {"y": observations, "x": Series([1, 0, 1, 0, 1, 1], index=index)},
            index=index,
        )


def test_raw_and_prepared_predictive_diagnostics_agree_with_a_direct_quadratic():
    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 3)
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                parse_expression("b"),
                transform=ObservationTransform("percent_change"),
            ),
        ),
        parameters=(Parameter("b"),),
        regressions=(RegressionSpec("y", ("b",)),),
    )
    fitted = fit(
        model,
        {
            "y": Series(
                [10, 20, 10, 30], index=PeriodIndex(index.calendar, (2029, 1), 4)
            )
        },
        index=index,
    ).equations["y"]
    rates = np.array([100.0, -50.0, 200.0])
    raw_r2 = goodness_of_fit(
        fitted, [20, 10, 30], observation_history=[10], centered=True
    )
    prepared_r2 = goodness_of_fit(fitted, rates, transformed=True, centered=True)
    assert raw_r2["r_squared"] == pytest.approx(0.0, abs=1e-14)
    assert prepared_r2 == raw_r2
    sigma2 = np.sum((rates - rates.mean()) ** 2) / 2
    error = np.array([25.0, -25.0]) - rates.mean()
    h = sigma2 * np.eye(2) + (sigma2 / 3) * np.ones((2, 2))
    expected = float(error @ np.linalg.solve(h, error) / 2)
    raw = predictive_stability_test(
        fitted, [37.5, 28.125], np.ones((2, 1)), observation_history=[30]
    )
    prepared = predictive_stability_test(
        fitted, [25, -25], np.ones((2, 1)), transformed=True
    )
    assert raw.statistic == pytest.approx(expected)
    assert prepared.statistic == pytest.approx(expected)
    assert raw.degrees == prepared.degrees == (2, 2)
    with pytest.raises(ModelValidationError, match="history"):
        predictive_stability_test(fitted, [37.5, 28.125], np.ones((2, 1)))


@pytest.mark.parametrize("policy", ["endpoint", "last_observed"])
def test_stock_upsampling_does_not_invent_unobserved_monthly_values(policy):
    source = Series([10.0], index=PeriodIndex(Calendar.fixed(1), (2030, 1), 1))
    result = resample(
        source, calendar=Calendar.fixed(12), reduction="stock", stock_policy=policy
    )
    np.testing.assert_equal(result.values, [np.nan] * 11 + [10.0])


def test_stock_partial_cells_keep_completeness_separate_from_endpoint_selection():
    from tsema import MissingObservation

    source = Series(
        np.arange(1.0, 11.0), index=PeriodIndex(Calendar.fixed(12), (2030, 3), 10)
    )
    with pytest.raises(MissingObservation):
        resample(
            source,
            calendar=Calendar.fixed(1),
            reduction="stock",
            completeness="require",
        )
    np.testing.assert_equal(
        resample(
            source,
            calendar=Calendar.fixed(1),
            reduction="stock",
            completeness="missing",
        ).values,
        [np.nan],
    )
    np.testing.assert_equal(
        resample(
            source,
            calendar=Calendar.fixed(1),
            reduction="stock",
            completeness="partial",
        ).values,
        [10.0],
    )


@pytest.mark.parametrize("policy", ["endpoint", "last_observed"])
@pytest.mark.parametrize("source_kind", ["leap_days", "month_partitions"])
def test_stock_endpoints_follow_real_leap_month_geometry(policy, source_kind):
    if source_kind == "leap_days":
        values = np.arange(1.0, 30.0)
        values[10] = np.nan
        source = Series(
            values, index=PeriodIndex(Calendar.gregorian_day(), date(2032, 2, 1), 29)
        )
        expected = 29.0
    else:
        source = Series(
            [1, np.nan, 3], index=PeriodIndex(Calendar.month_partition(3), (2032, 4), 3)
        )
        expected = 3.0
    result = resample(
        source, calendar=Calendar.fixed(12), reduction="stock", stock_policy=policy
    )
    np.testing.assert_equal(result.values, [expected])
    assert result.index.first.label == (2032, 2)


@pytest.mark.parametrize("policy", ["endpoint", "last_observed"])
def test_stock_empty_inputs_preserve_the_declared_target_calendar(policy):
    source = Series.empty(calendar=Calendar.fixed(12), origin=(2030, 1))
    result = resample(
        source, calendar=Calendar.fixed(1), reduction="stock", stock_policy=policy
    )
    assert len(result) == 0 and result.calendar == Calendar.fixed(1)
    assert result.index.first.label == (2030, 1)
