"""Original facade/service parity, explicit histories and coverage contracts."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Branch,
    Calendar,
    Dataset,
    Equation,
    ErrorSpec,
    ErrorState,
    MissingObservation,
    Model,
    ModelSpec,
    ModelValidationError,
    Parameter,
    PeriodIndex,
    RegressionSpec,
    ResourceLimitError,
    Series,
    SolverOptions,
    Variable,
    check_inputs,
    fit,
    parse_expression,
    prepare,
    solve,
    summarize_fit,
)

pytestmark = pytest.mark.requirement("PM-003", "PM-014", "PM-018", "PM-020", "PM-032")


def application():
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a+b*x")),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(RegressionSpec("y", ("a", "b")),),
    )
    data = Dataset(
        {
            "x": Series([-3, -1, 1, 3], start=(2010, 1), freq="Y"),
            "y": Series([-4, -1, 3, 8], start=(2010, 1), freq="Y"),
        }
    )
    return Model(spec, data, SolverOptions(linear_solver="dense"))


def test_fit_forecast_and_summary_share_services_and_leave_model_unchanged():
    model = application()
    index = model.data["y"].index
    explicit = fit(model.spec, model.data, index=index)
    convenient = model.fit(start=(2010, 1), end=(2013, 1))
    assert convenient.parameters == explicit.parameters
    np.testing.assert_array_equal(
        convenient.equations["y"].covariance, explicit.equations["y"].covariance
    )
    report = convenient.summary(centered=True)
    assert str(report) == str(summarize_fit(explicit, centered=True))
    equation = report.equations["y"]
    assert [r.name for r in equation.coefficients] == ["a", "b"]
    assert equation.diagnostics["r_squared"] == pytest.approx(80 / 81)
    assert equation.sample_start.label == (2010, 1)
    assert equation.sample_end.label == (2013, 1)
    assert "a" in str(report) and "student_t" in str(report)
    future = {"x": Series([2, 3], start=(2014, 1), freq="Y")}
    horizon = future["x"].index
    expected = solve(
        prepare(
            model.spec,
            future,
            index=horizon,
            parameters=explicit.parameters,
            mode="forecast",
        ),
        solver=model.solver,
    )
    actual = model.forecast(
        start=(2014, 1), end=(2015, 1), data=future, fit_result=convenient
    )
    np.testing.assert_allclose(
        actual.trajectory["y"].values, expected.trajectory["y"].values, rtol=0, atol=0
    )
    np.testing.assert_allclose(actual.trajectory["y"].values, [5.5, 7.5])
    assert actual.solver == model.solver
    assert all(p.value is None for p in model.spec.parameters)
    np.testing.assert_equal(model.data["y"].values, [-4, -1, 3, 8])
    with pytest.raises(ModelValidationError, match="exclusive"):
        model.forecast(
            index=horizon, fit_result=convenient, parameters=explicit.parameters
        )
    other = replace(
        model,
        spec=replace(model.spec, equations=(Equation("y", parse_expression("a-b*x")),)),
    )
    with pytest.raises(ModelValidationError, match="different model"):
        other.forecast(index=horizon, fit_result=convenient)


def test_facade_invokes_canonical_functions(monkeypatch):
    import tsema.estimation as estimation
    import tsema.simulation as simulation

    model = application()
    calls = []
    original_fit = estimation.fit

    def spy_fit(*args, **kwargs):
        calls.append("fit")
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(estimation, "fit", spy_fit)
    fitted = model.fit(index=model.data["y"].index, regressions=model.spec.regressions)
    original_prepare, original_solve = simulation.prepare, simulation.solve

    def spy_prepare(*args, **kwargs):
        calls.append("prepare")
        return original_prepare(*args, **kwargs)

    def spy_solve(*args, **kwargs):
        calls.append("solve")
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(simulation, "prepare", spy_prepare)
    monkeypatch.setattr(simulation, "solve", spy_solve)
    override = SolverOptions(linear_solver="sparse", residual_atol=1e-11)
    result = model.solve(
        start=(2010, 1), end=(2013, 1), parameters=fitted.parameters, solver=override
    )
    assert calls == ["fit", "prepare", "solve"] and result.solver == override
    assert model.solver.linear_solver == "dense"

    import tsema.equation_text as syntax

    def no_format(*args, **kwargs):
        raise AssertionError(
            "an identical mathematical structure must not require text conversion"
        )

    monkeypatch.setattr(syntax, "format_expression", no_format)
    model.forecast(index=model.data["y"].index, fit_result=fitted)
    assert calls == ["fit", "prepare", "solve", "prepare", "solve"]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"start": (2010, 1)},
        {"end": (2013, 1)},
        {"index": PeriodIndex(Calendar.fixed(1), (2010, 1), 4), "freq": 1},
        {"start": (2013, 1), "end": (2010, 1)},
    ],
)
def test_facade_never_guesses_endpoints_or_ignores_conflicting_options(options):
    with pytest.raises(ModelValidationError):
        application().fit(**options)


def test_mixed_calendars_require_an_explicit_choice():
    model = application()
    data = model.data.with_series({"unused": Series([1], start=(2010, 1), freq="Q")})
    with pytest.raises(ModelValidationError, match="mixed"):
        replace(model, data=data).fit(start=(2010, 1), end=(2013, 1))
    result = replace(model, data=data).fit(start=(2010, 1), end=(2013, 1), freq="Y")
    assert result.parameters == model.fit(index=model.data["y"].index).parameters


def test_history_adjustments_and_root_policy_match_explicit_residual_service():
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("2*x")),),
    )
    index = PeriodIndex(Calendar.fixed(1), (2020, 1), 3)
    data = {"x": Series([2, 2, 2], index=index), "y": Series([6, 9, 10], index=index)}
    adjustments = {"y": Series([1, 3, 1], index=index)}
    state = ErrorState.from_observations(
        spec,
        data,
        output="y",
        index=index,
        coefficients=(0.4,),
        adjustments=adjustments,
        stationarity_margin=0.2,
    )
    np.testing.assert_allclose(state.disturbances.values, [1, 2, 5])
    assert state.stationarity_margin == 0.2
    model = Model(spec, Dataset(data))
    expected = solve(
        prepare(
            spec,
            {"x": 2.0},
            index=PeriodIndex(Calendar.fixed(1), (2023, 1), 1),
            error_state={"y": state},
            mode="forecast",
        )
    )
    actual = model.forecast(
        start=(2023, 1),
        end=(2023, 1),
        data={"x": 2.0},
        freq="Y",
        error_state={"y": state},
    )
    np.testing.assert_allclose(
        actual.trajectory["y"].values, expected.trajectory["y"].values
    )
    np.testing.assert_allclose(actual.trajectory["y"].values, [6])
    with pytest.raises(ModelValidationError, match="stationary"):
        ErrorState((0.9999995,), data["y"])
    assert ErrorState(
        (0.9999995,), data["y"], stationarity_margin=1e-8
    ).coefficients == (0.9999995,)


def test_error_states_retain_fitting_stationarity_policy():
    sample = Series([5, 6, 3, 6, 5], start=(2020, 1), freq="Y")
    spec = ModelSpec(
        (Variable("y", "endo"),),
        (Equation("y", parse_expression("a")),),
        parameters=(Parameter("a"),),
        regressions=(
            RegressionSpec(
                "y", ("a",), error=ErrorSpec(order=1, stationarity_margin=0.1)
            ),
        ),
    )
    result = fit(spec, {"y": sample}, index=sample.index)
    assert result.error_states()["y"].stationarity_margin == 0.1
    assert result.error_states()["y"].disturbances.index == sample.index


def test_coverage_distinguishes_adjustments_from_observations_and_branches():
    model = application()
    index = model.data["y"].index
    adjustments = {"y": Series([0, np.nan, 0, 0], index=index)}
    a = model.check_data(
        index=index, parameters={"a": 1.5, "b": 2.0}, adjustments=adjustments
    )
    b = check_inputs(
        model.spec,
        model.data,
        index=index,
        parameters={"a": 1.5, "b": 2.0},
        adjustments=adjustments,
    )
    assert a == b and not a.ready
    issue = a.issues[0]
    assert (
        issue.name == "y"
        and issue.source == "adjustments"
        and issue.reason == "missing"
    )
    assert issue.period.label == (2011, 1)
    branch = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (
            Equation(
                "y",
                branches=(Branch(parse_expression("x>0"), parse_expression("x")),),
                fallback="observed",
            ),
        ),
    )
    check = check_inputs(branch, {"x": model.data["x"]}, index=index)
    assert check.ready and not check.complete
    assert all(i.conditional and i.source == "data" for i in check.issues)
    with pytest.raises(ResourceLimitError, match="budget"):
        model.check_data(index=index, max_checks=1)


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_loaded_facade_and_original_fit_have_the_same_canonical_structure(
    tmp_path, layout
):
    model = application()
    fitted = model.fit(start=(2010, 1), end=(2013, 1))
    path = model.to_file(tmp_path / "model.toml", layout=layout)
    loaded = Model.from_file(path)
    future = {"x": Series([2, 3], start=(2014, 1), freq="Y")}
    actual = loaded.forecast(
        start=(2014, 1), end=(2015, 1), data=future, fit_result=fitted
    )
    np.testing.assert_allclose(actual.trajectory["y"].values, [5.5, 7.5])
    estimated = loaded.fit(start=(2010, 1), end=(2013, 1))
    np.testing.assert_allclose(
        estimated.equations["y"].coefficients,
        fitted.equations["y"].coefficients,
        atol=1e-13,
    )
    joint = estimated.infer(method="sandwich")
    report = estimated.summary(inference=joint)
    assert report.equations["y"].inference_method == "sandwich"
    with pytest.raises(TypeError):
        joint["y"] = None


def test_summary_records_exclusions_and_rejects_unrelated_inference():
    model = application()
    regression = replace(
        model.spec.regressions[0], conditional_sample=parse_expression("x != -1")
    )
    fitted = model.fit(
        start=(2010, 1), end=(2013, 1), regressions=(regression,), rank_rtol=1e-10
    )
    report = fitted.summary()
    equation = report.equations["y"]
    assert equation.exclusions[0][0].label == (2011, 1)
    assert equation.exclusions[0][1] == "condition_false"
    assert equation.convergence["rank_rtol"] == 1e-10
    with pytest.raises(ModelValidationError, match="contiguous"):
        fitted.equations["y"].infer(method="sandwich", lags=1)
    with pytest.raises(ModelValidationError, match="unknown equation"):
        fitted.summary(
            inference={
                "unknown": model.fit(index=model.data["y"].index).equations["y"].infer()
            }
        )
    with pytest.raises(ModelValidationError, match="do not match"):
        fitted.summary(
            inference={
                "y": model.fit(index=model.data["y"].index).equations["y"].infer()
            }
        )


@pytest.mark.parametrize("margin", [0, -1, np.nan, np.inf, True, "invalid"])
def test_history_root_margin_is_validated(margin):
    with pytest.raises(ModelValidationError, match="stationarity_margin"):
        ErrorState(
            (0.4,), Series([1], start=(2020, 1), freq="Y"), stationarity_margin=margin
        )


def test_missing_used_disturbance_and_static_leads_fail_with_context():
    sample = Series([np.nan], start=(2020, 1), freq="Y")
    state = ErrorState((0.4,), sample)
    with pytest.raises(MissingObservation, match="disturbance history"):
        state.at((2020, 1))
    spec = ModelSpec(
        (Variable("y", "endo"),),
        (Equation("y", parse_expression("0.5*lead(y,1)")),),
    )
    index = PeriodIndex(Calendar.fixed(1), (2020, 1), 1)
    for call in (check_inputs, prepare):
        with pytest.raises(ModelValidationError, match="leads"):
            call(spec, {}, index=index, mode="static")


@pytest.mark.parametrize(
    "method,service,excluded",
    [
        (Model.fit, fit, {"model", "data", "index"}),
        (Model.prepare, prepare, {"model", "data", "index"}),
        (Model.solve, solve, {"problem", "solver"}),
        (Model.check_data, check_inputs, {"model", "data", "index", "mode"}),
    ],
)
def test_facade_exposes_service_options_with_matching_defaults(
    method, service, excluded
):
    import inspect

    bound = inspect.signature(method).parameters
    for name, parameter in inspect.signature(service).parameters.items():
        if name in excluded:
            continue
        assert name in bound, name
        assert bound[name].default == parameter.default, name
