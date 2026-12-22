"""Rolling origins, scenario tables and retained-path quantile contracts."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts


def quarterly_model():
    rng = np.random.default_rng(42)
    x = rng.normal(size=44)
    y = np.zeros(44)
    for i in range(1, len(y)):
        y[i] = 1 + 0.4 * y[i - 1] + 2 * x[i] + rng.normal(scale=0.1)
    data = ts.Dataset(
        {
            "x": ts.Series(x, start=(2000, 1), freq="Q"),
            "y": ts.Series(y, start=(2000, 1), freq="Q"),
        }
    )
    model = ts.Model.from_equations(
        "y=a+rho*lag(y,1)+b*x",
        inputs=("x",),
        parameters={"a": None, "rho": None, "b": None},
    )
    return model, data


def test_backtest_matches_manual_refits_and_horizon_metrics_without_future_endogenous():
    model, data = quarterly_model()
    origins = ((2005, 4), (2006, 1), (2006, 2))
    options = {"estimate": ("a", "rho", "b")}
    result = ts.backtest(
        model,
        data,
        target="y",
        origins=origins,
        horizon=3,
        information="ex_post",
        fit_options=options,
        estimation_start=(2000, 2),
    )
    assert len(result.parameters) == len(origins)
    assert len(result.errors.rows) == 27
    for origin in result.parameters:
        history = ts.Dataset(
            {n: s.between(s.index.first, origin) for n, s in data.items()}
        )
        fit = model.fit(start=(2000, 2), end=origin, data=history, **options)
        assert dict(result.parameters[origin]) == dict(fit.parameters)
        combined = dict(history)
        combined["x"] = data["x"]
        horizon = ts.PeriodIndex(data["y"].calendar, origin.shift(1), 3)
        path = model.forecast(index=horizon, data=combined, fit_result=fit)
        selected = [r for r in result.errors.rows if r[0] == origin and r[4] == "model"]
        np.testing.assert_allclose(
            [r[5] for r in selected], path.trajectory["y"].values
        )
    for method, variable, h, n, bias, mae, rmse in result.accuracy.rows:
        errors = [r[-1] for r in result.errors.rows if r[4] == method and r[2] == h]
        assert n == 3 and variable == "y"
        assert bias == pytest.approx(np.mean(errors))
        assert mae == pytest.approx(np.mean(np.abs(errors)))
        assert rmse == pytest.approx(np.sqrt(np.mean(np.square(errors))))


def test_backtest_origin_provider_only_receives_truncated_history_and_uses_vintages():
    model, data = quarterly_model()
    seen = []

    def inputs(history, index):
        seen.append(history)
        assert all(s.index.last.ordinal < index.first.ordinal for s in history.values())
        return ts.Dataset({"x": ts.Series(np.zeros(len(index)), index=index)})

    def vintage(origin):
        return ts.Dataset(
            {n: s.between(s.index.first, origin) for n, s in data.items()}
        )

    result = ts.backtest(
        model,
        data,
        target="y",
        origins=((2005, 4),),
        information="ex_ante",
        future_inputs=inputs,
        vintages=vintage,
        window=16,
        fit_options={"estimate": ("a", "rho", "b")},
    )
    assert seen and result.errors.metadata["vintages"] == "origin snapshots"
    # Closed-form seasonal naive is last available same-quarter observation.
    seasonal = [r for r in result.errors.rows if r[4] == "seasonal_naive"]
    assert [r[5] for r in seasonal] == [data["y"].at((2005, q)) for q in range(1, 5)]


@pytest.mark.parametrize(
    "options",
    [
        {"information": "forecast"},
        {"horizon": 0},
        {"window": True},
        {"origins": ((2005, 4), (2005, 3))},
        {"fit_options": {"data": {}}},
        {"information": "ex_ante"},
        {"information": "scenario"},
    ],
)
def test_backtest_rejects_ambiguous_information_or_sample(options):
    model, data = quarterly_model()
    kwargs = dict(
        target="y",
        origins=((2005, 4),),
        information="ex_post",
        fit_options={"estimate": ("a", "rho", "b")},
        estimation_start=(2000, 2),
    )
    kwargs.update(options)
    with pytest.raises(ts.ModelValidationError):
        ts.backtest(model, data, **kwargs)


def test_backtest_input_provider_cannot_supply_future_endogenous_or_overwrite_history():
    model, data = quarterly_model()
    kwargs = dict(
        target="y",
        origins=((2005, 4),),
        information="scenario",
        fit_options={"estimate": ("a", "rho", "b")},
        estimation_start=(2000, 2),
    )
    for name in ("y", "x"):
        with pytest.raises(ts.ModelValidationError):
            ts.backtest(
                model,
                data,
                **kwargs,
                future_inputs=lambda history, index: ts.Dataset({name: history[name]}),
            )


def simple_solution():
    model = ts.Model.from_equations("y=2*x", inputs=("x",))
    problem = model.prepare(start=(2024, 1), end=(2024, 2), freq="Q", data={"x": 1.0})
    return problem, ts.solve(problem)


def test_scenario_comparison_matches_periods_and_adapter_csv_export(tmp_path):
    problem, baseline = simple_solution()
    changed = ts.solve(replace(problem, data={"x": 3.0}))
    table = ts.compare_scenarios(baseline, {"baseline": baseline, "shock": changed})
    assert table.columns == (
        "period",
        "variable",
        "scenario",
        "value",
        "baseline",
        "difference",
    )
    assert [row[-1] for row in table.rows] == [0, 0, 4, 4]
    with pytest.raises(ts.ModelValidationError):
        ts.compare_scenarios(
            baseline,
            {
                "bad": ts.Dataset(
                    {"y": changed.trajectory["y"].between((2024, 1), (2024, 1))}
                )
            },
        )
    pytest.importorskip("pandas")
    frame = ts.to_frame(table)
    assert frame["difference"].tolist() == [0, 0, 4, 4]
    frame.to_csv(tmp_path / "comparison.csv", index=False)
    assert (
        (tmp_path / "comparison.csv")
        .read_text()
        .startswith("period,variable,scenario,value,baseline,difference")
    )


def test_quantiles_are_pointwise_from_successes_and_require_retention():
    problem, _ = simple_solution()
    draws = np.array([[[0], [1]], [[2], [3]], [[4], [5]]], dtype=float)
    result = ts.run_experiment(
        problem, shocks={"exo": ("x",)}, samples=3, draws=draws, retain=True
    )
    table = result.quantiles((0.25, 0.5, 0.75))
    expected = np.quantile(
        np.stack([path["y"].values for path in result.trajectories]),
        [0.25, 0.5, 0.75],
        axis=0,
    ).T.ravel()
    np.testing.assert_allclose([r[3] for r in table.rows], expected)
    assert table.metadata["successful"] == 3 and table.metadata["failed"] == 0
    assert '"exo"' in table.metadata["uncertainty_channels"]
    assert all(r[4:] == (3, 0) for r in table.rows)
    with pytest.raises(ts.ModelValidationError):
        replace(result, trajectories=()).quantiles()
    with pytest.raises(ts.ModelValidationError):
        result.quantiles((0.5, 0.5))
    with pytest.raises(ts.ModelValidationError):
        result.quantiles((np.nan,))
    failed = replace(
        result,
        successful=2,
        trajectories=result.trajectories[:2],
        failures={2: "domain"},
    )
    assert failed.quantiles().metadata["failed"] == 1
    with pytest.raises(ts.ModelValidationError):
        replace(result, successful=0, trajectories=()).quantiles()


def test_backtest_reports_missing_truth_and_rejects_bad_vintages_or_initial_window():
    model, data = quarterly_model()
    kwargs = dict(
        target="y",
        origins=((2005, 4),),
        information="ex_post",
        fit_options={"estimate": ("a", "rho", "b")},
        estimation_start=(2000, 2),
    )
    with pytest.raises(ts.ModelValidationError, match="window"):
        ts.backtest(model, data, **dict(kwargs, window=100))
    with pytest.raises(ts.ModelValidationError, match="vintages"):
        ts.backtest(
            model,
            data,
            **kwargs,
            vintages=lambda p: ts.Dataset(
                {"y": ts.Series([1], start=(2005, 1), freq="Y")}
            ),
        )
    missing = ts.Dataset(
        {**data, "y": data["y"].replace_periods((2006, 1), (2006, 1), values=np.nan)}
    )
    with pytest.raises(ts.ModelValidationError, match="finite"):
        ts.backtest(model, missing, **kwargs)


def test_result_tables_reject_mutable_cells_and_protect_mappings():
    with pytest.raises(ts.ModelValidationError):
        ts.ResultTable(("x", "x"), ())
    with pytest.raises(ts.ModelValidationError):
        ts.ResultTable(("x",), ((1, 2),))
    with pytest.raises(ts.ModelValidationError):
        ts.ResultTable(("x",), (([1],),))
    table = ts.ResultTable(("x",), ((1,),), {"title": "scalar"})
    with pytest.raises(TypeError):
        table.metadata["title"] = "mutate"
    with pytest.raises(ts.ModelValidationError):
        ts.compare_scenarios(ts.Dataset({}), {"bad": 3})
    problem, solution = simple_solution()
    with pytest.raises(ts.ModelValidationError):
        ts.compare_scenarios(solution, {"bad": replace(solution, success=False)})
    with pytest.raises(ts.ModelValidationError):
        ts.compare_scenarios(solution, {"same": solution}, variables=("unknown",))
    with pytest.raises(ts.ModelValidationError):
        ts.compare_scenarios(solution, {"": solution})
    pytest.importorskip("pandas")
    with pytest.raises(ValueError):
        ts.to_frame(table, index="datetime")
    experiment = ts.run_experiment(
        problem,
        shocks={"exo": ("x",)},
        samples=2,
        draws=np.zeros((2, 2, 1)),
        retain=True,
    )
    with pytest.raises(ts.ResourceLimitError):
        experiment.quantiles(memory_budget_bytes=1)
    with pytest.raises(ts.ModelValidationError):
        experiment.quantiles(memory_budget_bytes=True)


def test_three_quarters_support_estimation_and_naive_but_not_seasonal_benchmark():
    data = ts.Dataset({"y": ts.Series([1.0, 2.0, 4.0, 5.0], start=(2020, 1), freq="Q")})
    model = ts.Model.from_equations("y=mean", parameters={"mean": None})
    kwargs = dict(
        target="y",
        origins=((2020, 3),),
        horizon=1,
        information="ex_post",
        fit_options={"estimate": ("mean",)},
    )
    result = ts.backtest(model, data, **kwargs, benchmarks=("naive",))
    assert {row[4] for row in result.errors.rows} == {"model", "naive"}
    naive = next(row for row in result.errors.rows if row[4] == "naive")
    assert naive[5:] == (4.0, 5.0, -1.0)
    assert {row[3] for row in result.accuracy.rows} == {1}
    with pytest.raises(
        ts.ModelValidationError,
        match=r"origin \(2020, 3\): benchmark seasonal_naive.*\(2019, 4\)",
    ):
        ts.backtest(model, data, **kwargs)
    only_model = ts.backtest(model, data, **kwargs, benchmarks=())
    assert len(only_model.errors.rows) == 1


@pytest.mark.parametrize("benchmarks", [("unknown",), ("naive", "naive")])
def test_backtest_validates_requested_benchmark_names(benchmarks):
    model, data = quarterly_model()
    with pytest.raises(ts.ModelValidationError, match="benchmarks"):
        ts.backtest(
            model,
            data,
            target="y",
            origins=((2005, 4),),
            information="ex_post",
            fit_options={},
            benchmarks=benchmarks,
        )


def test_missing_seasonal_value_identifies_origin_benchmark_and_required_quarter():
    _, data = quarterly_model()
    model = ts.Model.from_equations("y=a", parameters={"a": None})
    # Omit an early quarter from the vintage. Estimation starts later and needs
    # no such observation, but the selected seasonal benchmark does.
    data = ts.Dataset(
        {name: s.between((2005, 2), s.index.last) for name, s in data.items()}
    )
    with pytest.raises(
        ts.ModelValidationError,
        match=r"origin \(2005, 4\): benchmark seasonal_naive.*\(2005, 1\)",
    ):
        ts.backtest(
            model,
            data,
            target="y",
            origins=((2005, 4),),
            horizon=1,
            information="ex_post",
            fit_options={"estimate": ("a",)},
            estimation_start=(2005, 3),
        )


def test_fully_imposed_y_equals_x_needs_no_x_in_check_or_forecast():
    model = ts.Model.from_equations("y=x", inputs=("x",))
    path = ts.Series([2.0, 3.0, 4.0], start=(2024, 1), freq="Q")
    kwargs = dict(index=path.index, exogenized={"y": path})
    check = model.check_data(**kwargs)
    assert check.ready and check.complete
    assert check.checked == 3
    np.testing.assert_array_equal(
        model.forecast(**kwargs).trajectory["y"].values, path.values
    )


def test_partial_imposed_path_only_removes_replaced_equation_dates():
    model = ts.Model.from_equations("y=x", inputs=("x",))
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 1), 3)
    imposed = ts.Series([10.0], start=(2024, 2), freq="Q")
    check = model.check_data(index=index, exogenized={"y": imposed})
    assert [(i.name, i.period.label) for i in check.issues] == [
        ("x", (2024, 1)),
        ("x", (2024, 3)),
    ]
    data = {"x": ts.Series([2.0, np.nan, 4.0], index=index)}
    kwargs = dict(index=index, data=data, exogenized={"y": imposed})
    assert model.check_data(**kwargs).ready
    np.testing.assert_array_equal(
        model.forecast(**kwargs).trajectory["y"].values, [2.0, 10.0, 4.0]
    )


def test_other_equations_retain_shared_input_and_read_imposed_endogenous():
    model = ts.Model.from_equations("y=x\nz=y+x", inputs=("x",))
    path = ts.Series([2.0, 3.0], start=(2024, 1), freq="Q")
    check = model.check_data(index=path.index, exogenized={"y": path})
    assert {(i.name, i.period.label) for i in check.issues} == {
        ("x", (2024, 1)),
        ("x", (2024, 2)),
    }
    kwargs = dict(index=path.index, exogenized={"y": path}, data={"x": 1.0})
    assert model.check_data(**kwargs).ready
    np.testing.assert_array_equal(
        model.forecast(**kwargs).trajectory["z"].values, [3.0, 4.0]
    )


def test_missing_imposed_values_do_not_reactivate_replaced_equation():
    model = ts.Model.from_equations("y=x", inputs=("x",))
    path = ts.Series([2.0, np.nan], start=(2024, 1), freq="Q")
    check = model.check_data(index=path.index, exogenized={"y": path})
    assert not check.ready
    assert [(i.name, i.period.label, i.source, i.reason) for i in check.issues] == [
        ("y", (2024, 2), "exogenized", "missing")
    ]


@pytest.mark.parametrize(
    "mapping",
    [
        {"unknown": ts.Series([1.0], start=(2024, 1), freq="Q")},
        {"y": 1.0},
        {"y": ts.Series([1.0], start=(2024, 1), freq="M")},
    ],
)
def test_fixed_path_validation_is_shared_between_coverage_and_forecast(mapping):
    model = ts.Model.from_equations("y=x", inputs=("x",))
    kwargs = dict(
        start=(2024, 1), end=(2024, 1), freq="Q", data={"x": 1.0}, exogenized=mapping
    )
    messages = []
    for operation in (model.check_data, model.forecast):
        with pytest.raises(ts.ModelValidationError) as error:
            operation(**kwargs)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def test_missing_naive_origin_value_names_benchmark_and_required_period():
    model = ts.Model.from_equations("y=mean", parameters={"mean": None})
    data = ts.Dataset(
        {"y": ts.Series([1.0, 2.0, np.nan, 4.0], start=(2020, 1), freq="Q")}
    )
    with pytest.raises(
        ts.ModelValidationError,
        match=r"origin \(2020, 3\): benchmark naive.*\(2020, 3\)",
    ):
        ts.backtest(
            model,
            data,
            target="y",
            origins=((2020, 3),),
            horizon=1,
            information="ex_post",
            fit_options={"estimate": ("mean",)},
            benchmarks=("naive",),
        )


def test_fully_imposed_lag_equation_needs_no_history_and_has_bounded_coverage_work():
    model = ts.Model.from_equations("y=lag(y,1)+x", inputs=("x",))
    path = ts.Series([2.0, 3.0, 4.0], start=(2024, 1), freq="Q")
    kwargs = dict(index=path.index, exogenized={"y": path})
    assert model.check_data(**kwargs, max_checks=3).complete
    np.testing.assert_array_equal(
        model.forecast(**kwargs).trajectory["y"].values, path.values
    )


def test_imposed_values_outside_variable_domain_are_reported():
    model = ts.Model.from_equations("y=x", inputs=("x",))
    model = replace(
        model,
        spec=replace(
            model.spec,
            variables=tuple(
                replace(v, domain=(0.0, 5.0)) if v.name == "y" else v
                for v in model.spec.variables
            ),
        ),
    )
    path = ts.Series([6.0], start=(2024, 1), freq="Q")
    check = model.check_data(index=path.index, exogenized={"y": path})
    assert not check.ready
    assert [(i.name, i.period.label, i.reason) for i in check.issues] == [
        ("y", (2024, 1), "outside_domain")
    ]


@pytest.mark.parametrize("missing", [False, True])
def test_backtest_evaluation_errors_include_origin_variable_period_and_horizon(missing):
    data = ts.Dataset(
        {
            "y": ts.Series(
                [1.0, 2.0, 3.0, np.nan if missing else 4.0], start=(2020, 1), freq="Q"
            )
        }
    )
    model = ts.Model.from_equations("y=mean", parameters={"mean": None})
    horizon = 1 if missing else 2
    period = r"\(2020, 4\)" if missing else r"\(2021, 1\)"
    with pytest.raises(
        ts.ModelValidationError,
        match=rf"origin \(2020, 3\): evaluation y at {period}, horizon {horizon}",
    ):
        ts.backtest(
            model,
            data,
            target="y",
            origins=((2020, 3),),
            horizon=horizon,
            information="ex_post",
            fit_options={"estimate": ("mean",)},
            benchmarks=("naive",),
        )


@pytest.mark.parametrize(
    "benchmarks", [(None,), (1,), (True,), (["naive"],), ({"naive": 1},)]
)
def test_invalid_benchmark_values_raise_model_validation_before_hashing(benchmarks):
    model, data = quarterly_model()
    with pytest.raises(ts.ModelValidationError, match="strings"):
        ts.backtest(
            model,
            data,
            target="y",
            origins=((2005, 4),),
            information="ex_post",
            fit_options={"estimate": ("a", "rho", "b")},
            benchmarks=benchmarks,
        )


@pytest.mark.parametrize("imposed", [False, True])
@pytest.mark.parametrize(
    "invalid", ["parameter_name", "adjustment_name", "adjustment_calendar"]
)
def test_coverage_and_forecast_share_structural_rejection_even_with_imposed_paths(
    imposed, invalid
):
    model = ts.Model.from_equations("y=x", inputs=("x",))
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 1), 2)
    kwargs = dict(index=index, data={"x": 1.0})
    if imposed:
        kwargs["exogenized"] = {"y": ts.Series([2.0, 3.0], index=index)}
    if invalid == "parameter_name":
        kwargs["parameters"] = {"unknown": 1.0}
    elif invalid == "adjustment_name":
        kwargs["adjustments"] = {"unknown": 1.0}
    else:
        kwargs["adjustments"] = {"y": ts.Series([1.0, 2.0], start=(2024, 1), freq="M")}
    messages = []
    for method in (model.check_data, model.forecast):
        with pytest.raises(ts.ModelValidationError) as error:
            method(**kwargs)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def test_coverage_validates_structure_without_preparing_or_solving(monkeypatch):
    import tsema.simulation as simulation

    def forbidden(*args, **kwargs):
        raise AssertionError("coverage must not prepare or solve a problem")

    monkeypatch.setattr(simulation, "prepare", forbidden)
    monkeypatch.setattr(simulation, "solve", forbidden)
    model = ts.Model.from_equations("y=x", inputs=("x",))
    path = ts.Series([2.0, 3.0], start=(2024, 1), freq="Q")
    assert model.check_data(index=path.index, exogenized={"y": path}).ready
    with pytest.raises(ts.ModelValidationError, match="unknown"):
        model.check_data(
            index=path.index, exogenized={"y": path}, parameters={"unknown": 1.0}
        )
