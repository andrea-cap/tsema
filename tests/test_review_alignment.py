"""Preflight constraints, name selection and calendar-aware table export."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import tsema as ts


@pytest.mark.parametrize(
    "imports",
    [
        "from tsema import IVDiagnostics",
        "from tsema.iv_diagnostics import iv_diagnostics",
        "from tsema import Model; from tsema.iv_diagnostics import iv_diagnostics",
    ],
)
def test_iv_public_callable_is_independent_of_import_order(imports):
    code = (
        "import tsema\n"
        + imports
        + "\nfrom tsema.iv_diagnostics import iv_diagnostics\n"
        + "assert tsema.iv_diagnostics is iv_diagnostics\n"
        + "assert callable(tsema.iv_diagnostics)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr


def test_goodness_of_fit_requires_an_explicit_centering_convention():
    x = np.arange(1.0, 6.0)
    y = 2.0 * x + np.array([0.1, -0.1, 0.1, -0.1, 0.1])
    fit = ts.fit_linear(y, x[:, None])
    for centered in (True, False):
        result = ts.goodness_of_fit(fit, y, centered=centered)
        denominator = np.sum((y - y.mean()) ** 2) if centered else y @ y
        expected = 1.0 - (fit.residuals @ fit.residuals) / denominator
        assert result["r_squared"] == pytest.approx(expected)
    with pytest.raises(ts.ModelValidationError, match="explicitly True or False"):
        ts.goodness_of_fit(fit, y, centered=None)


def test_coverage_and_forecast_validate_bounds_without_solving(monkeypatch):
    model = ts.Model.from_equations(
        "output=beta*income", inputs="income", parameters={"beta": 0.5}
    )
    model = replace(
        model,
        spec=replace(
            model.spec,
            parameters=(replace(model.spec.parameters[0], bounds=(0.0, 1.0)),),
        ),
    )
    kwargs = dict(
        start=(2024, 1),
        end=(2024, 1),
        freq="Q",
        data={"income": 1.0},
        parameters={"beta": 2.0},
    )
    for operation in (model.check_data, model.forecast):
        with pytest.raises(ts.DomainError, match="beta.*bounds"):
            operation(**kwargs)
    import tsema.simulation as simulation

    monkeypatch.setattr(
        simulation,
        "solve",
        lambda *args, **kwargs: pytest.fail("coverage invoked solver"),
    )
    assert model.check_data(**dict(kwargs, parameters={"beta": 1.0})).ready


def test_parameter_equalities_are_checked_when_values_are_available():
    model = ts.Model.from_equations(
        "output=a+b*income", inputs="income", parameters={"a": None, "b": None}
    )
    model = replace(
        model,
        spec=replace(
            model.spec,
            restrictions=(ts.LinearRestriction("sum", {"a": 1.0, "b": 1.0}, 3.0),),
        ),
    )
    kwargs = dict(start=(2024, 1), end=(2024, 1), freq="Q", data={"income": 1.0})
    missing = model.check_data(**kwargs, parameters={"a": 1.0})
    assert not missing.ready and [issue.name for issue in missing.issues] == ["b"]
    for operation in (model.check_data, model.forecast):
        with pytest.raises(ts.ModelValidationError, match="equalities"):
            operation(**kwargs, parameters={"a": 2.0, "b": 2.0})
    assert model.check_data(**kwargs, parameters={"a": 1.0, "b": 2.0}).ready


def test_mixed_calendar_result_table_keeps_identifiers_and_exports_them(tmp_path):
    pd = pytest.importorskip("pandas")
    q = ts.Calendar.from_frequency("Q").period((2024, 1))
    m = ts.Calendar.from_frequency("M").period((2024, 1))
    table = ts.ResultTable(("period", "value"), ((q, 1.0), (m, 2.0)), {"unit": "index"})
    frame = ts.to_frame(table)
    assert list(frame.columns) == ["period", "value"]
    assert frame.attrs["tsema_result_calendars"] == {"period": ("fixed:4", "fixed:12")}
    report = ts.to_frame(table, include_calendar=True)
    report.to_csv(tmp_path / "report.csv", index=False)
    exported = pd.read_csv(tmp_path / "report.csv")
    assert exported["period_calendar"].tolist() == ["fixed:4", "fixed:12"]
    assert report.attrs["tsema_result"]["unit"] == "index"
    with pytest.raises(ValueError, match="already exists"):
        ts.to_frame(
            ts.ResultTable(("period", "period_calendar"), ((q, "existing"),)),
            include_calendar=True,
        )
    with pytest.raises(ValueError, match="ResultTable"):
        ts.to_frame(ts.Dataset({}), include_calendar=True)


@pytest.mark.parametrize("name", ["y", "income"])
def test_single_name_selectors_do_not_split_strings(name):
    series = ts.Series([1.0, 2.0, 3.0], start=(2024, 1), freq="Q")
    dataset = ts.Dataset({name: series})
    assert list(dataset.select(name)) == [name]
    np.testing.assert_array_equal(
        dataset.combine(name, reduction="sum").values, series.values
    )
    np.testing.assert_array_equal(dataset.coalesce(name).values, series.values)
    report = ts.compare_scenarios(dataset, {"same": dataset}, variables=name)
    assert len(report.rows) == 3
    assert all(row[1] == name for row in report.rows)


@pytest.mark.parametrize(
    "value", [b"income", [None], [["income"]], {"income"}, ["income", "income"], ""]
)
def test_named_selectors_reject_malformed_or_ambiguous_values(value):
    series = ts.Series([1.0, 2.0, 3.0], start=(2024, 1), freq="Q")
    data = ts.Dataset({"income": series})
    for operation in (
        lambda: data.select(value),
        lambda: ts.compare_scenarios(data, {"same": data}, variables=value),
        lambda: ts.Model.from_equations("output=income", inputs=value),
    ):
        with pytest.raises(ts.ModelValidationError):
            operation()


def test_iv_endogenous_and_parameter_responses_accept_one_name():
    rng = np.random.default_rng(42)
    z = rng.normal(size=80)
    x = z + rng.normal(size=80)
    fit = ts.fit_linear(
        2 * x + rng.normal(size=80),
        np.column_stack([np.ones(80), x]),
        instruments=np.column_stack([np.ones(80), z]),
    )
    iv = ts.iv_diagnostics(fit, endogenous="coefficient_2")
    assert tuple(iv.first_stage) == ("coefficient_2",)
    model = ts.Model.from_equations(
        "output=propensity*income", inputs="income", parameters={"propensity": 0.8}
    )
    problem = model.prepare(
        start=(2024, 1), end=(2024, 1), freq="Q", data={"income": 10.0}
    )
    sensitivity = ts.differentiate_parameters(
        problem,
        parameters="propensity",
        outputs=(ts.Output("output", problem.index.first),),
    )
    np.testing.assert_allclose(sensitivity.values, [[10.0]], atol=1e-6)
    solved = ts.solve(problem)
    residuals = ts.evaluate_residuals(problem, solved.trajectory, outputs="output")
    assert np.max(np.abs(residuals["output"].values)) < 1e-8
