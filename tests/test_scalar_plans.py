"""Scalar plans preserve analytic values, lazy reads and live solver states."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema._scalar_evaluation import _plans
from tsema._simulation_evaluation import _Workspace
from tsema.evaluation import _run
from tsema.interventions import _InterventionPlan

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024")


def problem():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2021, 1), 4)
    support = ts.PeriodIndex(index.calendar, index.first.shift(-3), 10)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo", domain=(0, 20))),
        (ts.Equation("y", ts.parse_expression("x+lag(y,1)")),),
        parameters=(ts.Parameter("a", 0.4), ts.Parameter("b", 0.1)),
    )
    return ts.prepare(
        model,
        {
            "y": ts.Series(np.arange(10.0), index=support, metadata={"unit": "EUR"}),
            "x": ts.Series(np.arange(10.0) + 1, index=support),
        },
        index=index,
    )


@pytest.mark.parametrize(
    "source",
    [
        "1",
        "true",
        "x",
        "-x",
        "+y",
        "not (x>y)",
        "x+y*2-y/3",
        "x**a",
        "(-2)**2",
        "exp(y/10)+log(x)+sqrt(x)+abs(-y)",
        "x<y",
        "x<=y",
        "x>y",
        "x>=y",
        "x==y",
        "x!=y",
        "true and x>y",
        "false or x>y",
        "false and log(-1)>0",
        "true or log(-1)>0",
        "lag(y+x,1)+lead(y,1)",
        "window_sum(y,-1,1)",
        "window_mean(x,-1,1)",
        "window_sum(y,0,0)",
        "poly_lag(x,3,a,b)",
    ],
)
def test_plan_matches_interpreter_at_every_period(source):
    p = problem()
    expression = ts.parse_expression(source)
    plan = _plans((expression,))[id(expression)]
    context = _Workspace(p, np.array([1.0, 2.0, 3.0, 4.0]))
    for period in p.index:
        assert plan(context, period, 0) == _run(expression, context, period)


@pytest.mark.parametrize(
    "source, error",
    [
        ("1/0", ts.DomainError),
        ("(-2)**0.5", ts.DomainError),
        ("exp(1000)", ts.DomainError),
        ("1e308*1e308", ts.DomainError),
        ("sqrt(-1)", ts.DomainError),
        ("log(0)", ts.DomainError),
        ("window_sum(1e308,0,2)", ts.DomainError),
        ("window_mean(1e308,0,2)", None),
        ("lag(x,20)", ts.BoundaryError),
        ("missing", ts.ModelValidationError),
    ],
)
def test_plan_preserves_errors_and_stable_window_summation(source, error):
    p = problem()
    expression = ts.parse_expression(source)
    plan = _plans((expression,))[id(expression)]
    context = _Workspace(p, np.ones(4))
    if error is None:
        assert plan(context, p.index.first, 0) == _run(
            expression, context, p.index.first
        )
    else:
        for run in (
            lambda: plan(context, p.index.first, 0),
            lambda: _run(expression, context, p.index.first),
        ):
            with pytest.raises(error):
                run()


def test_plan_is_structural_and_reads_current_candidates_and_parameters():
    p = problem()
    expression = ts.parse_expression("y+a*x")
    plan = _plans((expression,))[id(expression)]
    point = np.ones(4)
    context = _Workspace(p, point)
    first = plan(context, p.index.first, 0)
    point[0] = 7
    assert plan(context, p.index.first, 0) == first + 6
    changed = replace(p, parameters={"a": 2.0, "b": 0.1})
    assert changed._structure.scalar_plans is p._structure.scalar_plans
    assert plan(_Workspace(changed, point), p.index.first, 0) == 15
    changed_model = replace(p, model=replace(p.model))
    assert changed_model._structure.scalar_plans is not p._structure.scalar_plans


def test_interventions_preserve_support_metadata_and_independent_candidates():
    p = problem()
    coordinates = (
        ts.Control("x", p.index.last),
        ts.Control("y", p.index.first, role="adjustment"),
        ts.Control("x", p.index.first),
    )
    plan = _InterventionPlan.bind(p, coordinates)
    first = plan.apply(np.array([18.0, 3.0, 17.0]))
    second = plan.apply(np.array([12.0, 4.0, 11.0]))
    assert first.data["x"].index == p.data["x"].index
    assert first.data["x"].at(p.index.first) == 17
    assert second.data["x"].at(p.index.first) == 11
    assert p.data["x"].at(p.index.first) == 4
    assert first.data["y"] is p.data["y"]
    np.testing.assert_array_equal(first.adjustments["y"].values, [3, 0, 0, 0])
    np.testing.assert_array_equal(second.adjustments["y"].values, [4, 0, 0, 0])
    assert first._structure.scalar_plans is p._structure.scalar_plans
    with pytest.raises(ts.DomainError):
        plan.apply(np.array([21.0, 0.0, 1.0]))
    with pytest.raises(ts.DomainError):
        plan.apply(np.array([1.0, np.nan, 1.0]))
    with pytest.raises(ts.ModelValidationError):
        plan.apply(np.ones(2))


def test_scalar_instruments_are_expanded_only_on_the_simulation_horizon():
    p = replace(problem(), data={"x": 4.0, "y": problem().data["y"]})
    instrument = ts.Control("x", p.index.at(2))
    plan = _InterventionPlan.bind(p, (instrument,))
    changed = plan.apply(np.array([8.0]))
    np.testing.assert_array_equal(changed.data["x"].values, [4, 4, 8, 4])
    assert changed.data["x"].index == p.index
    with pytest.raises(ts.ModelValidationError):
        _InterventionPlan.bind(p, (instrument, instrument))


@pytest.mark.parametrize("length", [1, 3, 9])
@pytest.mark.parametrize("method", ["least_squares", "simultaneous"])
def test_target_methods_recover_manufactured_nonlinear_instruments(length, method):
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2021, 1), length)
    model = ts.ModelSpec(
        (
            ts.Variable("y", "endo"),
            ts.Variable("x", "exo", domain=(0.1, 10)),
        ),
        (ts.Equation("y", ts.parse_expression("log(x)")),),
    )
    p = ts.prepare(model, {"x": 1.0}, index=index)
    expected = np.linspace(1.5, 2.5, length)
    result = ts.target(
        p,
        outputs=[ts.Output("y", period) for period in index],
        controls=[ts.Control("x", period) for period in index],
        desired=np.log(expected),
        method=method,
    )
    assert result.success and result.identification_rank == length
    np.testing.assert_allclose(result.values, expected, rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(
        result.trajectory.trajectory["y"].values, np.log(expected), atol=2e-8
    )


def test_interventions_keep_metadata_and_partial_observed_support():
    p = problem()
    short = ts.Series(
        [2.0, 3.0],
        index=ts.PeriodIndex(p.index.calendar, p.index.first, 2),
        metadata={"unit": "rate"},
    )
    p = replace(p, data={**p.data, "x": short})
    plan = _InterventionPlan.bind(p, (ts.Control("x", p.index.first),))
    changed = plan.apply(np.array([9.0]))
    assert changed.data["x"].metadata == short.metadata
    np.testing.assert_array_equal(changed.data["x"].values, [9, 3])
    assert changed.data["x"].index == short.index
