"""Original recurrences, polynomial derivatives and one-sided response oracles."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema._jacobian import _jacobian, _JacobianLookup
from tsema._simulation_evaluation import _system

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024", "PM-029", "PM-030")


def fixture(source="0.2*lag(y,1)+a*x+b*lead(x,1)", *, length=5, parameters=None, x=2.0):
    index = ts.PeriodIndex(ts.Calendar.daily(), (2021, 365), length)
    support = ts.PeriodIndex(index.calendar, index.first.shift(-4), length + 8)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (ts.Equation("y", ts.parse_expression(source)),),
        parameters=(ts.Parameter("a", 0.7), ts.Parameter("b", 0.2))
        if parameters is None
        else parameters,
    )
    data = {
        "y": ts.Series(np.ones(len(support)), index=support),
        "x": ts.Series(np.arange(len(support)) / 10 + x, index=support),
    }
    return ts.prepare(model, data, index=index)


def analytic():
    return ts.SolverOptions(jacobian="analytic", input_derivatives="analytic")


def test_instrument_derivatives_follow_labelled_periods_and_recurrence():
    p = fixture()
    instruments = [
        ts.Control("x", p.index.at(1)),
        ts.Control("y", p.index.at(2), role="adjustment"),
        ts.Control("x", p.index.last),
    ]
    result = ts.differentiate(
        p,
        outputs=[ts.Output("y", t) for t in p.index],
        controls=instruments,
        solver=analytic(),
    )
    expected = np.zeros((len(p.index), len(instruments)))
    for j, instrument in enumerate(instruments):
        when = p.index.position(instrument.period)
        previous = 0.0
        for t in range(len(p.index)):
            impulse = (
                float(t == when)
                if instrument.role == "adjustment"
                else 0.7 * float(t == when) + 0.2 * float(t + 1 == when)
            )
            previous = 0.2 * previous + impulse
            expected[t, j] = previous
    np.testing.assert_allclose(result.values, expected, rtol=1e-13, atol=1e-13)
    assert result.solver.input_derivatives == "analytic"
    numerical = ts.differentiate(
        p, outputs=result.outputs, controls=instruments, method="central"
    )
    np.testing.assert_allclose(result.values, numerical.values, rtol=1e-8, atol=1e-8)


def test_global_parameter_derivatives_include_terminal_data_and_scalar_offsets():
    p = fixture("0.2*lag(y,1)+lag(a,10)*x+b*lead(x,1)")
    result = ts.differentiate_parameters(
        p,
        parameters=["a", "b"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=analytic(),
    )
    expected = []
    last = np.zeros(2)
    for t in p.index:
        last = 0.2 * last + np.array([p.data["x"].at(t), p.data["x"].at(t.shift(1))])
        expected.append(last)
    np.testing.assert_allclose(result.values, expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize(
    "source",
    [
        "poly_lag(a*x,3,a,b)",
        "lag(poly_lag(a*x,3,a,b),1)",
        "window_sum(poly_lag(a*x,3,a,b),-1,1)",
    ],
)
def test_polynomial_basis_and_operand_parameter_derivatives_are_both_included(source):
    p = fixture(source)
    offsets = (
        [-1]
        if source.startswith("lag")
        else [-1, 0, 1]
        if source.startswith("window")
        else [0]
    )
    expected = []
    for t in p.index:
        value = np.zeros(2)
        for shift in offsets:
            for lag in range(3):
                x = p.data["x"].at(t.shift(shift - lag))
                value += np.array([2 * 0.7 + 0.2 * lag / 2, 0.7 * lag / 2]) * x
        expected.append(value)
    result = ts.differentiate_parameters(
        p,
        parameters=["a", "b"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=analytic(),
    )
    np.testing.assert_allclose(result.values, expected, atol=2e-13, rtol=2e-14)
    check = ts.differentiate_parameters(
        p, parameters=["a", "b"], outputs=result.outputs, method="central"
    )
    np.testing.assert_allclose(result.values, check.values, rtol=2e-8, atol=2e-8)


@pytest.mark.parametrize(
    "transform,expected",
    [
        ("identity", lambda a, x: x),
        ("log", lambda a, x: x * np.exp(a * x)),
        ("exp", lambda a, x: np.ones_like(x) / a),
    ],
)
def test_input_partials_do_not_include_lhs_state_derivatives_twice(transform, expected):
    p = fixture("a*x", length=2)
    p = replace(
        p,
        model=replace(
            p.model, equations=(replace(p.model.equations[0], transform=transform),)
        ),
    )
    result = ts.differentiate_parameters(
        p,
        parameters=["a"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=analytic(),
    )
    x = np.array([p.data["x"].at(t) for t in p.index])
    np.testing.assert_allclose(
        result.values[:, 0], expected(0.7, x), rtol=1e-12, atol=1e-12
    )


def test_input_regularity_checks_only_selected_coordinates_not_fixed_history():
    p = fixture("x", length=2)
    condition = ts.parse_expression("lag(x,1)>=0")
    model = replace(
        p.model,
        equations=(
            ts.Equation(
                "y",
                branches=(ts.Branch(condition, ts.parse_expression("x")),),
                fallback="observed",
            ),
        ),
    )
    data = {
        **p.data,
        "x": ts.Series(np.zeros(len(p.data["x"])), index=p.data["x"].index),
    }
    p = replace(p, model=model, data=data)
    result = ts.differentiate(
        p,
        outputs=[ts.Output("y", p.index.first)],
        controls=[ts.Control("x", p.index.last)],
        solver=analytic(),
    )
    assert result.values[0, 0] == 0.0
    with pytest.raises(ts.DomainError, match="not certified"):
        ts.differentiate(
            p,
            outputs=result.outputs,
            controls=[ts.Control("x", p.index.first)],
            solver=analytic(),
        )


def test_analytic_partials_respect_fixed_and_observed_fallback_rows():
    p = fixture("a*x", length=2)
    p = replace(
        p,
        exogenized={
            "y": ts.Series(
                [3.0], index=ts.PeriodIndex(p.index.calendar, p.index.first, 1)
            )
        },
    )
    result = ts.differentiate_parameters(
        p,
        parameters=["a"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=analytic(),
    )
    assert result.values[0, 0] == 0.0
    assert result.values[1, 0] == pytest.approx(p.data["x"].at(p.index.last))
    p = replace(
        p,
        model=replace(
            p.model,
            equations=(
                ts.Equation(
                    "y",
                    branches=(
                        ts.Branch(
                            ts.parse_expression("x<0"), ts.parse_expression("log(-x)")
                        ),
                    ),
                    fallback="observed",
                ),
            ),
        ),
        exogenized={},
    )
    result = ts.differentiate_parameters(
        p,
        parameters=["a"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=analytic(),
    )
    np.testing.assert_array_equal(result.values, np.zeros((2, 1)))


def test_sparse_lookup_is_bounded_and_never_caches_numeric_derivatives():
    p = fixture("y**2+a*x", length=17)
    point = np.linspace(1.0, 2.0, len(p.index))
    lookup = _JacobianLookup(p, 8 * len(point))
    first = _jacobian(
        p, point, _system(p, point)[0], True, method="analytic", lookup=lookup
    )
    second = _jacobian(
        p,
        point + 0.2,
        _system(p, point + 0.2)[0],
        True,
        method="analytic",
        lookup=lookup,
    )
    np.testing.assert_allclose((second - first).diagonal(), -0.4, atol=1e-14)
    assert 0 < lookup.bytes <= lookup.budget
    for _, entry in lookup.cache.values():
        with pytest.raises(ValueError):
            entry.setflags(write=True)
    zero = _JacobianLookup(p, 0)
    checked = _jacobian(
        p, point, _system(p, point)[0], True, method="analytic", lookup=zero
    )
    np.testing.assert_array_equal(checked.data, first.data)
    assert zero.bytes == 0
    changed = replace(p, model=replace(p.model))
    with pytest.raises(ts.ModelValidationError, match="different structure"):
        _jacobian(
            changed,
            point,
            _system(changed, point)[0],
            True,
            method="analytic",
            lookup=lookup,
        )


def piecewise(*, parameter=False, discontinuous=False):
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 4), 1)
    source = "a" if parameter else "x"
    params = (ts.Parameter("a", 0.0),) if parameter else ()
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(
                        ts.parse_expression(f"{source}>=0"),
                        ts.parse_expression("1" if discontinuous else source),
                    ),
                    ts.Branch(
                        ts.parse_expression(f"{source}<0"),
                        ts.parse_expression("0" if discontinuous else f"-{source}"),
                    ),
                ),
            ),
        ),
        parameters=params,
    )
    return ts.prepare(model, {"x": 0.0}, index=index)


@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("direction", [-2.0, 1.0])
def test_directional_responses_at_a_kink_are_not_ordinary_columns(parameter, direction):
    p = piecewise(parameter=parameter)
    coordinates = (
        {"parameters": ["a"]}
        if parameter
        else {"controls": [ts.Control("x", p.index.first)]}
    )
    result = ts.directional_response(
        p, outputs=[ts.Output("y", p.index.first)], direction=[direction], **coordinates
    )
    assert result.success and len(result.steps) == 3
    assert result.values[0] == pytest.approx(abs(direction), abs=1e-12)
    assert result.regime_changed == (direction < 0)
    np.testing.assert_allclose(result.actual_direction, [direction], rtol=1e-12)
    for array in [
        result.values,
        result.estimates,
        result.steps,
        result.direction,
        result.error,
    ]:
        with pytest.raises(ValueError):
            array.setflags(write=True)
    assert p.parameters.get("a", 0.0) == 0.0


@pytest.mark.parametrize("source", ["sqrt(x)", None])
def test_diverging_quotients_and_discontinuous_jumps_do_not_converge(source):
    p = fixture(source, length=1) if source else piecewise(discontinuous=True)
    p = replace(p, data={**p.data, "x": 0.0})
    settings = dict(
        outputs=[ts.Output("y", p.index.first)],
        controls=[ts.Control("x", p.index.first)],
        direction=[1.0] if source else [-1.0],
        max_refinements=5,
    )
    result = ts.directional_response(p, **settings, failure="return")
    assert not result.success and result.error[0] > 1
    with pytest.raises(ts.ConvergenceError, match="stabilize"):
        ts.directional_response(p, **settings)


def test_combined_parameter_direction_preserves_equalities_and_has_known_response():
    p = fixture(
        "a*x+b", parameters=(ts.Parameter("a", 0.25), ts.Parameter("b", 0.75)), length=1
    )
    p = replace(
        p,
        model=replace(
            p.model,
            restrictions=(ts.LinearRestriction("sum", {"a": 1.0, "b": 1.0}, 1.0),),
        ),
    )
    result = ts.directional_response(
        p,
        outputs=[ts.Output("y", p.index.first)],
        parameters=["a", "b"],
        direction=[1.0, -1.0],
    )
    assert result.success
    assert result.values[0] == pytest.approx(
        p.data["x"].at(p.index.first) - 1, rel=1e-10
    )
    assert result.trajectory.parameters["a"] + result.trajectory.parameters[
        "b"
    ] == pytest.approx(1.0)
    with pytest.raises(ts.ModelValidationError, match="tangent"):
        ts.directional_response(
            p, outputs=result.outputs, parameters=["a", "b"], direction=[1.0, 0.0]
        )
    with pytest.raises(ts.ModelValidationError, match="reparameterization"):
        ts.differentiate_parameters(
            p, outputs=result.outputs, parameters=["a", "b"], solver=analytic()
        )


def test_explicit_initial_guesses_do_not_replace_data_or_warm_start_other_candidates():
    p = fixture("x+0.2*abs(y)", length=1)
    p = replace(p, data={**p.data, "y": 0.0, "x": 1.0})
    common = dict(
        controls=[ts.Control("x", p.index.first)],
        bounds=([0.0], [4.0]),
        objective=ts.parse_expression("y"),
        solver=analytic(),
    )
    failed = ts.search_policy(p, candidates=[[1.0], [2.0], [3.0]], **common)
    assert not failed.success and failed.failed_candidates == 3
    for candidates in [[[1.0], [2.0], [3.0]], [[3.0], [2.0], [1.0]]]:
        result = ts.search_policy(
            p, candidates=candidates, initial={"y": 1.0}, **common
        )
        assert result.success and result.objective == pytest.approx(3.75)
    assert p.data["y"] == 0.0
    draws = np.array([[[0.0]], [[1.0]], [[2.0]]])
    result = ts.run_experiment(
        p,
        shocks=ts.ShockSpec(("x",), "exo"),
        samples=3,
        draws=draws,
        solver=analytic(),
        initial={"y": 1.0},
        retain=True,
    )
    assert result.successful == 3
    np.testing.assert_allclose(
        [v["y"].values[0] for v in result.trajectories], [1.25, 2.5, 3.75], atol=1e-9
    )
    with pytest.raises(ts.ModelValidationError, match="scalar"):
        ts.run_experiment(
            p,
            shocks=ts.ShockSpec(("x",), "exo"),
            samples=3,
            draws=draws,
            initial={"y": 1.0},
            execution="batch",
        )


def test_fully_analytic_responses_need_no_numerical_parameter_probes():
    p = fixture("a", length=1)
    result = ts.differentiate_parameters(
        p,
        outputs=[ts.Output("y", p.index.first)],
        parameters=["a", "b"],
        solver=analytic(),
        max_evaluations=3,
    )
    np.testing.assert_array_equal(result.values, [[1.0, 0.0]])
    np.testing.assert_array_equal(result.steps, [0.0, 0.0])
    with pytest.raises(ts.ModelValidationError, match="explicit steps"):
        ts.differentiate_parameters(
            p, outputs=result.outputs, parameters=["a"], steps=[1e-4], solver=analytic()
        )


def test_analytic_input_checks_do_not_extrapolate_to_an_unrelated_regime():
    p = piecewise()
    p = replace(p, data={"x": 1e-10})
    response = ts.differentiate(
        p,
        outputs=[ts.Output("y", p.index.first)],
        controls=[ts.Control("x", p.index.first)],
        solver=analytic(),
    )
    assert response.values[0, 0] == 1.0


def test_ordinary_analytic_response_rejects_an_active_state_domain_endpoint():
    p = fixture("a*x", length=1)
    p = replace(
        p,
        parameters={"a": 0.0, "b": 0.2},
        model=replace(
            p.model,
            variables=(
                replace(p.model.variables[0], domain=(0.0, 10.0)),
                p.model.variables[1],
            ),
        ),
    )
    with pytest.raises(ts.DomainError, match="state domain boundary"):
        ts.differentiate_parameters(
            p,
            outputs=[ts.Output("y", p.index.first)],
            parameters=["a"],
            solver=analytic(),
        )
    one_side = ts.directional_response(
        p, outputs=[ts.Output("y", p.index.first)], parameters=["a"], direction=[1.0]
    )
    assert one_side.success


def test_parameter_endpoints_are_directional_but_nearby_interior_points_are_regular():
    p = fixture(
        "a*x", length=1, parameters=(ts.Parameter("a", 1e-12, bounds=(0.0, 1.0)),)
    )
    result = ts.differentiate_parameters(
        p, outputs=[ts.Output("y", p.index.first)], parameters=["a"], solver=analytic()
    )
    assert result.values[0, 0] == pytest.approx(p.data["x"].at(p.index.first))
    endpoint = replace(p, parameters={"a": 0.0})
    with pytest.raises(ts.ModelValidationError, match="interior"):
        ts.differentiate_parameters(
            endpoint, outputs=result.outputs, parameters=["a"], solver=analytic()
        )
    result = ts.directional_response(
        endpoint, outputs=result.outputs, parameters=["a"], direction=[1.0]
    )
    assert result.success


@pytest.mark.parametrize(
    "settings",
    [
        {"step": 0.0},
        {"step": True},
        {"step": float("inf")},
        {"step": 10**1000},
        {"atol": -1.0},
        {"rtol": "small"},
        {"direction_rtol": float("nan")},
        {"max_refinements": 1},
        {"max_refinements": True},
        {"failure": "ignore"},
        {"direction": [0.0]},
        {"direction": [1.0, 2.0]},
        {"direction": [float("nan")]},
    ],
)
def test_invalid_directional_settings_are_diagnostic(settings):
    p = piecewise()
    options = {
        "outputs": [ts.Output("y", p.index.first)],
        "controls": [ts.Control("x", p.index.first)],
        "direction": [1.0],
        **settings,
    }
    with pytest.raises((ts.ModelValidationError, ts.DomainError)):
        ts.directional_response(p, **options)


def test_directional_coordinate_family_and_history_budget_are_explicit():
    p = piecewise()
    out = [ts.Output("y", p.index.first)]
    with pytest.raises(ts.ModelValidationError, match="exactly one"):
        ts.directional_response(p, outputs=out, direction=[1.0])
    with pytest.raises(ts.ModelValidationError, match="exactly one"):
        ts.directional_response(
            p, outputs=out, direction=[1.0], controls=[], parameters=[]
        )
    with pytest.raises(ts.ResourceLimitError, match="history"):
        ts.directional_response(
            p,
            outputs=out,
            direction=[1.0],
            controls=[ts.Control("x", p.index.first)],
            solver=ts.SolverOptions(memory_budget_bytes=10),
        )
    with pytest.raises(ts.ModelValidationError, match="resolve"):
        ts.directional_response(
            replace(p, data={"x": 1e15}),
            outputs=out,
            direction=[1.0],
            controls=[ts.Control("x", p.index.first)],
            step=1e-4,
        )


def test_domain_invalid_direction_is_not_reversed_or_repaired():
    p = fixture("sqrt(x)", length=1)
    p = replace(p, data={**p.data, "x": 0.0})
    with pytest.raises(ts.DomainError):
        ts.directional_response(
            p,
            outputs=[ts.Output("y", p.index.first)],
            controls=[ts.Control("x", p.index.first)],
            direction=[-1.0],
        )


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_input_derivative_policy_round_trips_in_model_files(tmp_path, layout):
    p = fixture("a*x", length=2)
    model = ts.Model(p.model, ts.Dataset(p.data), analytic())
    path = tmp_path / "model.toml"
    model.to_file(path, layout=layout)
    loaded = ts.Model.from_file(path)
    assert loaded.solver.input_derivatives == "analytic"
    response = ts.differentiate_parameters(
        loaded.prepare(index=p.index),
        parameters=["a"],
        outputs=[ts.Output("y", t) for t in p.index],
        solver=loaded.solver,
    )
    np.testing.assert_allclose(
        response.values[:, 0], [p.data["x"].at(t) for t in p.index]
    )


@pytest.mark.parametrize("policy", ["auto", False, ["analytic"]])
def test_input_derivative_policy_has_no_ambiguous_aliases(policy):
    with pytest.raises(ts.ModelValidationError, match="input_derivatives"):
        ts.SolverOptions(input_derivatives=policy)
