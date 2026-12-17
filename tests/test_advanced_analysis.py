"""Original analytical A06/A09–A11 and explicit independent shock matrices."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Calendar,
    Control,
    Equation,
    ModelSpec,
    Output,
    PathConstraint,
    PeriodIndex,
    Scenario,
    Series,
    ShockSpec,
    Update,
    Variable,
    differentiate,
    parse_expression,
    prepare,
    run_experiment,
    search_policy,
    solve_scenarios,
    target,
)
from tsema.errors import ConvergenceError, IdentificationError, ModelValidationError

pytestmark = pytest.mark.requirement(
    "PM-027", "PM-028", "PM-029", "PM-030", "PM-031", "PM-032"
)


def linear_problem(expression="1.5*x+2"):
    """Original one-period response used for inverse and stochastic oracles."""
    index = PeriodIndex(Calendar.fixed(1), start=(2014, 1), length=1)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression(expression)),),
    )
    problem = prepare(model, {"x": Series([1], index=index)}, index=index)
    return problem, index.first


def test_scenarios_are_independent_labelled_solves():
    problem, period = linear_problem()
    scenarios = {
        str(x): Scenario((Update("x", period, period, values=x),)) for x in (2, 4)
    }
    result = solve_scenarios(problem, scenarios)
    assert result["2"].trajectory["y"].at(period) == pytest.approx(5)
    assert result["4"].trajectory["y"].at(period) == pytest.approx(8)
    assert problem.data["x"].at(period) == 1


def test_exact_explicit_shock_summary_and_equation_role():
    problem, period = linear_problem("5+2*x")
    problem = replace(problem, data={"x": 0.0})
    draws = np.array([-2, -1, 0, 1, 2.0]).reshape(5, 1, 1)
    result = run_experiment(
        problem,
        shocks=ShockSpec(("x",), "exo"),
        samples=5,
        draws=draws,
        retain=True,
    )
    np.testing.assert_allclose(result.mean, [5])
    np.testing.assert_allclose(result.covariance, [[10]])
    assert result.baseline.trajectory["y"].at(period) == pytest.approx(5)
    assert result.successful == 5 and not result.failures
    adjustment = run_experiment(
        problem,
        shocks=ShockSpec(("y",), "adjustment"),
        samples=1,
        draws=np.ones((1, 1, 1)),
    )
    assert adjustment.mean[0] == pytest.approx(6)
    assert np.isnan(adjustment.covariance[0, 0])


def test_generated_shocks_are_reproducible_and_have_analytical_moments():
    problem, _ = linear_problem("5+2*x")
    problem = replace(problem, data={"x": 0.0})

    def experiment():
        return run_experiment(
            problem,
            shocks=ShockSpec(("x",), "exo"),
            samples=500,
            rng=np.random.default_rng(82134),
            covariance=[[1.0]],
        )

    first, second = experiment(), experiment()
    np.testing.assert_array_equal(first.mean, second.mean)
    # E[y]=5, Var[y]=4; finite-sample checks within six approximate standard errors.
    assert abs(first.mean[0] - 5) < 6 * np.sqrt(4 / 500)
    assert abs(first.covariance[0, 0] - 4) < 6 * 4 * np.sqrt(2 / 499)
    with pytest.raises(ModelValidationError):
        run_experiment(
            problem,
            shocks=ShockSpec(("x",), "exo"),
            samples=2,
            rng=np.random.default_rng(1),
            covariance=[[-1.0]],
        )
    with pytest.raises(ModelValidationError):
        run_experiment(
            problem,
            shocks=ShockSpec(("x",), "exo"),
            samples=2,
            draws=np.zeros((2, 1, 1)),
            memory_budget_bytes=1,
        )


def test_collected_failures_are_not_zeros_or_silent_discarding():
    problem, _ = linear_problem("sqrt(x)")
    result = run_experiment(
        problem,
        shocks=ShockSpec(("x",), "exo"),
        samples=2,
        draws=np.array([0, -2.0]).reshape(2, 1, 1),
        failure="collect",
    )
    assert result.successful == 1 and set(result.failures) == {1}
    assert result.mean[0] == pytest.approx(1)
    assert np.isnan(result.covariance[0, 0])


def test_sensitivity_and_target_match_exact_analytic_solution():
    problem, period = linear_problem()
    instrument = Control("x", period)
    output = Output("y", period)
    result = differentiate(problem, outputs=[output], controls=[instrument])
    np.testing.assert_allclose(result.values, [[1.5]], rtol=1e-6)
    achieved = target(problem, outputs=[output], desired=[11], controls=[instrument])
    assert achieved.success
    assert achieved.values[0] == pytest.approx(6, abs=1e-7)
    with pytest.raises(ConvergenceError):
        target(
            problem,
            outputs=[output],
            desired=[11],
            controls=[instrument],
            bounds=([0], [2]),
        )
    failed = target(
        problem,
        outputs=[output],
        desired=[11],
        controls=[instrument],
        bounds=([0], [2]),
        failure="return",
    )
    assert not failed.success


def test_simultaneous_response_matrix_matches_implicit_linear_inverse():
    problem, period = linear_problem()
    model = ModelSpec(
        (
            Variable("y", "endo"),
            Variable("z", "endo"),
            Variable("x", "exo"),
            Variable("w", "exo"),
        ),
        (
            Equation("y", parse_expression("0.3*z+x")),
            Equation("z", parse_expression("0.2*y+w")),
        ),
    )
    problem = prepare(model, {"x": 2.0, "w": 1.0}, index=problem.index)
    result = differentiate(
        problem,
        outputs=[Output(n, period) for n in ("y", "z")],
        controls=[Control(n, period) for n in ("x", "w")],
    )
    np.testing.assert_allclose(
        result.values, np.array([[50, 15], [10, 50]]) / 47, rtol=1e-6
    )


def test_sampled_and_local_policy_claims_and_constraints():
    problem, period = linear_problem("x")
    instrument = Control("x", period)
    objective = parse_expression("3*x-x**2")
    proposals = np.array([[0], [1], [1.5], [2], [4.0]])
    result = search_policy(
        problem,
        controls=[instrument],
        bounds=([0], [4]),
        objective=objective,
        candidates=proposals,
    )
    assert result.success and result.method == "sampled-best"
    assert result.values[0] == 1.5 and result.objective == pytest.approx(9 / 4)
    constrained = PathConstraint("cap", parse_expression("x-1"))
    result = search_policy(
        problem,
        controls=[instrument],
        bounds=([0], [4]),
        objective=objective,
        candidates=proposals,
        constraints=[constrained],
    )
    assert result.values[0] == 1
    impossible = PathConstraint("impossible", parse_expression("1"))
    result = search_policy(
        problem,
        controls=[instrument],
        bounds=([0], [4]),
        objective=objective,
        candidates=proposals,
        constraints=[impossible],
    )
    assert not result.success and result.trajectory is None
    result = search_policy(
        problem,
        controls=[instrument],
        bounds=([0], [4]),
        objective=objective,
        candidates=[[0.5], [3]],
        refine=True,
    )
    assert result.values[0] == pytest.approx(1.5, abs=2e-5)
    assert "local" in result.method


def test_regime_crossing_is_not_reported_as_an_ordinary_derivative():
    from tsema import Branch

    problem, period = linear_problem()
    eq = Equation(
        "y",
        branches=(
            Branch(parse_expression("x>0"), parse_expression("x")),
            Branch(parse_expression("x<=0"), parse_expression("-x")),
        ),
    )
    model = ModelSpec(problem.model.variables, (eq,))
    problem = prepare(model, {"x": 0.0}, index=problem.index)
    with pytest.raises(ModelValidationError, match="regime"):
        differentiate(
            problem,
            outputs=[Output("y", period)],
            controls=[Control("x", period)],
        )


def test_unidentified_target_and_reproducible_sampled_policy():
    problem, period = linear_problem("2")
    with pytest.raises(IdentificationError):
        target(
            problem,
            outputs=[Output("y", period)],
            desired=[3],
            controls=[Control("x", period)],
        )
    objective = parse_expression("3*x-x**2")

    def search():
        return search_policy(
            problem,
            controls=[Control("x", period)],
            bounds=([0], [4]),
            objective=objective,
            rng=np.random.default_rng(18123),
            samples=30,
        )

    first, second = search(), search()
    np.testing.assert_array_equal(first.values, second.values)
    assert first.objective <= 9 / 4 + 1e-12


def test_innovation_shocks_propagate_through_ar_state_unlike_adjustments():
    from tsema import ErrorState

    problem, _ = linear_problem("x")
    index = PeriodIndex(problem.index.calendar, start=(2014, 1), length=2)
    history = Series([0], index=PeriodIndex(index.calendar, start=(2013, 1), length=1))
    problem = prepare(
        problem.model,
        {"x": 0.0},
        index=index,
        mode="forecast",
        error_state={"y": ErrorState((0.5,), history)},
    )
    draws = np.array([1.0, 0.0]).reshape(1, 2, 1)
    innovation = run_experiment(
        problem, shocks=ShockSpec(("y",), "innovation"), samples=1, draws=draws
    )
    adjustment = run_experiment(
        problem, shocks=ShockSpec(("y",), "adjustment"), samples=1, draws=draws
    )
    np.testing.assert_allclose(innovation.mean, [1, 0.5])
    np.testing.assert_allclose(adjustment.mean, [1, 0])


def test_nonlinear_target_and_evaluation_budget():
    problem, period = linear_problem("x**2")
    result = target(
        problem,
        outputs=[Output("y", period)],
        desired=[9],
        controls=[Control("x", period)],
        bounds=([0.1], [5]),
    )
    assert result.values[0] == pytest.approx(3, abs=1e-7)
    with pytest.raises(ConvergenceError, match="budget"):
        target(
            problem,
            outputs=[Output("y", period)],
            desired=[9],
            controls=[Control("x", period)],
            max_evaluations=1,
        )
