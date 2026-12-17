"""Original analytical A05–A08 systems, boundaries and numerical failure checks."""

import numpy as np
import pytest

from tsema import (
    Branch,
    Calendar,
    Equation,
    ModelSpec,
    PeriodIndex,
    Series,
    Variable,
    parse_expression,
)
from tsema.errors import (
    BoundaryError,
    ConvergenceError,
    InvalidIndex,
    ModelValidationError,
)
from tsema.simulation import (
    ErrorState,
    SolverOptions,
    prepare,
    solve,
    tracking_adjustments,
)

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024", "PM-025", "PM-026")


def system(expressions):
    """Original expression map; infer only the declared exogenous names x,w,u."""
    endogenous = tuple(expressions)
    exogenous = [
        name
        for name in ("x", "w", "u")
        if any(name in text for text in expressions.values()) and name not in endogenous
    ]
    return ModelSpec(
        tuple(Variable(n, "endo") for n in endogenous)
        + tuple(Variable(n, "exo") for n in exogenous),
        tuple(Equation(n, parse_expression(e)) for n, e in expressions.items()),
    )


@pytest.mark.parametrize("method", ["newton", "gauss_seidel"])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_simultaneous_analytic_solution_and_tracking(method, backend):
    index = PeriodIndex(Calendar.fixed(1), start=(2001, 1), length=1)
    model = system({"y": "0.3*z+x", "z": "0.2*y+w"})
    problem = prepare(model, {"x": 2.0, "w": 1.0}, index=index)
    result = solve(problem, solver=SolverOptions(method=method, linear_solver=backend))
    assert result.trajectory["y"].values[0] == pytest.approx(115 / 47, abs=1e-8)
    assert result.trajectory["z"].values[0] == pytest.approx(70 / 47, abs=1e-8)
    assert np.max(abs(result.residuals)) < 2e-8
    path = {"y": Series([4], index=index), "z": Series([3], index=index)}
    adjustments = tracking_adjustments(problem, path)
    reproduced = solve(
        prepare(model, problem.data, index=index, adjustments=adjustments)
    )
    np.testing.assert_allclose(reproduced.trajectory["y"].values, [4])


def test_dynamic_static_and_forecast_disturbances():
    all_index = PeriodIndex(Calendar.fixed(1), start=(2000, 1), length=3)
    index = PeriodIndex(all_index.calendar, start=(2001, 1), length=2)
    data = {
        "y": Series([5, 7, 100], index=all_index),
        "x": Series([0, 2, 3], index=all_index),
    }
    model = system({"y": "0.4*lag(y,1)+x"})
    np.testing.assert_allclose(
        solve(prepare(model, data, index=index)).trajectory["y"].values, [4, 4.6]
    )
    np.testing.assert_allclose(
        solve(prepare(model, data, index=index, mode="static")).trajectory["y"].values,
        [4, 5.8],
    )
    zero = system({"y": "x"})
    state = ErrorState(
        (0.4,),
        Series([2], index=PeriodIndex(all_index.calendar, start=(2000, 1), length=1)),
    )
    forecast = solve(
        prepare(
            zero, {"x": 0.0}, index=index, mode="forecast", error_state={"y": state}
        )
    )
    np.testing.assert_allclose(forecast.trajectory["y"].values, [0.8, 0.32])


def test_leads_require_explicit_terminal_boundary():
    index = PeriodIndex(Calendar.fixed(1), start=(2001, 1), length=2)
    terminal = PeriodIndex(index.calendar, start=(2003, 1), length=1)
    model = system({"y": "0.25*lead(y,1)+u"})
    problem = prepare(
        model,
        {"y": Series([8], index=terminal), "u": Series([2, 3], index=index)},
        index=index,
    )
    result = solve(problem, solver=SolverOptions(linear_solver="sparse"))
    np.testing.assert_allclose(result.trajectory["y"].values, [3.25, 5])
    with pytest.raises(ModelValidationError):
        prepare(model, problem.data, index=index, mode="static")
    with pytest.raises((BoundaryError, InvalidIndex, ModelValidationError)):
        solve(prepare(model, {"u": 1.0}, index=index))


def test_conditional_observed_fallback_and_partial_exogenization():
    index = PeriodIndex(Calendar.fixed(1), start=(2001, 1), length=2)
    eq = Equation(
        "y",
        branches=(Branch(parse_expression("x>0"), parse_expression("2*x")),),
        fallback="observed",
    )
    model = ModelSpec((Variable("y", "endo"), Variable("x", "exo")), (eq,))
    result = solve(
        prepare(
            model,
            {"x": Series([2, -1], index=index), "y": Series([10, 7], index=index)},
            index=index,
        )
    )
    np.testing.assert_allclose(result.trajectory["y"].values, [4, 7])
    partial = Series([9], index=PeriodIndex(index.calendar, start=(2001, 1), length=1))
    result = solve(
        prepare(
            system({"y": "2*x"}), {"x": 2.0}, index=index, exogenized={"y": partial}
        )
    )
    np.testing.assert_allclose(result.trajectory["y"].values, [9, 4])


def test_stagnation_is_not_success_and_failure_return_is_explicit():
    index = PeriodIndex(Calendar.fixed(1), start=(2001, 1), length=1)
    problem = prepare(system({"y": "y+1"}), {}, index=index)
    with pytest.raises(ConvergenceError):
        solve(problem)
    assert not solve(problem, failure="return").success


@pytest.mark.parametrize("method", ["newton", "gauss_seidel"])
def test_transformed_adjustments_reconstruct_in_transformed_units(method):
    index = PeriodIndex(Calendar.fixed(1), start=(2015, 1), length=1)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("x"), transform="log"),),
    )
    problem = prepare(model, {"x": 2.0}, index=index)
    observed = {"y": Series([np.exp(3)], index=index)}
    adjustment = tracking_adjustments(problem, observed)
    np.testing.assert_allclose(adjustment["y"].values, [1])
    result = solve(
        prepare(model, problem.data, index=index, adjustments=adjustment),
        solver=SolverOptions(method=method),
    )
    np.testing.assert_allclose(result.trajectory["y"].values, [np.exp(3)], rtol=1e-8)


def test_sparse_horizon_manufactured_solution_and_dense_memory_guard():
    index = PeriodIndex(Calendar.fixed(4), start=(2010, 1), length=15)
    model = system({"y": "0.2*lead(y,1)+x"})
    solution = np.linspace(1, 4, 16)
    terminal = Series(
        [solution[-1]],
        index=PeriodIndex(index.calendar, start=index.last.shift(1).label, length=1),
    )
    problem = prepare(
        model,
        {"y": terminal, "x": Series(solution[:-1] - 0.2 * solution[1:], index=index)},
        index=index,
    )
    result = solve(problem, solver=SolverOptions(linear_solver="sparse"))
    np.testing.assert_allclose(result.trajectory["y"].values, solution[:-1], atol=1e-8)
    with pytest.raises(ModelValidationError, match="memory"):
        solve(
            problem, solver=SolverOptions(linear_solver="dense", memory_budget_bytes=1)
        )


def test_nonlinear_newton_solution_has_full_residual_acceptance_and_counters():
    index = PeriodIndex(Calendar.fixed(1), start=(2015, 1), length=1)
    problem = prepare(system({"y": "0.5*(y+4/y)"}), {}, index=index)
    result = solve(problem, initial={"y": 1.0})
    assert result.trajectory["y"].values[0] == pytest.approx(2, abs=1e-8)
    assert np.max(abs(result.residuals)) < 2e-8
    assert (
        result.diagnostics["factorizations"]
        == result.diagnostics["jacobian_evaluations"]
    )
    assert result.diagnostics["residual_evaluations"] > 0
    assert (
        result.diagnostics["equation_evaluations"]
        >= result.diagnostics["residual_evaluations"]
    )
    with pytest.raises(TypeError):
        result.diagnostics["factorizations"] = 0
