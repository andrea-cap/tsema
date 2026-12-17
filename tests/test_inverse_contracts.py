"""Independent boundary, unit and equality-invariance inverse/AR oracles."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Calendar,
    Control,
    ConvergenceError,
    Equation,
    ErrorSpec,
    IdentificationError,
    ModelSpec,
    ModelValidationError,
    Output,
    PeriodIndex,
    SolverOptions,
    Variable,
    fit_linear,
    parse_expression,
    prepare,
    solve,
    target,
)
from tsema.linearization import EvaluationBudget, StateLinearization, state_vector

pytestmark = pytest.mark.requirement("PM-019", "PM-020", "PM-029", "PM-030", "PM-032")


def affine_problem(scale=1.0):
    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 1)
    model = ModelSpec(
        (
            Variable("y", "endo"),
            Variable("x", "exo", scale=scale, domain=(0, 10 * scale)),
        ),
        (Equation("y", parse_expression(f"2*x/{scale}")),),
    )
    return prepare(model, {"x": 0.0}, index=index)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e12])
def test_bounded_target_has_same_identified_solution_at_boundary_in_any_units(
    backend, scale
):
    problem = affine_problem(scale)
    period = problem.index.first
    result = target(
        problem,
        outputs=[Output("y", period)],
        desired=[4.0],
        controls=[Control("x", period, scale=scale)],
        bounds=([0.0], [10 * scale]),
        solver=SolverOptions(linear_solver=backend),
    )
    assert result.success and result.identification_rank == 1
    np.testing.assert_allclose(result.values / scale, [2.0], rtol=1e-8)
    np.testing.assert_allclose(result.achieved, [4.0], rtol=1e-8)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_implicit_response_solves_exact_two_equation_system_with_one_factor(backend):
    index = PeriodIndex(Calendar.fixed(1), (2031, 1), 1)
    model = ModelSpec(
        tuple(
            Variable(n, r)
            for n, r in [
                ("y", "endo"),
                ("z", "endo"),
                ("x", "exo"),
                ("w", "exo"),
            ]
        ),
        (
            Equation("y", parse_expression("0.3*z+x")),
            Equation("z", parse_expression("0.2*y+w")),
        ),
    )
    problem = prepare(model, {"x": 2.0, "w": 1.0}, index=index)
    options = SolverOptions(linear_solver=backend)
    root = solve(problem, solver=options)
    budget = EvaluationBudget(20)
    linear = StateLinearization.build(
        problem, state_vector(problem, root), options, budget
    )
    instruments = [Control(n, index.first) for n in ["x", "w"]]
    response = linear.responses(instruments, budget)
    np.testing.assert_allclose(response, np.array([[50, 15], [10, 50]]) / 47, rtol=1e-7)
    assert budget.used == 6  # residual + factor assembly + four fixed-state probes
    adjustment = linear.responses(
        [Control("y", index.first, role="adjustment")], budget
    )
    np.testing.assert_allclose(adjustment[:, 0], [50 / 47, 10 / 47], rtol=1e-7)
    assert budget.used == 6  # exact column needs no probe or new factor


def test_true_underidentification_unreachable_target_and_budget_remain_explicit():
    p = affine_problem()
    period = p.index.first
    args = dict(
        outputs=[Output("y", period)],
        desired=[4.0],
        controls=[Control("x", period)],
    )
    with pytest.raises(ConvergenceError, match="budget"):
        target(p, **args, max_evaluations=1)
    result = target(p, **args, bounds=([0.0], [1.0]), failure="return")
    assert not result.success and result.achieved[0] == pytest.approx(2.0, abs=1e-7)
    constant = replace(p.model, equations=(Equation("y", parse_expression("2")),))
    with pytest.raises(IdentificationError):
        target(prepare(constant, {"x": 0.0}, index=p.index), **args)


def test_coordinate_uniqueness_is_independent_of_the_instrument_scale():
    p = affine_problem()
    with pytest.raises(ModelValidationError, match="unique"):
        target(
            p,
            outputs=[Output("y", p.index.first)],
            desired=[4],
            controls=[
                Control("x", p.index.first, scale=1),
                Control("x", p.index.first, scale=2),
            ],
        )
    for scale in [0, -1, float("inf"), True]:
        with pytest.raises(ModelValidationError):
            Control("x", p.index.first, scale=scale)


@pytest.mark.parametrize("iv", [False, True])
def test_restricted_ar_is_invariant_under_additional_fixed_columns(iv):
    residual = np.array([1, 0.4, -0.2, 0.3, 0.1, -0.1, 0.05, 0.2])
    rng = np.random.default_rng(61428)
    z = np.column_stack([np.ones(8), rng.normal(size=8)]) if iv else None
    simple = fit_linear(
        residual,
        np.ones((8, 1)),
        instruments=z,
        restrictions=([[1.0]], [0.0]),
        error=ErrorSpec(order=1),
    )
    extra = fit_linear(
        residual,
        rng.normal(size=(8, 10)),
        instruments=z,
        restrictions=(np.eye(10), np.zeros(10)),
        error=ErrorSpec(order=1),
    )
    expected = np.dot(residual[:-1], residual[1:]) / np.dot(
        residual[:-1], residual[:-1]
    )
    assert simple.ar[0] == pytest.approx(expected)
    np.testing.assert_allclose(extra.ar, simple.ar, atol=1e-12)
    np.testing.assert_allclose(extra.innovations, simple.innovations, atol=1e-12)
    assert simple.df == extra.df == 7
    assert extra.free_dimension == 0
    np.testing.assert_array_equal(extra.covariance, np.zeros((10, 10)))


def test_free_ar_design_still_requires_positive_degrees_of_freedom_and_rank():
    with pytest.raises(IdentificationError):
        fit_linear([1, 2, 4], np.eye(3), error=ErrorSpec(order=1))
    with pytest.raises(IdentificationError):
        fit_linear(
            np.zeros(8),
            np.ones((8, 1)),
            restrictions=([[1.0]], [0.0]),
            error=ErrorSpec(order=1),
        )


def test_optimizer_callbacks_share_the_same_accepted_state_and_response():
    from tsema.optimization import _TargetObjective

    p = affine_problem()
    budget = EvaluationBudget(100)
    objective = _TargetObjective(
        p,
        [Control("x", p.index.first)],
        [Output("y", p.index.first)],
        np.array([4.0]),
        np.ones(1),
        (np.array([0.0]), np.array([10.0])),
        SolverOptions(),
        budget,
    )
    point = np.array([1.0])
    np.testing.assert_allclose(objective.residual(point), [-2.0])
    np.testing.assert_allclose(objective.jacobian(point), [[2.0]])
    used = budget.used
    objective.residual(point.copy())
    objective.jacobian(point.copy())
    assert budget.used == used


def test_overdetermined_bounded_targets_use_implicit_weighted_responses():
    index = PeriodIndex(Calendar.fixed(1), (2032, 1), 1)
    model = ModelSpec(
        tuple(
            Variable(n, r)
            for n, r in [
                ("y", "endo"),
                ("z", "endo"),
                ("t", "endo"),
                ("x", "exo"),
                ("w", "exo"),
            ]
        ),
        tuple(
            Equation(n, parse_expression(e))
            for n, e in [("y", "2*x"), ("z", "x+3*w"), ("t", "5*x-w")]
        ),
    )
    p = prepare(model, {"x": 0.0, "w": 0.0}, index=index)
    r = target(
        p,
        outputs=[Output(n, index.first) for n in ["y", "z", "t"]],
        desired=[4, 5, 9],
        controls=[Control(n, index.first) for n in ["x", "w"]],
        weights=[0.1, 2, 1],
        bounds=([0, 0], [4, 3]),
    )
    assert r.success and r.identification_rank == 2
    np.testing.assert_allclose(r.values, [2, 1], atol=1e-8)


@pytest.mark.parametrize(
    "kind,adjustment",
    [("difference", 10), ("percent_change", 10), ("log_difference", np.log(1.1))],
)
def test_target_adjustments_remain_in_temporal_observation_units(kind, adjustment):
    from tsema import ObservationTransform, Series

    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 1)
    model = ModelSpec(
        (Variable("y", "endo", scale=100),),
        (Equation("y", parse_expression("0"), transform=ObservationTransform(kind)),),
    )
    p = prepare(
        model,
        {"y": Series([100.0], index=PeriodIndex(index.calendar, (2029, 1), 1))},
        index=index,
    )
    result = target(
        p,
        outputs=[Output("y", index.first)],
        desired=[110.0],
        controls=[Control("y", index.first, role="adjustment")],
        bounds=([-5.0], [20.0]),
    )
    assert result.success
    assert result.values[0] == pytest.approx(adjustment, abs=1e-8)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize(
    "start,desired,expected", [(10.0, 4.0, 2.0), (10.0, 0.0, 0.0), (0.0, 20.0, 10.0)]
)
def test_targets_reachable_at_or_from_the_upper_bound(
    backend, start, desired, expected
):
    problem = replace(affine_problem(), data={"x": start})
    period = problem.index.first
    result = target(
        problem,
        outputs=[Output("y", period)],
        desired=[desired],
        controls=[Control("x", period)],
        bounds=([0.0], [10.0]),
        solver=SolverOptions(linear_solver=backend),
    )
    assert result.success and result.identification_rank == 1
    np.testing.assert_allclose(result.values, [expected], atol=1e-8)
    assert abs(result.residuals[0]) <= 1e-9 + 1e-8 * max(1.0, abs(desired))


def local_response(expression, *, x=0.0, branches=(), backend="dense"):
    from tsema import Equation

    index = PeriodIndex(Calendar.fixed(1), (2033, 1), 1)
    equation = (
        Equation("y", branches=branches)
        if branches
        else Equation("y", parse_expression(expression))
    )
    model = ModelSpec((Variable("y", "endo"), Variable("x", "exo")), (equation,))
    problem = prepare(model, {"x": x}, index=index)
    options = SolverOptions(linear_solver=backend)
    result = solve(problem, solver=options)
    budget = EvaluationBudget(50)
    linear = StateLinearization.build(
        problem, state_vector(problem, result), options, budget
    )
    return problem, linear, budget


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_implicit_derivative_uses_valid_side_of_a_real_domain(backend):
    # sqrt(x)^2=x on x>=0: the right derivative is exactly one at zero.
    problem, linear, budget = local_response("sqrt(x)**2", backend=backend)
    response = linear.responses([Control("x", problem.index.first)], budget)
    np.testing.assert_allclose(response, [[1.0]], rtol=1e-8)


@pytest.mark.parametrize("side,expected", [("nonnegative", 2.0), ("nonpositive", 7.0)])
def test_regime_direction_is_local_and_not_claimed_as_an_ordinary_derivative(
    side, expected
):
    from tsema import Branch, ModelValidationError, differentiate

    if side == "nonnegative":
        branches = (
            Branch(parse_expression("x>=0"), parse_expression("2*x")),
            Branch(parse_expression("x<0"), parse_expression("7*x")),
        )
    else:
        branches = (
            Branch(parse_expression("x>0"), parse_expression("2*x")),
            Branch(parse_expression("x<=0"), parse_expression("7*x")),
        )
    problem, linear, budget = local_response(None, branches=branches)
    instrument = Control("x", problem.index.first)
    np.testing.assert_allclose(
        linear.responses([instrument], budget), [[expected]], rtol=1e-8
    )
    with pytest.raises(ModelValidationError, match="regime crossing"):
        differentiate(
            problem,
            controls=[instrument],
            outputs=[Output("y", problem.index.first)],
        )


@pytest.mark.parametrize("isolated_domain", [False, True])
def test_no_local_direction_fails_without_fabricating_zero_derivatives(isolated_domain):
    from tsema import Branch, DomainError

    if isolated_domain:
        problem, linear, budget = local_response("sqrt(-x*x)")
    else:
        branches = (
            Branch(parse_expression("x==0"), parse_expression("2*x")),
            Branch(parse_expression("x!=0"), parse_expression("7*x")),
        )
        problem, linear, budget = local_response(None, branches=branches)
    with pytest.raises(DomainError, match="no domain-safe stable"):
        linear.responses([Control("x", problem.index.first)], budget)


@pytest.mark.parametrize("fixed_kind", ["exogenized", "observed_fallback"])
def test_adjustments_do_not_control_fixed_or_fallback_coordinates(fixed_kind):
    from tsema import Branch, Series

    index = PeriodIndex(Calendar.fixed(1), (2034, 1), 1)
    if fixed_kind == "exogenized":
        equation = Equation("y", parse_expression("2"))
        fixed = {"y": Series([9.0], index=index)}
    else:
        equation = Equation(
            "y",
            branches=(Branch(parse_expression("false"), parse_expression("2")),),
            fallback="observed",
        )
        fixed = {}
    model = ModelSpec((Variable("y", "endo"),), (equation,))
    problem = prepare(
        model, {"y": Series([9.0], index=index)}, index=index, exogenized=fixed
    )
    options = SolverOptions(linear_solver="sparse")
    root = solve(problem, solver=options)
    budget = EvaluationBudget(20)
    linear = StateLinearization.build(
        problem, state_vector(problem, root), options, budget
    )
    instrument = Control("y", index.first, role="adjustment")
    np.testing.assert_array_equal(linear.responses([instrument], budget), [[0.0]])
    with pytest.raises(IdentificationError):
        target(
            problem,
            outputs=[Output("y", index.first)],
            desired=[10.0],
            controls=[instrument],
        )


@pytest.mark.parametrize("temporal_kind", ["lag", "lead"])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_implicit_responses_include_cross_period_effects(temporal_kind, backend):
    from tsema import ObservationTransform, Series

    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 2)
    if temporal_kind == "lag":
        equation = Equation(
            "y", parse_expression("x"), transform=ObservationTransform("difference")
        )
        observation = Series([5.0], index=PeriodIndex(index.calendar, (2029, 1), 1))
        expected = [[1.0, 0.0], [1.0, 1.0]]
    else:
        equation = Equation("y", parse_expression("0.25*lead(y,1)+x"))
        observation = Series([8.0], index=PeriodIndex(index.calendar, (2032, 1), 1))
        expected = [[1.0, 0.25], [0.0, 1.0]]
    model = ModelSpec((Variable("y", "endo"), Variable("x", "exo")), (equation,))
    problem = prepare(
        model, {"y": observation, "x": Series([2, 3], index=index)}, index=index
    )
    options = SolverOptions(linear_solver=backend)
    root = solve(problem, solver=options)
    budget = EvaluationBudget(30)
    linear = StateLinearization.build(
        problem, state_vector(problem, root), options, budget
    )
    response = linear.responses([Control("x", p) for p in index], budget)
    np.testing.assert_allclose(response, expected, atol=1e-7)


def test_evaluation_budget_exhaustion_during_probes_never_returns_partial_results():
    problem = replace(affine_problem(), data={"x": 1.0})
    budget = EvaluationBudget(3)
    root = solve(problem)
    linear = StateLinearization.build(
        problem, state_vector(problem, root), SolverOptions(), budget
    )
    with pytest.raises(ConvergenceError, match="budget"):
        linear.responses([Control("x", problem.index.first)], budget)
    assert budget.used == budget.limit
    with pytest.raises(ConvergenceError, match="budget"):
        budget.charge()
    assert budget.used == budget.limit


def test_memory_limits_distinguish_state_matrix_from_multiple_response_columns():
    p = affine_problem()
    root = solve(p)
    point = state_vector(p, root)
    with pytest.raises(ConvergenceError, match="state Jacobian"):
        StateLinearization.build(
            p,
            point,
            SolverOptions(linear_solver="dense", memory_budget_bytes=1),
            EvaluationBudget(20),
        )
    tiny = SolverOptions(linear_solver="sparse", memory_budget_bytes=1)
    linear = StateLinearization.build(p, point, tiny, EvaluationBudget(20))
    with pytest.raises(ConvergenceError, match="implicit response"):
        linear.responses([Control("x", p.index.first)], EvaluationBudget(20))
    adequate = replace(tiny, memory_budget_bytes=16)
    linear = StateLinearization.build(p, point, adequate, EvaluationBudget(20))
    np.testing.assert_allclose(
        linear.responses([Control("x", p.index.first)], EvaluationBudget(20)),
        [[2.0]],
    )


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_factor_backends_solve_multiple_rhs_in_either_matrix_storage(
    backend, sparse_input
):
    from scipy.sparse import csc_matrix

    from tsema.linear_solvers import factorize

    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
    factor = factorize(csc_matrix(matrix) if sparse_input else matrix, backend=backend)
    rhs = np.array([[1.0, 2.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        factor.solve(rhs), np.array([[3, 5], [-1, 0]]) / 5, atol=1e-14
    )
    np.testing.assert_allclose(matrix @ factor.solve(rhs), rhs, atol=1e-14)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_singular_factors_fail_explicitly_and_leave_the_input_unchanged(backend):
    from tsema.linear_solvers import factorize

    matrix = np.array([[1.0, 2.0], [2.0, 4.0]])
    original = matrix.copy()
    with pytest.raises(ConvergenceError, match="singular"):
        factorize(matrix, backend=backend)
    np.testing.assert_array_equal(matrix, original)


def test_unknown_factor_backend_is_not_silently_replaced():
    from tsema.linear_solvers import factorize

    with pytest.raises(ModelValidationError, match="unsupported"):
        factorize(np.eye(2), backend="unknown")


@pytest.mark.parametrize("order", [1, 2])
def test_redundant_equality_rows_preserve_ar_estimates_and_uncertainty(order):
    rng = np.random.default_rng(16723)
    x = np.column_stack([np.ones(80), rng.normal(size=80)])
    error = rng.normal(scale=0.2, size=80)
    for i in range(1, len(error)):
        error[i] += 0.35 * error[i - 1]
    y = x @ [2.0, 0.75] + error
    single = fit_linear(
        y, x, restrictions=([[0, 1]], [0.75]), error=ErrorSpec(order=order)
    )
    redundant = fit_linear(
        y,
        x,
        restrictions=([[0, 1], [0, 2], [0, -7]], [0.75, 1.5, -5.25]),
        error=ErrorSpec(order=order),
    )
    assert single.free_dimension == redundant.free_dimension == 1
    assert single.df == redundant.df == 80 - order - 1
    np.testing.assert_allclose(redundant.coefficients, single.coefficients, atol=1e-11)
    np.testing.assert_allclose(redundant.ar, single.ar, atol=1e-11)
    np.testing.assert_allclose(redundant.covariance, single.covariance, atol=1e-11)


def test_ar_checks_conditional_design_rank_after_an_initially_identified_fit():
    x = np.array([[1.0, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]])
    # Initial residuals (0,0,1,0,1,0) imply phi=0; dropping the initial row
    # removes the only support of the first free coefficient.
    with pytest.raises(IdentificationError, match="rank"):
        fit_linear([1, 2, 1, 0, 1, 0], x, error=ErrorSpec(order=1))


def test_exactly_restricted_explosive_error_process_is_not_accepted_as_stationary():
    with pytest.raises(ConvergenceError, match="not stationary"):
        fit_linear(
            2.0 ** np.arange(8),
            np.ones((8, 1)),
            restrictions=([[1.0]], [0.0]),
            error=ErrorSpec(order=1),
        )


@pytest.mark.parametrize("bad_outputs", ["duplicate", "undeclared", "outside_horizon"])
def test_invalid_target_coordinates_fail_before_becoming_numerical_results(bad_outputs):
    from tsema import InvalidIndex

    problem = affine_problem()
    period = problem.index.first
    if bad_outputs == "duplicate":
        outputs = [Output("y", period), Output("y", period)]
        desired = [4.0, 4.0]
        expected = ModelValidationError
    elif bad_outputs == "undeclared":
        outputs, desired, expected = (
            [Output("unknown", period)],
            [4.0],
            ModelValidationError,
        )
    else:
        outputs, desired, expected = [Output("y", period.shift(1))], [4.0], InvalidIndex
    with pytest.raises(expected):
        target(
            problem,
            outputs=outputs,
            desired=desired,
            controls=[Control("x", period)],
        )


def test_solver_rejects_an_input_outside_its_domain_before_response_probes():
    from tsema import DomainError

    problem = replace(affine_problem(), data={"x": 11.0})
    with pytest.raises(DomainError, match="variable domain"):
        solve(problem)


@pytest.mark.parametrize("obstacle", ["domain", "regime"])
def test_root_polishing_preserves_accepted_domains_and_local_regimes(obstacle):
    from tsema import Branch
    from tsema.linearization import accepted_linearization

    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 1)
    if obstacle == "domain":
        variable = Variable("y", "endo", domain=(0, 1))
        # F=y^2-.81 has the admissible root .9, but Newton from .1 jumps >1.
        equation = Equation("y", parse_expression("y-y**2+0.81"))
        initial = 0.1
    else:
        variable = Variable("y", "endo")
        # The full Newton correction crosses the threshold into another writer.
        equation = Equation(
            "y",
            branches=(
                Branch(parse_expression("y>0"), parse_expression("2")),
                Branch(parse_expression("y<=0"), parse_expression("1")),
            ),
        )
        initial = -0.1
    model = ModelSpec((variable,), (equation,))
    problem = prepare(model, {}, index=index)
    options = SolverOptions(residual_atol=2.0)
    accepted = solve(problem, initial={"y": initial}, solver=options)
    polished, linear = accepted_linearization(
        problem, accepted, options, EvaluationBudget(50)
    )
    assert polished.success and linear.regimes == accepted.regimes
    assert np.linalg.norm(polished.residuals) <= np.linalg.norm(accepted.residuals)
    point = state_vector(problem, polished)
    np.testing.assert_array_equal(linear.point, point)
    if obstacle == "domain":
        assert 0 <= point[0] <= 1
        np.testing.assert_allclose(linear.residual, [point[0] ** 2 - 0.81], atol=1e-14)
    else:
        assert point[0] <= 0
        np.testing.assert_allclose(linear.residual, [point[0] - 1], atol=1e-14)
