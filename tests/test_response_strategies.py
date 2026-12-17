"""Closed-form dynamic responses, transposed solves and explicit root selection."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csc_matrix

import tsema as ts
from tsema.linear_solvers import factorize

pytestmark = pytest.mark.requirement(
    "PM-024", "PM-027", "PM-028", "PM-029", "PM-031", "PM-032"
)


def recurrence(*, count=41, length=80):
    index = ts.PeriodIndex(ts.Calendar.daily(), (2021, 365), length)
    names = tuple(f"a{j}" for j in range(count))
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"),)
        + tuple(ts.Variable(f"x{j}", "exo") for j in range(count)),
        (
            ts.Equation(
                "y",
                ts.parse_expression(
                    "0.3*lag(y,1)+" + "+".join(f"a{j}*x{j}" for j in range(count))
                ),
            ),
        ),
        parameters=tuple(
            ts.Parameter(name, 0.02 * (j + 1)) for j, name in enumerate(names)
        ),
    )
    problem = ts.prepare(
        model, {"y": 0.0, **{f"x{j}": 1 + 0.1 * j for j in range(count)}}, index=index
    )
    return problem, names


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize(
    "ordering", ["colamd", "natural", "minimum_degree_ata", "minimum_degree_at_plus_a"]
)
def test_factorization_and_transpose_solve_original_nonsymmetric_system(
    backend, ordering
):
    matrix = np.array([[4.0, 2.0, -1.0], [0.0, 3.0, 1.0], [2.0, 0.0, 5.0]])
    rhs = np.array([[1.0, 2.0], [-1.0, 4.0], [3.0, 0.0]])
    factor = factorize(csc_matrix(matrix), backend=backend, sparse_ordering=ordering)
    np.testing.assert_allclose(matrix @ factor.solve(rhs), rhs, atol=3e-15)
    np.testing.assert_allclose(
        matrix.T @ factor.solve(rhs, transpose=True), rhs, atol=3e-15
    )
    np.testing.assert_allclose(
        matrix.T @ factor.solve(rhs[:, 0], transpose=True), rhs[:, 0], atol=3e-15
    )
    for invalid in [np.zeros(2), np.zeros((3, 2, 1))]:
        with pytest.raises(ts.ModelValidationError, match="dimensions"):
            factor.solve(invalid)
    with pytest.raises(ts.ModelValidationError, match="boolean"):
        factor.solve(rhs, transpose="yes")
    with pytest.raises(ts.DomainError):
        factor.solve(np.full(3, np.nan))


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize("method", ["forward", "adjoint"])
@pytest.mark.parametrize("batch_size", [1, 7, 100])
def test_parameter_responses_are_bounded_and_match_original_recurrence(
    backend, method, batch_size
):
    p, names = recurrence(count=9, length=80 if backend == "dense" else 600)
    options = ts.SolverOptions(
        jacobian="analytic",
        input_derivatives="analytic",
        linear_solver=backend,
        memory_budget_bytes=2_000_000 if backend == "dense" else 150_000,
    )
    outputs = [ts.Output("y", p.index.first), ts.Output("y", p.index.last)]
    response = ts.differentiate_parameters(
        p,
        parameters=names,
        outputs=outputs,
        solver=options,
        response_method=method,
        batch_size=batch_size,
    )
    x = 1 + 0.1 * np.arange(len(names))
    expected = np.array([x, x * (1 - 0.3 ** len(p.index)) / 0.7])
    np.testing.assert_allclose(response.values, expected, atol=3e-14, rtol=2e-14)
    assert response.response_method == method and response.batch_size == batch_size
    assert response.outputs == tuple(outputs)
    with pytest.raises(ValueError):
        response.values.setflags(write=True)


@pytest.mark.parametrize("method", ["forward", "adjoint"])
@pytest.mark.parametrize("input_derivatives", ["finite_difference", "analytic"])
def test_instrument_response_blocks_preserve_period_coordinates(
    method, input_derivatives
):
    p, names = recurrence(count=4, length=8)
    options = ts.SolverOptions(jacobian="analytic", input_derivatives=input_derivatives)
    instruments = [ts.Control(f"x{j}", p.index.at(t)) for j in range(4) for t in (0, 3)]
    outputs = [ts.Output("y", t) for t in p.index]
    if method == "adjoint" and input_derivatives != "analytic":
        with pytest.raises(ts.ModelValidationError, match="adjoint"):
            ts.differentiate(
                p,
                outputs=outputs,
                controls=instruments,
                solver=options,
                response_method=method,
            )
        return
    response = ts.differentiate(
        p,
        outputs=outputs,
        controls=instruments,
        solver=options,
        batch_size=3,
        response_method=method,
    )
    expected = np.zeros((8, 8))
    for j in range(4):
        for k, when in enumerate((0, 3)):
            expected[when:, 2 * j + k] = 0.02 * (j + 1) * 0.3 ** np.arange(8 - when)
    np.testing.assert_allclose(response.values, expected, rtol=2e-9, atol=2e-10)
    assert response.controls == tuple(instruments)


def test_many_response_blocks_reuse_one_accepted_state_factor(monkeypatch):
    import tsema.linearization as module

    original = module.factorize
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "factorize", counted)
    p, names = recurrence(count=9, length=6)
    p = replace(
        p,
        model=replace(
            p.model,
            equations=(
                ts.Equation(
                    "y", ts.parse_expression("+".join(f"a{j}*x{j}" for j in range(9)))
                ),
            ),
        ),
    )
    result = ts.differentiate_parameters(
        p,
        parameters=names,
        outputs=[ts.Output("y", p.index.last)],
        batch_size=2,
        solver=ts.SolverOptions(jacobian="analytic", input_derivatives="analytic"),
    )
    assert len(calls) == 1
    np.testing.assert_allclose(result.values[0], 1 + 0.1 * np.arange(9))


def test_response_strategies_reject_unsupported_contracts_before_solving(monkeypatch):
    import tsema.sensitivity as module

    p, _ = recurrence(count=1, length=1)

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid configuration reached the root solver")

    monkeypatch.setattr(module, "solve", unexpected)
    common = dict(
        outputs=[ts.Output("y", p.index.first)],
        controls=[ts.Control("x0", p.index.first)],
    )
    for settings in [
        dict(response_method="auto"),
        dict(response_method=[]),
        dict(batch_size=True),
        dict(batch_size=0),
        dict(response_method="adjoint"),
        dict(method="central", response_method="adjoint"),
        dict(allow_one_sided="yes"),
        dict(method=[]),
        dict(solver=ts.SolverOptions(memory_budget_bytes=1)),
    ]:
        with pytest.raises(ts.ModelValidationError):
            ts.differentiate(p, **common, **settings)


def test_actual_central_instrument_steps_are_used_at_floating_point_boundary():
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2024, 1), 1)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (ts.Equation("y", ts.parse_expression("x")),),
    )
    p = ts.prepare(model, {"x": float(2**52)}, index=index)
    result = ts.differentiate(
        p,
        outputs=[ts.Output("y", index.first)],
        controls=[ts.Control("x", index.first)],
        method="central",
        steps=[0.75],
        solver=ts.SolverOptions(jacobian="analytic"),
    )
    np.testing.assert_allclose(result.values, [[1.0]], rtol=0, atol=0)


def multiple_equilibria():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 1), 1)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(ts.parse_expression("x<0"), ts.parse_expression("x")),
                    ts.Branch(
                        ts.parse_expression("x>=0 and y>=0"),
                        ts.parse_expression("0.5*y+1"),
                    ),
                    ts.Branch(
                        ts.parse_expression("x>=0 and y<0"),
                        ts.parse_expression("0.5*y-1"),
                    ),
                ),
            ),
        ),
    )
    return ts.prepare(model, {"x": 0.0, "y": 1.0}, index=index)


def test_warm_policy_root_selection_is_explicit_and_order_sensitive():
    p = multiple_equilibria()
    common = dict(
        controls=[ts.Control("x", p.index.first)],
        bounds=([-3.0], [1.0]),
        objective=ts.parse_expression("y"),
    )
    independent = ts.search_policy(p, candidates=[[-2.0], [0.0]], **common)
    warm = ts.search_policy(p, candidates=[[-2.0], [0.0]], warm_start=True, **common)
    reversed_order = ts.search_policy(
        p, candidates=[[0.0], [-2.0]], warm_start=True, **common
    )
    assert independent.objective == pytest.approx(2.0)
    assert warm.objective == pytest.approx(-2.0)
    assert reversed_order.objective == pytest.approx(2.0)
    assert warm.warm_start and not independent.warm_start
    assert p.data["y"] == 1.0
    with pytest.raises(ts.ModelValidationError, match="scalar"):
        ts.search_policy(
            p, candidates=[[0.0]], warm_start=True, execution="batch", **common
        )


def test_warm_experiments_follow_draw_order_and_record_the_policy():
    p = multiple_equilibria()
    common = dict(
        shocks=ts.ShockSpec(("x",), "exo"),
        samples=2,
        draws=np.array([[[-2.0]], [[0.0]]]),
        retain=True,
    )
    independent = ts.run_experiment(p, **common)
    warm = ts.run_experiment(p, warm_start=True, **common)
    np.testing.assert_allclose(
        [v["y"].values[0] for v in independent.trajectories], [-2.0, 2.0]
    )
    np.testing.assert_allclose(
        [v["y"].values[0] for v in warm.trajectories], [-2.0, -2.0]
    )
    assert warm.provenance["warm_start"] == "true"
    with pytest.raises(ts.ModelValidationError, match="scalar"):
        ts.run_experiment(p, warm_start=True, execution="batch", **common)


@pytest.mark.parametrize(
    "field", ["relaxation", "residual_atol", "trust_radius", "derivative_boundary_atol"]
)
@pytest.mark.parametrize("invalid", [True, "0.1", 10**400])
def test_solver_scalar_options_reject_boolean_text_and_overflow(field, invalid):
    with pytest.raises(ts.ModelValidationError):
        ts.SolverOptions(**{field: invalid})


@pytest.mark.parametrize("ordering", [None, [], "COLAMD", "unknown"])
def test_invalid_sparse_ordering_is_diagnostic(ordering):
    with pytest.raises(ts.ModelValidationError, match="sparse_ordering"):
        ts.SolverOptions(sparse_ordering=ordering)


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_sparse_ordering_round_trip(tmp_path, layout):
    p = multiple_equilibria()
    model = ts.Model(
        p.model,
        ts.Dataset(
            {name: ts.Series([value], index=p.index) for name, value in p.data.items()}
        ),
        ts.SolverOptions(sparse_ordering="minimum_degree_at_plus_a"),
    )
    model.to_file(tmp_path / "model.toml", layout=layout)
    restored = ts.Model.from_file(tmp_path / "model.toml")
    assert restored.solver == model.solver
    np.testing.assert_allclose(
        restored.solve(index=p.index).trajectory["y"].values, [2.0]
    )


def test_warm_scenarios_use_the_mapping_iteration_order():
    p = multiple_equilibria()
    p = replace(
        p,
        data={
            name: ts.Series([value], index=p.index) for name, value in p.data.items()
        },
    )
    scenarios = {
        name: ts.Scenario((ts.Update("x", p.index.first, p.index.last, values=value),))
        for name, value in [("negative", -2.0), ("ambiguous", 0.0)]
    }
    independent = ts.solve_scenarios(p, scenarios)
    warm = ts.solve_scenarios(p, scenarios, warm_start=True)
    assert independent["ambiguous"].trajectory["y"].values[0] == pytest.approx(2.0)
    assert warm["ambiguous"].trajectory["y"].values[0] == pytest.approx(-2.0)
    assert p.data["y"].values[0] == 1.0


def test_failed_warm_sample_keeps_the_last_qualified_root():
    p = multiple_equilibria()
    branches = p.model.equations[0].branches
    eq = ts.Equation(
        "y",
        branches=(
            branches[0],
            ts.Branch(ts.parse_expression("x==0"), ts.parse_expression("y+1")),
            ts.Branch(
                ts.parse_expression("x>0 and y>=0"), ts.parse_expression("0.5*y+1")
            ),
            ts.Branch(
                ts.parse_expression("x>0 and y<0"), ts.parse_expression("0.5*y-1")
            ),
        ),
    )
    p = replace(p, model=replace(p.model, equations=(eq,)), data={"x": 1.0, "y": 1.0})
    result = ts.run_experiment(
        p,
        shocks=ts.ShockSpec(("x",), "exo"),
        samples=3,
        draws=np.array([[[-3.0]], [[-1.0]], [[0.0]]]),
        warm_start=True,
        failure="collect",
        retain=True,
    )
    assert result.successful == 2 and set(result.failures) == {1}
    np.testing.assert_allclose(
        [v["y"].values[0] for v in result.trajectories], [-2.0, -2.0]
    )


@pytest.mark.parametrize("method", ["forward", "adjoint"])
def test_unrepresentable_response_raises_instead_of_returning_infinity(method):
    p = multiple_equilibria()
    p = replace(
        p,
        model=replace(
            p.model, equations=(ts.Equation("y", ts.parse_expression("0.5*y+1e308*x")),)
        ),
        data={"x": 0.0, "y": 0.0},
    )
    with pytest.raises(ts.TsemaError):
        ts.differentiate(
            p,
            outputs=[ts.Output("y", p.index.first)],
            controls=[ts.Control("x", p.index.first)],
            solver=ts.SolverOptions(jacobian="analytic", input_derivatives="analytic"),
            response_method=method,
        )


def test_policy_callback_coordinates_are_immutable():
    p = multiple_equilibria()
    observed = []

    def objective(result, values):
        with pytest.raises(ValueError):
            values.setflags(write=True)
        observed.append(float(values[0]))
        return result.trajectory["y"].values[0]

    proposed = np.array([[-2.0], [0.0]])
    ts.search_policy(
        p,
        candidates=proposed,
        controls=[ts.Control("x", p.index.first)],
        bounds=([-3.0], [1.0]),
        objective=objective,
    )
    assert observed == [-2.0, 0.0]
    np.testing.assert_array_equal(proposed, [[-2.0], [0.0]])


def test_policy_refinement_has_a_fixed_initial_root_after_warm_sampling(monkeypatch):
    import tsema.optimization as module

    original = module.solve
    guesses = []

    def record(problem, **kwargs):
        guess = kwargs.get("initial")
        if guess is None:
            guesses.append(None)
        else:
            value = guess["y"]
            guesses.append(
                float(value.values[0]) if isinstance(value, ts.Series) else float(value)
            )
        return original(problem, **kwargs)

    monkeypatch.setattr(module, "solve", record)
    p = multiple_equilibria()
    result = ts.search_policy(
        p,
        candidates=[[-2.0], [-1.0]],
        controls=[ts.Control("x", p.index.first)],
        bounds=([-3.0], [-0.5]),
        objective=ts.parse_expression("y"),
        warm_start=True,
        refine=True,
    )
    assert result.success and result.objective == pytest.approx(-0.5)
    assert guesses[:2] == [None, -2.0]
    assert len(guesses) > 2
    assert all(v == pytest.approx(-1.0) for v in guesses[2:])


def test_directional_failures_identify_the_baseline_or_the_probe():
    p = multiple_equilibria()
    options = dict(
        outputs=[ts.Output("y", p.index.first)],
        controls=[ts.Control("x", p.index.first)],
        direction=[-1.0],
    )
    impossible = replace(
        p,
        model=replace(
            p.model, equations=(ts.Equation("y", ts.parse_expression("y+1")),)
        ),
    )
    with pytest.raises(ts.ConvergenceError, match="directional baseline"):
        ts.directional_response(impossible, failure="return", **options)
    bounded = replace(
        p,
        model=replace(
            p.model, equations=(ts.Equation("y", ts.parse_expression("sqrt(x)")),)
        ),
        data={"x": 0.0, "y": 0.0},
    )
    with pytest.raises(ts.DomainError, match="directional probe failed at step="):
        ts.directional_response(bounded, **options)


def test_joint_parameter_direction_overflow_is_a_typed_validation_failure():
    p = multiple_equilibria()
    names = ("a", "b", "c")
    p = replace(
        p,
        model=replace(
            p.model,
            parameters=tuple(ts.Parameter(name, 0.0) for name in names),
            restrictions=(ts.LinearRestriction("sum", {n: 1.0 for n in names}, 0.0),),
        ),
        parameters={n: 0.0 for n in names},
    )
    with pytest.raises(ts.ModelValidationError, match="overflows coefficient"):
        ts.directional_response(
            p,
            outputs=[ts.Output("y", p.index.first)],
            parameters=names,
            direction=[1e308, 1e308, -1e308],
        )
