"""Independent manufactured roots, scaling, boundaries and continuation paths."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Branch,
    Calendar,
    ConvergenceError,
    Equation,
    Model,
    ModelSpec,
    ModelValidationError,
    Parameter,
    PeriodIndex,
    Series,
    SolverOptions,
    Variable,
    parse_expression,
    prepare,
    solve,
    solve_path,
)

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024", "PM-026")


def problem(expressions, *, variables=None, parameters=(), length=1, data=None):
    spec = ModelSpec(
        variables or tuple(Variable(n, "endo") for n in expressions),
        tuple(Equation(n, parse_expression(text)) for n, text in expressions.items()),
        parameters=parameters,
    )
    return prepare(
        spec, data or {}, index=PeriodIndex(Calendar.fixed(4), (2000, 1), length)
    )


@pytest.mark.parametrize("backend", ["dense", "sparse", "auto"])
def test_dogleg_rosenbrock_root_matches_newton_and_original_equations(backend):
    p = problem({"y": "y - 10 * (z - y*y)", "z": "z - (1 - y)"})
    initial = {"y": -1.2, "z": 1.0}
    result = solve(
        p,
        initial=initial,
        solver=SolverOptions(method="trust_region", linear_solver=backend),
    )
    assert result.success
    np.testing.assert_allclose(
        [result.trajectory[n].values[0] for n in ("y", "z")], [1, 1], atol=1e-8
    )
    assert max(abs(result.residuals)) < 1.1e-8
    newton = solve(p, initial=initial)
    np.testing.assert_allclose(result.residuals, newton.residuals, atol=1e-8)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_scaled_bounded_problem_and_rejected_out_of_domain_trials(backend):
    p = problem({"y": "2/y"}, variables=(Variable("y", "endo", domain=(0.1, 5)),))
    result = solve(
        p,
        initial={"y": 0.1},
        solver=SolverOptions(
            method="trust_region",
            linear_solver=backend,
            trust_radius=100,
            trust_radius_max=100,
            variable_scales={"y": 100},
        ),
    )
    assert result.trajectory["y"].values[0] == pytest.approx(np.sqrt(2), abs=1e-8)
    scaled = problem(
        {"y": "0.5*y+1000000", "z": "0.5*z+0.001"},
        variables=(
            Variable("y", "endo", scale=1e6),
            Variable("z", "endo", scale=0.001),
        ),
    )
    out = solve(
        scaled,
        solver=SolverOptions(
            method="trust_region",
            linear_solver=backend,
            equation_scales={"y": 1e6, "z": 0.001},
        ),
    )
    assert out.trajectory["y"].values[0] == pytest.approx(2e6)
    assert out.trajectory["z"].values[0] == pytest.approx(0.002)


def test_trust_leads_boundaries_branches_and_observed_fallback():
    history = Series(np.arange(1.0, 10), start=(2000, 1), freq="Q")
    x = Series(np.arange(1.0, 9) - 0.1 * np.arange(2.0, 10), start=(2000, 1), freq="Q")
    p = problem(
        {"y": "0.1*lead(y,1)+x"},
        length=8,
        data={"y": history, "x": x},
        variables=(Variable("y", "endo"), Variable("x", "exo")),
    )
    result = solve(p, initial={"y": 0.0}, solver=SolverOptions(method="trust_region"))
    np.testing.assert_allclose(
        result.trajectory["y"].values, np.arange(1.0, 9), atol=1e-8
    )
    spec = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                branches=(Branch(parse_expression("y >= 0"), parse_expression("2")),),
                fallback="observed",
            ),
        ),
    )
    p = prepare(spec, {"y": 1.0}, index=p.index)
    result = solve(p, initial={"y": -2.0}, solver=SolverOptions(method="trust_region"))
    assert result.success and set(result.regimes) == {0}
    np.testing.assert_allclose(result.trajectory["y"].values, 2.0, atol=1e-8)


@pytest.mark.parametrize("method", ["newton", "trust_region"])
def test_stationary_nonroot_and_trial_or_iteration_budget_are_not_success(method):
    p = problem({"y": "y+1"})
    result = solve(p, solver=SolverOptions(method=method), failure="return")
    assert not result.success and abs(result.residuals[0]) == 1
    with pytest.raises(ConvergenceError):
        solve(p, solver=SolverOptions(method=method))
    p = problem({"y": "2/y"}, variables=(Variable("y", "endo", domain=(0.1, 5)),))
    result = solve(
        p,
        initial={"y": 0.1},
        solver=SolverOptions(method=method, max_iterations=1),
        failure="return",
    )
    assert not result.success
    if method == "trust_region":
        p = problem(
            {"y": "-1000"},
            variables=(Variable("y", "endo", domain=(0.1, 5)),),
        )
        result = solve(
            p,
            initial={"y": 1},
            solver=SolverOptions(
                method=method,
                trust_radius=100,
                trust_radius_max=100,
                trust_max_trials=1,
                variable_scales={"y": 100},
            ),
            failure="return",
        )
        assert not result.success
        assert "trial budget" in result.message
        with pytest.raises(ModelValidationError, match="memory"):
            solve(
                p,
                solver=SolverOptions(
                    method=method, linear_solver="dense", memory_budget_bytes=1
                ),
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trust_radius": 0},
        {"trust_radius": True},
        {"trust_radius": np.nan},
        {"trust_radius_max": 0.5},
        {"trust_acceptance": 0.25},
        {"trust_acceptance": 0},
        {"trust_max_trials": 0},
        {"trust_max_trials": True},
    ],
)
def test_invalid_trust_policy(kwargs):
    with pytest.raises(ModelValidationError):
        SolverOptions(**kwargs)


@pytest.mark.parametrize("method", ["newton", "trust_region"])
def test_continuation_uses_all_explicit_stages_without_mutation(method, tmp_path):
    p = problem(
        {"y": "y-y*y+p"}, parameters=(Parameter("p", value=1, bounds=(0.01, 100)),)
    )
    result = solve_path(
        p,
        [{"p": 1}, {"p": 4}, {"p": 9}],
        initial={"y": 1},
        solver=SolverOptions(method=method),
    )
    assert result.success and result.requested_stages == 3
    np.testing.assert_allclose(
        [r.trajectory["y"].values[0] for r in result.stages], [1, 2, 3], atol=1e-8
    )
    assert p.parameters["p"] == 1
    model = Model(p.model, solver=SolverOptions(method=method, trust_radius=0.75))
    path = tmp_path / "model.toml"
    model.to_file(path)
    restored = Model.from_file(path)
    assert restored.solver == model.solver
    assert restored.solve(index=p.index, initial={"y": 1}).success


def test_continuation_rejects_incomplete_paths_and_stops_failed_stage():
    p = problem({"y": "y-y*y+p"}, parameters=(Parameter("p", value=1),))
    result = solve_path(
        p, [{"p": 1}, {"p": -1}, {"p": 4}], initial={"y": 1}, failure="return"
    )
    assert not result.success and len(result.stages) == 2
    assert result.stages[-1].parameters["p"] == -1
    for path, settings in [
        ([], {}),
        ([{}], {}),
        ([{"p": 1}, {"p": 2}], {"max_stages": 1}),
        ([{"p": 1}], {"max_stages": 0}),
        ([{"p": 1}], {"failure": "skip"}),
    ]:
        with pytest.raises(ModelValidationError):
            solve_path(p, path, **settings)
    bounded = replace(p.model, parameters=(Parameter("p", value=1, bounds=(0, 2)),))
    with pytest.raises(ValueError):
        solve_path(replace(p, model=bounded), [{"p": 1}, {"p": 3}])
