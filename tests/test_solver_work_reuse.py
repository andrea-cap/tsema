"""Avoid unnecessary solves and reuse only values invariant under a probe."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema._array_evaluation import _ArrayCache
from tsema._jacobian import _DifferenceCache, _jacobian
from tsema._simulation_evaluation import _system


@pytest.mark.parametrize(
    "warm_start,callable_objective", [(False, False), (True, False), (False, True)]
)
def test_control_screening_preserves_candidate_count_and_warm_start_sequence(
    monkeypatch, warm_start, callable_objective
):
    import tsema.optimization as optimization

    model = ts.Model.from_equations("y=exp(x)", inputs="x")
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Q", data={"x": 0.0})
    seen = []
    solve = optimization.solve

    def recorded(problem, **kwargs):
        seen.append(problem.data["x"].at((2024, 1)))
        return solve(problem, **kwargs)

    monkeypatch.setattr(optimization, "solve", recorded)
    objective = (
        (lambda result, values: result.trajectory["y"].values[0])
        if callable_objective
        else ts.parse_expression("y")
    )
    result = ts.search_policy(
        problem,
        controls=[ts.Control("x", problem.index.first)],
        bounds=([-1.0], [2.0]),
        candidates=[[2.0], [-1.0], [0.0], [1.0]],
        objective=objective,
        warm_start=warm_start,
        constraints=[
            ts.PathConstraint(
                "cap",
                ts.parse_expression("x<=1"),
                relation="predicate",
                scope="controls",
            )
        ],
    )
    assert seen == (
        [2.0, -1.0, 0.0, 1.0] if warm_start or callable_objective else [-1.0, 0.0, 1.0]
    )
    assert result.evaluations == 4 and result.failed_candidates == 0
    assert result.values[0] == 1.0 and result.objective == pytest.approx(np.e)


@pytest.mark.parametrize("aggregation", ["each", "sum", "mean", "terminal"])
def test_screening_uses_declared_adjustment_values_and_aggregation(aggregation):
    model = ts.Model.from_equations("y=exp(x)", inputs="x")
    problem = model.prepare(
        start=(2024, 1), end=(2024, 1), freq="Q", data={"x": 0.0, "y": 100.0}
    )
    result = ts.search_policy(
        problem,
        controls=[ts.Control("y", problem.index.first, role="adjustment")],
        bounds=([0.0], [2.0]),
        candidates=[[0.0], [0.5], [2.0]],
        objective=ts.parse_expression("y"),
        constraints=[
            ts.PathConstraint(
                "cap",
                ts.parse_expression("y-1"),
                aggregation=aggregation,
                scope="controls",
            )
        ],
    )
    assert result.success and result.values[0] == 0.5
    assert result.objective == pytest.approx(1.5)
    assert result.evaluations == 3


def test_control_screening_retains_equality_tolerances_and_local_refinement():
    model = ts.Model.from_equations("y=exp(x)", inputs="x")
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Q", data={"x": 0.0})
    common = dict(
        controls=[ts.Control("x", problem.index.first)], bounds=([0.0], [2.0])
    )
    equality = ts.PathConstraint(
        "equal", ts.parse_expression("x-1"), relation="eq", scope="controls"
    )
    result = ts.search_policy(
        problem,
        **common,
        candidates=[[1.00001]],
        objective=ts.parse_expression("y"),
        constraints=[equality],
        constraint_atol=1e-4,
        constraint_rtol=0.0,
    )
    assert result.success
    rejected = ts.search_policy(
        problem,
        **common,
        candidates=[[1.00001]],
        objective=ts.parse_expression("y"),
        constraints=[equality],
        constraint_atol=1e-6,
        constraint_rtol=0.0,
    )
    assert not rejected.success and rejected.evaluations == 1
    refined = ts.search_policy(
        problem,
        **common,
        candidates=[[0.5]],
        objective=ts.parse_expression("3*x-x**2"),
        constraints=[
            ts.PathConstraint("cap", ts.parse_expression("x-1"), scope="controls")
        ],
        refine=True,
    )
    assert refined.success and refined.values[0] == pytest.approx(1.0, abs=1e-6)


def test_probe_cache_never_stores_or_reuses_perturbed_values():
    dependencies = {1: frozenset({"y"}), 2: frozenset({"z"}), 3: frozenset()}
    shared = _ArrayCache(frozenset({3}), 4, 1024)
    cache = _DifferenceCache(shared, dependencies)
    positions = np.array([0, 2])
    cache.changed = frozenset({"y"})
    cache.put((1, 0), positions, np.array([999.0, 999.0]))
    cache.put((2, 0), positions, np.array([2.0, 4.0]))
    cache.put((3, 0), positions, np.array([5.0, 6.0]))
    cache.changed = frozenset({"z"})
    assert cache.get((1, 0), positions) is None
    assert cache.get((2, 0), positions) is None
    np.testing.assert_array_equal(cache.get((3, 0), positions), [5.0, 6.0])
    cache.put((2, 0), positions, np.array([-999.0, -999.0]))
    cache.changed = frozenset({"y"})
    np.testing.assert_array_equal(cache.get((2, 0), positions), [2.0, 4.0])
    assert cache.get((2, 0), np.array([1])) is None
    assert cache.get((2, -1), positions) is None
    assert cache.bytes <= cache.budget and shared.bytes <= shared.budget


@pytest.mark.parametrize("mode", ["dynamic", "forecast", "static"])
def test_cached_differences_equal_uncached_differences_with_temporal_terms(mode):
    expression = "0.1*lag(y,1)+0.05*z+log(x)+window_sum(z,-1,0)*0.01"
    model = ts.Model.from_equations(
        f"y={expression}\nz=0.2*y+sqrt(x)\nw=0.3*z+y", inputs="x"
    )
    data = {
        n: ts.Series(np.linspace(1.0, 2.0, 14), start=(2023, 4), freq="Q")
        for n in ("y", "z", "w", "x")
    }
    problem = model.prepare(start=(2024, 1), end=(2026, 2), data=data, mode=mode)
    assert problem._structure is not None
    for point in (np.ones(30), np.linspace(0.5, 1.5, 30)):
        residual = _system(problem, point)[0]
        expected = _jacobian(problem, point, residual, False)
        cache = _ArrayCache(problem._structure.independent, len(problem.index), 4096)
        actual = _jacobian(problem, point, residual, False, cache=cache)
        np.testing.assert_array_equal(actual, expected)
    changed = replace(problem, parameters=dict(problem.parameters))
    assert (
        changed._structure.state_dependencies is problem._structure.state_dependencies
    )


@pytest.mark.parametrize(
    "aggregation,expected",
    [
        ("each", [0.5, 0.5]),
        ("terminal", [0.5, 0.5]),
        ("sum", [0.5, 1.5]),
        ("mean", [0.5, 1.5]),
    ],
)
def test_control_screening_aggregates_multiple_periods(aggregation, expected):
    model = ts.Model.from_equations("y=exp(x)", inputs="x")
    problem = model.prepare(start=(2024, 1), end=(2024, 2), freq="Q", data={"x": 0.0})
    result = ts.search_policy(
        problem,
        controls=[ts.Control("x", p) for p in problem.index],
        bounds=([0.0, 0.0], [2.0, 2.0]),
        candidates=[[0.5, 1.5], [0.5, 0.5]],
        objective=ts.parse_expression("y"),
        constraints=[
            ts.PathConstraint(
                "cap",
                ts.parse_expression("x-1"),
                aggregation=aggregation,
                scope="controls",
            )
        ],
    )
    assert result.success and result.evaluations == 2
    np.testing.assert_array_equal(result.values, expected)


def test_wide_subtrees_use_shared_conservative_dependency_metadata():
    variables = [f"v{i}" for i in range(80)]
    model = ts.Model.from_equations(
        "\n".join([f"{name}=1" for name in variables] + ["y=" + "+".join(variables)])
    )
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Q")
    assert problem._structure is not None
    expression = model.spec.equation("y").expression
    sources = problem._structure.state_dependencies[id(expression)]
    assert sources == frozenset(model.spec.endogenous)
    assert "y" in sources  # Conservative; y is not actually a RHS dependency.
    solved = ts.solve(problem)
    assert solved.success and solved.trajectory["y"].values[0] == pytest.approx(80.0)


def test_control_only_rejection_avoids_an_irrelevant_domain_failure():
    model = ts.Model.from_equations("y=sqrt(1-x)", inputs="x")
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Q", data={"x": 0.0})
    result = ts.search_policy(
        problem,
        controls=[ts.Control("x", problem.index.first)],
        bounds=([0.0], [2.0]),
        candidates=[[2.0], [0.0]],
        objective=ts.parse_expression("y"),
        constraints=[
            ts.PathConstraint("domain", ts.parse_expression("x-1"), scope="controls")
        ],
    )
    assert result.success and result.evaluations == 2
    assert result.failed_candidates == 0
    assert result.values[0] == 0.0
