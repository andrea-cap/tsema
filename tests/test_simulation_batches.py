"""Manufactured trajectories, derivatives and domain checks for array residuals."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema._jacobian import _jacobian
from tsema._simulation_evaluation import _evaluate_rows, _row, _Workspace

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024")


def fixture(
    expression="0.2*lag(y,1)+0.1*lead(z,1)+x",
    *,
    mode="dynamic",
    frequency=4,
    length=19,
):
    index = ts.PeriodIndex(ts.Calendar.fixed(frequency), (2021, frequency - 2), length)
    support = ts.PeriodIndex(index.calendar, index.first.shift(-4), length + 8)
    data = {
        n: ts.Series(2.0 + np.arange(len(support)) / 10 + j, index=support)
        for j, n in enumerate(("x", "y", "z"))
    }
    model = ts.ModelSpec(
        tuple(
            ts.Variable(n, r) for n, r in [("y", "endo"), ("z", "endo"), ("x", "exo")]
        ),
        (
            ts.Equation("y", ts.parse_expression(expression)),
            ts.Equation("z", ts.parse_expression("0.3*y+1")),
        ),
        parameters=(ts.Parameter("a", 0.7), ts.Parameter("b", 0.2)),
    )
    problem = ts.prepare(model, data, index=index, mode=mode)
    point = np.column_stack(
        [1.2 + np.arange(length) / 10, 2 + np.arange(length) / 10]
    ).ravel()
    return problem, point


@pytest.mark.parametrize(
    "expression",
    [
        "a*x+lag(y,1)",
        "log(x)+exp(y/10)+sqrt(z)+abs(x-3)",
        "window_sum(x,-2,1)+window_mean(y,-1,1)",
        "poly_lag(x,3,a,b)+lag(z,2)",
        "(x+1)**a+z**2",
        "x/(1+y)+lead(z,2)",
    ],
)
@pytest.mark.parametrize("selected", [False, True])
def test_scalar_and_array_execution_preserve_values_regimes_and_selected_order(
    expression, selected
):
    p, point = fixture(expression)
    own = np.array([33, 0, 2, 9, 8, 11, 30, 2, 1], dtype=np.int64) if selected else None
    got = _evaluate_rows(p, point, own)
    context = _Workspace(p, point)
    names, periods = p.model.endogenous, tuple(p.index)
    rows = range(len(point)) if own is None else own
    expected = [_row(p, context, names[i % 2], periods[i // 2]) for i in rows]
    np.testing.assert_allclose(got[0], [r[0] for r in expected], atol=1e-13, rtol=1e-13)
    assert got[1] == tuple(r[1] for r in expected)
    np.testing.assert_allclose(got[2], [r[2] for r in expected], atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("frequency", [4, 24, 53, 366])
@pytest.mark.parametrize("mode", ["dynamic", "forecast", "static"])
def test_lagged_state_and_jacobian_follow_calendar_and_mode(frequency, mode):
    p, point = fixture("0.2*lag(y,1)+0.1*z+x", mode=mode, frequency=frequency)
    residual = _evaluate_rows(p, point)[0]
    expected = np.zeros((len(point), len(point)))
    for t in range(len(p.index)):
        expected[2 * t, 2 * t] = 1
        expected[2 * t, 2 * t + 1] = -0.1
        expected[2 * t + 1, 2 * t] = -0.3
        expected[2 * t + 1, 2 * t + 1] = 1
        if t and mode != "static":
            expected[2 * t, 2 * (t - 1)] = -0.2
    for sparse in (False, True):
        actual = _jacobian(p, point, residual, sparse)
        np.testing.assert_allclose(
            actual.toarray() if sparse else actual, expected, atol=3e-8, rtol=3e-8
        )
    # A tiny selected probe must use the same arithmetic as the full evaluation.
    selected = np.array([2, 10, 21], dtype=np.int64)
    np.testing.assert_array_equal(
        _evaluate_rows(p, point, selected)[0], residual[selected]
    )


def test_future_support_and_manufactured_root():
    p, point = fixture()
    y = point[::2]
    z = point[1::2]
    data = dict(p.data)
    prior = data["y"].at(p.index.first.shift(-1))
    terminal = data["z"].at(p.index.last.shift(1))
    force = y - 0.2 * np.r_[prior, y[:-1]] - 0.1 * np.r_[z[1:], terminal]
    # z's own equation fixes the independent analytical trajectory.
    model = replace(
        p.model,
        equations=(p.model.equations[0], ts.Equation("z", ts.parse_expression("q"))),
        variables=p.model.variables + (ts.Variable("q", "exo"),),
    )
    p = ts.prepare(
        model,
        {
            **data,
            "x": ts.Series(force, index=p.index),
            "q": ts.Series(z, index=p.index),
        },
        index=p.index,
    )
    for backend in ("dense", "sparse"):
        result = ts.solve(
            p,
            solver=ts.SolverOptions(linear_solver=backend),
            initial={"y": 0.0, "z": 0.0},
        )
        np.testing.assert_allclose(result.trajectory["y"].values, y, atol=2e-8)
        np.testing.assert_allclose(result.trajectory["z"].values, z, atol=2e-8)
        assert np.max(abs(result.residuals)) < 2e-8


def test_lazy_branches_fallback_and_partial_fixed_paths():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 20)
    x = np.tile([2.0, -3.0, 0.0, 4.0], 5)
    x[:3] = np.nan
    observed = np.where(x == 0, 9.0, np.nan)
    model = ts.ModelSpec(
        (
            ts.Variable("y", "endo"),
            ts.Variable("x", "exo"),
            ts.Variable("unused", "exo"),
        ),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(
                        ts.parse_expression("x>0 and log(x)>-100"),
                        ts.parse_expression("log(x)"),
                    ),
                    ts.Branch(
                        ts.parse_expression("x<0"), ts.parse_expression("sqrt(-x)")
                    ),
                    ts.Branch(
                        ts.parse_expression("x>1000"), ts.parse_expression("unused")
                    ),
                ),
                fallback="observed",
            ),
        ),
    )
    data = {"x": ts.Series(x, index=index), "y": ts.Series(observed, index=index)}
    p = ts.prepare(
        model,
        data,
        index=index,
        exogenized={
            "y": ts.Series(
                [5, 6, 7], index=ts.PeriodIndex(index.calendar, index.first, 3)
            )
        },
    )
    point = np.ones(len(index))
    residual, regimes, targets = _evaluate_rows(p, point)
    expected = np.array(
        [5.0, 6.0, 7.0]
        + [np.log(v) if v > 0 else np.sqrt(-v) if v < 0 else 9.0 for v in x[3:]]
    )
    np.testing.assert_allclose(targets, expected)
    np.testing.assert_allclose(residual, 1 - expected)
    assert regimes[:3] == (-2, -2, -2)
    assert {-3, 0, 1} <= set(regimes)
    selected = np.array([0, 5, 8, 19])
    np.testing.assert_array_equal(
        _evaluate_rows(p, point, selected)[0], residual[selected]
    )


@pytest.mark.parametrize("expression", ["0*log(-x)", "sqrt(-x)", "x/0", "(-x)**0.5"])
def test_invalid_domains_are_not_hidden_by_batching(expression):
    p, point = fixture(expression)
    with pytest.raises(ts.DomainError):
        _evaluate_rows(p, point)


@pytest.mark.parametrize("kind", ["missing", "boundary", "domain", "overlap"])
def test_batch_diagnostics_keep_error_types(kind):
    p, point = fixture("x")
    if kind == "missing":
        values = p.data["x"].values.copy()
        values[5] = np.nan
        p = replace(p, data={**p.data, "x": ts.Series(values, index=p.data["x"].index)})
        error = ts.MissingObservation
    elif kind == "boundary":
        p = replace(p, data={n: v for n, v in p.data.items() if n != "x"})
        p = replace(
            p,
            model=replace(
                p.model,
                equations=(
                    ts.Equation("y", ts.parse_expression("lead(y,3)")),
                    p.model.equations[1],
                ),
            ),
            data={n: v for n, v in p.data.items() if n != "y"},
        )
        error = ts.BoundaryError
    elif kind == "domain":
        p = replace(
            p,
            model=replace(
                p.model,
                variables=tuple(
                    replace(v, domain=(0, 1)) if v.name == "x" else v
                    for v in p.model.variables
                ),
            ),
        )
        error = ts.DomainError
    else:
        p = replace(
            p,
            model=replace(
                p.model,
                equations=(
                    ts.Equation(
                        "y",
                        branches=(
                            ts.Branch(
                                ts.parse_expression("x>0"), ts.parse_expression("1")
                            ),
                            ts.Branch(
                                ts.parse_expression("x>1"), ts.parse_expression("2")
                            ),
                        ),
                    ),
                    p.model.equations[1],
                ),
            ),
        )
        error = ts.AmbiguousRegime
    with pytest.raises(error):
        _evaluate_rows(p, point)


def test_backward_safe_colored_probes_and_immutable_structure_reuse():
    p, point = fixture("2/y")
    p = replace(
        p,
        model=replace(
            p.model,
            variables=tuple(
                replace(v, domain=(0.1, 5.0)) if v.name == "y" else v
                for v in p.model.variables
            ),
        ),
    )
    point[::2] = 5.0
    matrix = _jacobian(p, point, _evaluate_rows(p, point)[0], True).toarray()
    np.testing.assert_allclose(matrix[::2, ::2], 1.08 * np.eye(len(p.index)), atol=2e-8)
    pattern = p._jacobian_pattern
    changed = replace(p, data={**p.data, "x": 10.0})
    assert changed._jacobian_pattern is pattern
    assert replace(p, mode="static")._jacobian_pattern is not pattern
    assert (
        replace(
            p, index=ts.PeriodIndex(p.index.calendar, p.index.first, 3)
        )._jacobian_pattern
        is not pattern
    )
    for a in [pattern.rows, pattern.starts, *[g.rows for g in pattern.groups]]:
        with pytest.raises(ValueError):
            a.setflags(write=True)
    # Every colored group must have disjoint supports, including all branches.
    for group in pattern.groups:
        assert len(np.unique(group.rows)) == len(group.rows)


def test_blocks_and_candidate_caches_do_not_reuse_other_rows_or_values():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 8201)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (ts.Equation("y", ts.parse_expression("0.5*y+x+x")),),
    )
    p = ts.prepare(model, {"x": 1.0}, index=index)
    point = np.arange(len(index), dtype=float)
    counts = {"equation_evaluations": 0}
    np.testing.assert_array_equal(
        _evaluate_rows(p, point, counts=counts)[0], 0.5 * point - 2
    )
    assert counts["equation_evaluations"] == len(point)
    np.testing.assert_array_equal(_evaluate_rows(p, point + 2)[0], 0.5 * point - 1)
    p = replace(p, data={"x": 2.0})
    np.testing.assert_array_equal(_evaluate_rows(p, point)[0], 0.5 * point - 4)


def test_solve_local_cache_never_reuses_candidate_values_or_exceeds_budget():
    from tsema.simulation import _ResidualOperator

    p, point = fixture("0.3*y+log(x)+a*x")
    operator = _ResidualOperator(
        p,
        ts.SolverOptions(),
        {"equation_evaluations": 0, "residual_evaluations": 0},
        np.ones(len(point)),
    )
    operator.cache.budget = len(p.index) * 9
    np.testing.assert_allclose(operator.evaluate(point)[0], _evaluate_rows(p, point)[0])
    assert 0 < operator.cache.bytes <= operator.cache.budget
    assert operator.cache.entries
    for updated in [point + 0.2, point - 0.3, point]:
        np.testing.assert_allclose(
            operator.evaluate(updated)[0], _evaluate_rows(p, updated)[0], atol=1e-13
        )
    disabled = _ResidualOperator(
        p,
        ts.SolverOptions(),
        {"equation_evaluations": 0, "residual_evaluations": 0},
        np.ones(len(point)),
    )
    disabled.cache.budget = 0
    np.testing.assert_allclose(disabled.evaluate(point)[0], operator.evaluate(point)[0])
    assert disabled.cache.bytes == 0 and not disabled.cache.entries


def test_cached_observed_subtrees_remain_lazy_across_candidate_branch_changes():
    from tsema.simulation import _ResidualOperator

    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2001, 1), 15)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(
                        ts.parse_expression("y>0"), ts.parse_expression("log(x)")
                    ),
                    ts.Branch(ts.parse_expression("y<=0"), ts.parse_expression("2")),
                ),
            ),
        ),
    )
    p = ts.prepare(model, {"x": -1.0}, index=index)
    counts = {"equation_evaluations": 0, "residual_evaluations": 0}
    operator = _ResidualOperator(p, ts.SolverOptions(), counts, np.ones(len(index)))
    np.testing.assert_array_equal(operator.evaluate(-np.ones(len(index)))[0], -3)
    with pytest.raises(ts.DomainError):
        operator.evaluate(np.ones(len(index)))
    # Replacing data may reuse immutable topology, but must not reuse its values.
    changed = replace(p, data={"x": np.e})
    other = _ResidualOperator(changed, ts.SolverOptions(), counts, np.ones(len(index)))
    np.testing.assert_allclose(other.evaluate(np.ones(len(index)))[0], 0, atol=1e-15)
    assert other.cache is not operator.cache


@pytest.mark.parametrize("length", [1, 17])
@pytest.mark.parametrize("method", ["newton", "trust_region"])
def test_root_and_residuals_do_not_require_an_unused_inverse_update(length, method):
    # exp(y)=1-y has the unique root y=0. At y=2 the residual is well-defined,
    # although the fixed-point update log(1-y) is outside its real domain.
    index = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), length)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"),),
        (ts.Equation("y", ts.parse_expression("1-y"), transform="exp"),),
    )
    data = {"y": ts.Series(np.full(length, 2.0), index=index)}
    p = ts.prepare(model, data, index=index)
    np.testing.assert_allclose(
        ts.evaluate_residuals(p, data)["y"].values, np.exp(2) + 1
    )
    np.testing.assert_allclose(
        ts.tracking_adjustments(p, data)["y"].values, np.exp(2) + 1
    )
    state = ts.ErrorState.from_observations(
        model, data, output="y", index=index, coefficients=(0.1,)
    )
    np.testing.assert_allclose(state.disturbances.values, np.exp(2) + 1)
    fitted = ts.solve(p, solver=ts.SolverOptions(method=method), initial={"y": 2.0})
    np.testing.assert_allclose(fitted.trajectory["y"].values, 0, atol=1e-8)
    assert np.max(abs(fitted.residuals)) < 1.1e-8
    with pytest.raises(ts.DomainError):
        ts.solve(p, solver=ts.SolverOptions(method="gauss_seidel"), initial={"y": 2.0})
    with pytest.raises(ts.DomainError):
        ts.solve(p, solver=ts.SolverOptions(method=method), initial={"y": 1000.0})


def test_tracking_in_equation_units_does_not_invert_overflowing_rhs():
    support = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 18)
    index = ts.PeriodIndex(support.calendar, support.first.shift(1), 17)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"),),
        (ts.Equation("y", ts.parse_expression("1000"), transform="log_difference"),),
    )
    data = {"y": ts.Series(np.full(len(support), 2.0), index=support)}
    p = ts.prepare(model, data, index=index)
    adjustment = ts.tracking_adjustments(p, data)
    np.testing.assert_array_equal(adjustment["y"].values, -1000)
    result = ts.solve(replace(p, adjustments=adjustment))
    np.testing.assert_allclose(result.trajectory["y"].values, 2.0)
    np.testing.assert_array_equal(result.residuals, 0)


def test_scalar_period_lookup_cache_never_caches_a_solved_value():
    p, point = fixture("y+lag(y,1)+x")
    workspace = _Workspace(p, point)
    first, last = tuple(p.index)[0], tuple(p.index)[-1]
    assert workspace.read("y", first, 0) == point[0]
    point[0] = 99.0
    assert workspace.read("y", first, 0) == 99.0
    assert workspace.read("y", first, 1) == point[2]
    assert workspace.read("y", last, 0) == point[-2]
    assert workspace.read("y", first, -1) == p.data["y"].at(first.shift(-1))
