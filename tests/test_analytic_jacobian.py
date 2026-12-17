"""Manufactured sparse derivatives, nonsmooth boundaries and solver contracts."""

from dataclasses import replace

import numpy as np
import pytest

import tsema as ts
from tsema._jacobian import _jacobian
from tsema._simulation_evaluation import _system
from tsema.linearization import EvaluationBudget, StateLinearization

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-024", "PM-029")


def fixture(
    source="x", *, length=17, mode="dynamic", transform="identity", y=None, z=None
):
    index = ts.PeriodIndex(ts.Calendar.daily(), (2021, 360), length)
    support = ts.PeriodIndex(index.calendar, index.first.shift(-4), length + 8)
    model = ts.ModelSpec(
        tuple(
            ts.Variable(n, r) for n, r in [("y", "endo"), ("z", "endo"), ("x", "exo")]
        ),
        (
            ts.Equation("y", ts.parse_expression(source), transform=transform),
            ts.Equation("z", ts.parse_expression("0.2*y")),
        ),
        parameters=(ts.Parameter("a", 0.7), ts.Parameter("b", 0.2)),
    )
    p = ts.prepare(
        model,
        {
            "y": ts.Series(np.full(len(support), 1.0), index=support),
            "z": ts.Series(np.full(len(support), 2.0), index=support),
            "x": 2.0,
        },
        index=index,
        mode=mode,
    )
    point = np.column_stack(
        (
            1.25 + 0.07 * np.arange(length) if y is None else np.full(length, y),
            2.1 + 0.04 * np.arange(length) if z is None else np.full(length, z),
        )
    ).ravel()
    return p, point


def matrix(p, point, *, sparse=False, **kwargs):
    base = _system(p, point)[0]
    result = _jacobian(p, point, base, sparse, method="analytic", **kwargs)
    return result.toarray() if sparse else result


@pytest.mark.parametrize("length", [1, 7, 17])
@pytest.mark.parametrize(
    "source,dy,dz",
    [
        ("y+2*z", lambda y, z: y * 0 + 1, lambda y, z: z * 0 + 2),
        ("y-z", lambda y, z: y * 0 + 1, lambda y, z: z * 0 - 1),
        ("+y", lambda y, z: y * 0 + 1, lambda y, z: z * 0),
        ("-y", lambda y, z: y * 0 - 1, lambda y, z: z * 0),
        ("y*z", lambda y, z: z, lambda y, z: y),
        ("y/(1+z)", lambda y, z: 1 / (1 + z), lambda y, z: -y / (1 + z) ** 2),
        ("y**a", lambda y, z: 0.7 * y ** (-0.3), lambda y, z: z * 0),
        ("y**z", lambda y, z: z * y ** (z - 1), lambda y, z: y**z * np.log(y)),
        ("(-y)**2", lambda y, z: 2 * y, lambda y, z: z * 0),
        ("exp(y)", lambda y, z: np.exp(y), lambda y, z: z * 0),
        ("log(y)", lambda y, z: 1 / y, lambda y, z: z * 0),
        ("sqrt(y)", lambda y, z: 0.5 / np.sqrt(y), lambda y, z: z * 0),
        ("abs(y-3)", lambda y, z: np.sign(y - 3), lambda y, z: z * 0),
        ("sqrt(x)+3", lambda y, z: y * 0, lambda y, z: z * 0),
    ],
)
def test_every_numeric_operation_matches_closed_form(source, dy, dz, length):
    p, point = fixture(source, length=length)
    y, z = point[::2], point[1::2]
    expected = np.zeros((2 * length, 2 * length))
    for t in range(length):
        expected[2 * t, 2 * t] = 1 - dy(y, z)[t]
        expected[2 * t, 2 * t + 1] = -dz(y, z)[t]
        expected[2 * t + 1, 2 * t] = -0.2
        expected[2 * t + 1, 2 * t + 1] = 1
    for sparse in (False, True):
        np.testing.assert_allclose(
            matrix(p, point, sparse=sparse), expected, atol=2e-14, rtol=2e-14
        )


@pytest.mark.parametrize("mode", ["static", "dynamic", "forecast"])
@pytest.mark.parametrize(
    "source,offsets,weights",
    [
        ("lag(y,2)+lead(z,1)", [-2, 1], [1, 1]),
        ("window_sum(y,-2,1)", [-2, -1, 0, 1], [1, 1, 1, 1]),
        ("window_mean(y,-2,1)", [-2, -1, 0, 1], [0.25] * 4),
        ("poly_lag(y,3,a,b)", [0, -1, -2], [0.7, 0.8, 0.9]),
    ],
)
def test_temporal_offsets_and_static_history_have_exact_sparse_entries(
    mode, source, offsets, weights
):
    if mode == "static" and max(offsets) > 0:
        with pytest.raises(ts.ModelValidationError):
            fixture(source, mode=mode)
        return
    p, point = fixture(source, mode=mode)
    expected = np.eye(len(point))
    for t in range(len(p.index)):
        expected[2 * t + 1, 2 * t] = -0.2
        for offset, weight in zip(offsets, weights):
            if 0 <= t + offset < len(p.index) and not (mode == "static" and offset < 0):
                expected[
                    2 * t,
                    2 * (t + offset)
                    + (1 if source.startswith("lag") and offset == 1 else 0),
                ] -= weight
    np.testing.assert_allclose(matrix(p, point, sparse=True), expected, atol=1e-15)


@pytest.mark.parametrize(
    "transform",
    ["identity", "log", "exp", "difference", "percent_change", "log_difference"],
)
@pytest.mark.parametrize("mode", ["dynamic", "static"])
def test_observation_transforms_differentiate_current_and_previous_levels(
    transform, mode
):
    p, point = fixture(
        "x",
        transform=ts.ObservationTransform(
            transform,
            periods=2
            if transform in {"difference", "percent_change", "log_difference"}
            else 1,
        ),
        mode=mode,
    )
    y = point[::2]
    expected = np.eye(len(point))
    for t in range(len(p.index)):
        previous = y[t - 2] if t >= 2 and mode != "static" else 1.0
        expected[2 * t, 2 * t] = (
            1 / y[t]
            if transform in {"log", "log_difference"}
            else np.exp(y[t])
            if transform == "exp"
            else 100 / previous
            if transform == "percent_change"
            else 1.0
        )
        expected[2 * t + 1, 2 * t] = -0.2
        if (
            t >= 2
            and mode != "static"
            and transform in {"difference", "percent_change", "log_difference"}
        ):
            expected[2 * t, 2 * (t - 2)] = (
                -1
                if transform == "difference"
                else -1 / previous
                if transform == "log_difference"
                else -100 * y[t] / previous**2
            )
    np.testing.assert_allclose(matrix(p, point), expected, atol=2e-13, rtol=2e-15)


@pytest.mark.parametrize(
    "source,value,expected",
    [
        ("y**0", 0.0, 1.0),
        ("y**1", 0.0, 0.0),
        ("y**2", 0.0, 1.0),
        ("0**y", 2.0, 1.0),
        ("sqrt(x)", 0.0, 1.0),
    ],
)
def test_zero_power_and_state_independent_domain_boundaries(source, value, expected):
    p, point = fixture(source, length=1, y=value)
    if source == "sqrt(x)":
        p = replace(p, data={**p.data, "x": 0.0})
    assert matrix(p, point)[0, 0] == expected


@pytest.mark.parametrize(
    "source,value",
    [
        ("abs(y)", 0.0),
        ("sqrt(y)", 0.0),
        ("y**1.5", 0.0),
        ("(-2)**y", 2.0),
        ("0**y", 0.0),
    ],
)
def test_nondifferentiable_elementary_operations_are_rejected(source, value):
    p, point = fixture(source, length=1, y=value)
    with pytest.raises(ts.DomainError, match="analytic Jacobian not certified"):
        matrix(p, point)


def branched(condition, *, fallback="error", expression="2*y", y=2.0, length=3):
    p, point = fixture(length=length, y=y)
    eq = ts.Equation(
        "y",
        branches=(
            ts.Branch(ts.parse_expression(condition), ts.parse_expression(expression)),
        ),
        fallback=fallback,
    )
    return replace(
        p, model=replace(p.model, equations=(eq, p.model.equations[1]))
    ), point


@pytest.mark.parametrize(
    "condition",
    ["y>2", "y>=2", "y==2", "y!=2", "y<2", "y<=2", "not (y>2)", "(y-2)**2>0"],
)
def test_branch_switches_reject_zero_slope_switches_too(condition):
    p, point = branched(condition, fallback="observed")
    with pytest.raises(ts.DomainError, match="branch comparison"):
        matrix(p, point)


def test_branch_guards_preserve_lazy_reads_fallback_and_fixed_rows():
    p, point = branched(
        "false and log(-y)>0", fallback="observed", expression="log(-y)"
    )
    expected = np.eye(len(point))
    expected[1::2, ::2] = -0.2 * np.eye(len(p.index))
    np.testing.assert_array_equal(matrix(p, point), expected)
    # A fixed path bypasses a state-sensitive boundary and the entire RHS.
    p, point = branched("y>=2", expression="sqrt(-y)")
    p = replace(p, exogenized={"y": ts.Series([2, 2, 2], index=p.index)})
    np.testing.assert_array_equal(matrix(p, point), expected)
    # A kink inside a comparison is harmless away from its switching value.
    p, point = branched("abs(y)>1", y=0.0, fallback="observed")
    np.testing.assert_array_equal(matrix(p, point), expected)


def test_branch_margin_is_explicit_and_exogenous_switches_are_constant():
    p, point = branched("y>1.999999", y=2.0)
    assert matrix(p, point)[0, 0] == -1
    with pytest.raises(ts.DomainError, match="branch comparison"):
        matrix(p, point, boundary_atol=1e-5)
    p, point = branched("x>=2")
    assert matrix(p, point)[0, 0] == -1


@pytest.mark.parametrize("method", ["newton", "trust_region"])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_solver_and_linearization_share_selected_derivative_service(method, backend):
    p, point = fixture("x-0.1*y**2", length=3)
    options = ts.SolverOptions(
        method=method, linear_solver=backend, jacobian="analytic"
    )
    root = ts.solve(p, solver=options)
    expected = (-1 + np.sqrt(1.8)) / 0.2
    np.testing.assert_allclose(root.trajectory["y"].values, expected, atol=1e-8)
    state = np.column_stack(
        [root.trajectory[n].values for n in p.model.endogenous]
    ).ravel()
    linear = StateLinearization.build(p, state, options, EvaluationBudget(20))
    response = linear.responses([ts.Control("x", p.index.first)], EvaluationBudget(20))
    assert response[0, 0] == pytest.approx(1 / (1 + 0.2 * expected), rel=1e-8)


def test_storage_budget_is_enforced_without_dense_global_gradients():
    p, point = fixture("exp(y)", length=17)
    with pytest.raises(ts.ResourceLimitError, match="memory_budget_bytes"):
        matrix(p, point, sparse=True, memory_budget_bytes=100)
    with pytest.raises(ts.ResourceLimitError, match="workspace"):
        matrix(p, point, sparse=True, memory_budget_bytes=2000)


@pytest.mark.parametrize(
    "options",
    [
        {"jacobian": "automatic"},
        {"derivative_boundary_atol": -1.0},
        {"derivative_boundary_atol": True},
        {"derivative_boundary_atol": float("nan")},
        {"derivative_boundary_atol": "small"},
    ],
)
def test_invalid_derivative_configuration_is_diagnostic(options):
    with pytest.raises(ts.ModelValidationError):
        ts.SolverOptions(**options)


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_solver_configuration_round_trips_with_numerical_equivalence(tmp_path, layout):
    p, _ = fixture("x-0.1*y**2", length=3)
    model = ts.Model(
        p.model,
        ts.Dataset(
            {
                name: value
                if isinstance(value, ts.Series)
                else ts.Series(np.full(len(p.index), value), index=p.index)
                for name, value in p.data.items()
            }
        ),
        ts.SolverOptions(jacobian="analytic", derivative_boundary_atol=1e-12),
    )
    path = tmp_path / "model.toml"
    model.to_file(path, layout=layout)
    restored = ts.Model.from_file(path)
    assert restored.solver == model.solver
    np.testing.assert_allclose(
        restored.solve(index=p.index).trajectory["y"].values,
        model.solve(index=p.index).trajectory["y"].values,
        atol=1e-13,
    )


def test_sparse_storage_crosses_batch_boundary_without_global_dense_gradients(
    monkeypatch,
):
    from scipy.sparse import csc_matrix

    p, point = fixture("lag(y,1)+x", length=8201)
    monkeypatch.setattr(
        csc_matrix,
        "toarray",
        lambda *args, **kwargs: pytest.fail("unexpected dense conversion"),
    )
    result = _jacobian(p, point, _system(p, point)[0], True, method="analytic")
    np.testing.assert_array_equal(result.diagonal(), np.ones(len(point)))
    assert result[16400, 16398] == -1
    assert result[1, 0] == pytest.approx(-0.2)
    assert result.nnz == len(p._jacobian_pattern.rows)


def test_memory_bounded_batches_and_changed_parameters_preserve_derivatives():
    p, point = fixture("poly_lag(y,3,a,b)+y**2", length=127)
    first = matrix(p, point, sparse=True, memory_budget_bytes=160_000)
    np.testing.assert_array_equal(first, matrix(p, point, sparse=True))
    changed = replace(p, parameters={"a": 0.1, "b": 0.2})
    difference = matrix(changed, point) - first
    np.testing.assert_allclose(difference[::2, ::2].diagonal(), 0.6, atol=1e-14)
    point = point.copy()
    point[::2] += 0.25
    difference = matrix(changed, point) - matrix(
        changed, point - np.tile([0.25, 0], len(p.index))
    )
    np.testing.assert_allclose(difference[::2, ::2].diagonal(), -0.5, atol=1e-14)


def test_fixed_historical_transform_derivatives_do_not_overflow_unneeded_lag():
    p, point = fixture("x", length=1, transform="log_difference", y=1.0)
    support = p.data["y"].index
    p = replace(
        p, data={**p.data, "y": ts.Series(np.full(len(support), 1e-320), index=support)}
    )
    assert matrix(p, point)[0, 0] == 1


def test_branch_boolean_or_not_and_temporal_conditions_are_lazy():
    p, point = branched("true or log(-y)>0")
    assert matrix(p, point)[0, 0] == -1
    p, point = branched("lag(y,1)>=1", y=2.0)
    # Historical equality is fixed data, not a state switching surface.
    assert matrix(p, point)[0, 0] == -1
    p, point = branched("not (y<=1)", y=2.0)
    assert matrix(p, point)[0, 0] == -1


def test_derivative_overflow_and_original_domain_failures_remain_explicit():
    p, point = fixture("log(y)", length=1, y=1e-320)
    with pytest.raises(ts.DomainError, match="non-finite analytic"):
        matrix(p, point)
    p, point = fixture("1/y", length=1, y=0.0)
    with pytest.raises(ts.DomainError):
        matrix(p, point)


def test_response_and_function_boundary_margins_are_consistent():
    p, point = fixture("log(y)", length=1, y=1e-8)
    with pytest.raises(ts.DomainError, match="boundary"):
        matrix(p, point, boundary_atol=1e-7)

    p, point = fixture("x", length=1, y=1e-8, transform="log")
    with pytest.raises(ts.DomainError, match="boundary"):
        matrix(p, point, boundary_atol=1e-7)


def test_hybrid_uses_differences_only_for_nonsmooth_rows_and_reports_work():
    p, point = fixture("abs(y-1)", length=1, y=1.0)
    # The forward probe is invalid: the shared backward retry must still work.
    variables = (replace(p.model.variables[0], domain=(-10, 1)), *p.model.variables[1:])
    p = replace(p, model=replace(p.model, variables=variables))
    counts = {"equation_evaluations": 0}
    result = _jacobian(p, point, _system(p, point)[0], False, counts, method="hybrid")
    assert result[0, 0] == pytest.approx(2.0)
    assert result[1, 0] == -0.2  # untouched analytic row, rather than a numerical probe
    assert counts["nonsmooth_jacobian_rows"] == 1


def test_selected_fallback_probes_validate_domains_of_other_writers():
    p, point = fixture("abs(z-1)", length=1, y=2.0, z=1.0)
    variables = (
        p.model.variables[0],
        replace(p.model.variables[1], domain=(-10, 1)),
        p.model.variables[2],
    )
    p = replace(p, model=replace(p.model, variables=variables))
    actual = _jacobian(p, point, _system(p, point)[0], False, method="hybrid")
    assert actual[0, 1] == pytest.approx(1.0)


def test_hybrid_can_find_a_smooth_root_from_a_nonsmooth_initial_guess():
    p, point = fixture("x+0.2*abs(y)", length=3)
    p = replace(p, data={**p.data, "x": 1.0})
    solver = ts.SolverOptions(jacobian="hybrid")
    result = ts.solve(p, solver=solver, initial={"y": 0.0, "z": 0.0})
    assert result.success
    np.testing.assert_allclose(result.trajectory["y"].values, 1.25, atol=1e-8)
    assert result.diagnostics["nonsmooth_jacobian_rows"] >= 3
    state = np.column_stack(
        [result.trajectory[n].values for n in p.model.endogenous]
    ).ravel()
    StateLinearization.build(p, state, solver, EvaluationBudget(10))


def test_hybrid_does_not_assert_an_ordinary_response_at_a_nonsmooth_root():
    p, point = fixture("x+0.1*abs(y)", length=1, y=0.0)
    p = replace(p, data={**p.data, "x": 0.0})
    solver = ts.SolverOptions(jacobian="hybrid")
    root = ts.solve(p, solver=solver, initial={"y": 0.0, "z": 0.0})
    assert root.success
    with pytest.raises(ts.DomainError, match="analytic Jacobian not certified"):
        StateLinearization.build(p, np.zeros(2), solver, EvaluationBudget(10))


def test_hybrid_collects_different_boundary_rows_without_double_counting():
    p, point = fixture("abs(y)+sqrt(z)", length=2)
    point = np.array([0.0, 1.0, 1.0, 0.0])
    base = _system(p, point)[0]
    counts = {"equation_evaluations": 0}
    hybrid = _jacobian(p, point, base, False, counts, method="hybrid")
    numeric = _jacobian(p, point, base, False)
    np.testing.assert_array_equal(hybrid[::2], numeric[::2])
    assert counts["nonsmooth_jacobian_rows"] == 2


def test_hybrid_never_hides_an_original_invalid_domain_or_derivative_overflow():
    p, point = fixture("log(y)", length=1, y=0.0)
    with pytest.raises(ts.DomainError):
        _jacobian(p, point, np.zeros(2), False, method="hybrid")
    p, point = fixture("log(y)", length=1, y=1e-320)
    with pytest.raises(ts.DomainError, match="non-finite analytic"):
        _jacobian(p, point, _system(p, point)[0], False, method="hybrid")


@pytest.mark.parametrize("jacobian", ["analytic", "hybrid"])
def test_policy_search_reuses_the_selected_state_derivatives(jacobian):
    p, _ = fixture("x-0.1*y**2", length=1)
    result = ts.search_policy(
        p,
        controls=[ts.Control("x", p.index.first)],
        bounds=([0.1], [4.0]),
        candidates=[[1.0], [2.0], [3.0]],
        objective=ts.parse_expression("y"),
        execution="scalar",
        solver=ts.SolverOptions(jacobian=jacobian),
    )
    assert result.success and result.evaluations == 3
    np.testing.assert_array_equal(result.values, [3.0])
    assert result.objective == pytest.approx((-1 + np.sqrt(2.2)) / 0.2, abs=1e-8)
