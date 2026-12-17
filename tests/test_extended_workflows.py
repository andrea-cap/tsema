"""Independent analytical checks for explicit roles, inverse roots and fixed paths."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Calendar,
    Control,
    Equation,
    ModelSpec,
    Output,
    PeriodIndex,
    Series,
    ShockSpec,
    SolverOptions,
    Variable,
    parse_expression,
    prepare,
    run_experiment,
    solve,
    target,
    tracking_adjustments,
)
from tsema.errors import ModelValidationError

pytestmark = pytest.mark.requirement("PM-023", "PM-024", "PM-028", "PM-030", "PM-032")


def test_joint_shock_roles_and_provenance_with_exact_moments():
    index = PeriodIndex(Calendar.fixed(1), (2020, 1), 1)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("4*x")),),
    )
    problem = prepare(model, {"x": 1.0}, index=index)
    draws = np.array([[[-1, 2]], [[0, 0]], [[1, -2]]], dtype=float)
    result = run_experiment(
        problem,
        shocks=(ShockSpec(("x",), "exo"), ShockSpec(("y",), "adjustment")),
        samples=3,
        draws=draws,
    )
    np.testing.assert_allclose(result.mean, [4.0])
    np.testing.assert_allclose(result.covariance, [[4.0]])
    assert result.provenance["input"] == "explicit draws"
    assert len(result.provenance["draws_sha256"]) == 64
    with pytest.raises(TypeError):
        result.provenance["samples"] = "0"
    with pytest.raises(ModelValidationError):
        run_experiment(
            problem,
            shocks=(ShockSpec(("x",), "exo"),) * 2,
            samples=3,
            draws=draws,
        )


def test_simultaneous_target_satisfies_original_nonlinear_system():
    index = PeriodIndex(Calendar.fixed(1), (2021, 1), 1)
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
            Equation("y", parse_expression("x**2+0.2*z")),
            Equation("z", parse_expression("0.1*y+w")),
        ),
    )
    problem = prepare(model, {"x": 1.0, "w": 1.0}, index=index)
    result = target(
        problem,
        outputs=[Output(n, index.first) for n in ("y", "z")],
        desired=[4, 3],
        controls=[Control(n, index.first) for n in ("x", "w")],
        method="simultaneous",
        solver=SolverOptions(linear_solver="sparse"),
    )
    assert result.success and result.identification_rank == 2
    np.testing.assert_allclose(result.values, [np.sqrt(3.4), 2.6], rtol=1e-7)
    np.testing.assert_allclose(result.achieved, [4, 3], rtol=1e-7)
    assert np.max(abs(result.trajectory.residuals)) < 1e-7


def test_tracking_fixed_policy_never_overrides_an_imposed_value():
    index = PeriodIndex(Calendar.fixed(1), (2022, 1), 1)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("z", "endo")),
        (Equation("y", parse_expression("2")), Equation("z", parse_expression("3"))),
    )
    problem = prepare(
        model, {}, index=index, exogenized={"z": Series([9], index=index)}
    )
    path = {"y": Series([5], index=index), "z": Series([9], index=index)}
    track = tracking_adjustments(problem, path, fixed="zero")
    assert track["y"].at(index.first) == 3 and track["z"].at(index.first) == 0
    selected = tracking_adjustments(problem, path, outputs=["y"])
    assert tuple(selected) == ("y",)
    with pytest.raises(ModelValidationError):
        tracking_adjustments(
            problem, {**path, "z": Series([10], index=index)}, fixed="zero"
        )


def test_structure_reuse_does_not_reuse_old_data_mode_or_model():
    cal = Calendar.fixed(1)
    index = PeriodIndex(cal, (2001, 1), 2)
    source = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("2*x+lag(y,1)")),),
    )
    data = {
        "x": Series([2, 3, 4], index=PeriodIndex(cal, (2001, 1), 3)),
        "y": Series([1, 100, 100, 100], index=PeriodIndex(cal, (2000, 1), 4)),
    }
    problem = prepare(source, data, index=index)
    np.testing.assert_allclose(solve(problem).trajectory["y"].values, [5, 11])
    np.testing.assert_allclose(
        solve(replace(problem, data={**data, "x": 10.0})).trajectory["y"].values,
        [21, 41],
    )
    np.testing.assert_allclose(
        solve(replace(problem, mode="static")).trajectory["y"].values, [5, 106]
    )
    model = replace(source, equations=(Equation("y", parse_expression("2*x**2")),))
    np.testing.assert_allclose(
        solve(replace(problem, model=model)).trajectory["y"].values, [8, 18]
    )
    np.testing.assert_allclose(
        solve(replace(problem, index=PeriodIndex(cal, (2002, 1), 2)))
        .trajectory["y"]
        .values,
        [106, 114],
    )


def test_instrument_predicates_have_an_explicit_independent_namespace():
    from tsema import PathConstraint, search_policy

    index = PeriodIndex(Calendar.fixed(1), (2023, 1), 1)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("2*x")),),
    )
    problem = prepare(model, {"x": 1.0}, index=index)
    instruments = [Control("y", index.first, role="adjustment")]
    constraint = PathConstraint(
        "admissible",
        parse_expression("y < 1 or y > 3"),
        relation="predicate",
        scope="controls",
    )
    own = search_policy(
        problem,
        controls=instruments,
        bounds=([-1], [3]),
        objective=parse_expression("y"),
        candidates=[[0], [2]],
        constraints=[constraint],
        solver=SolverOptions(linear_solver="sparse"),
    )
    assert own.success and own.values.tolist() == [0.0] and own.objective == 2.0
    with pytest.raises(ModelValidationError):
        search_policy(
            problem,
            controls=instruments,
            bounds=([-1], [3]),
            objective=parse_expression("y"),
            candidates=[[0], [2]],
            constraints=[constraint],
            refine=True,
        )


def test_new_observations_supply_the_correct_structural_ar_history():
    from tsema import ErrorState

    calendar = Calendar.fixed(1)
    history = PeriodIndex(calendar, (2020, 1), 2)
    full = PeriodIndex(calendar, (2020, 1), 3)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("2*x")),),
    )
    observations = {
        "x": Series([1, 2, 3], index=full),
        "y": Series([3, 5], index=history),
    }
    state = ErrorState.from_observations(
        model, observations, output="y", index=history, coefficients=(0.5,)
    )
    np.testing.assert_allclose(state.disturbances.values, [1, 1])
    problem = prepare(
        model,
        observations,
        index=PeriodIndex(calendar, (2022, 1), 1),
        mode="forecast",
        error_state={"y": state},
    )
    assert solve(problem).trajectory["y"].values[0] == pytest.approx(6.5)


@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_streamed_variances_are_identical_without_requiring_full_covariance(mode):
    index = PeriodIndex(Calendar.fixed(1), (2024, 1), 2)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("2*x")),),
    )
    problem = prepare(model, {"x": 1.0}, index=index)
    draws = np.array([[-1, 2], [0, 0], [1, -2]], dtype=float)[:, :, None]
    result = run_experiment(
        problem,
        shocks=ShockSpec(("x",), "exo"),
        samples=3,
        draws=draws,
        covariance_mode=mode,
        solver=SolverOptions(linear_solver="sparse"),
    )
    np.testing.assert_allclose(result.mean, [2, 2])
    np.testing.assert_allclose(result.variance, [4, 16])
    if mode == "full":
        np.testing.assert_allclose(result.covariance, [[4, -8], [-8, 16]])
    else:
        assert result.covariance is None
