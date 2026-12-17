"""Original property/metamorphic families, with independent algebraic oracles.

Inputs are freshly generated from recorded seeds, never old model/data fixtures.
SciPy least squares is a secondary numerical comparator; analytic identities
and explicit assembled horizon matrices remain independent acceptance criteria.
"""

import numpy as np
import pytest
from scipy.linalg import lstsq

from tsema import (
    Calendar,
    Equation,
    ModelSpec,
    PeriodIndex,
    Series,
    SolverOptions,
    Variable,
    fit_linear,
    parse_expression,
    prepare,
    solve,
)

pytestmark = pytest.mark.requirement("PM-018", "PM-019", "PM-024", "PM-026", "PM-032")


@pytest.mark.parametrize("seed", range(12))
def test_randomized_ols_and_invertible_reparameterization(seed):
    """Inputs: full-rank designs; expected: SciPy fit and invariant fitted path."""
    rng = np.random.default_rng(19001 + seed)
    x = np.column_stack([np.ones(35), rng.normal(size=(35, 3))])
    y = x @ np.array([1.0, -0.5, 0.8, 2.0]) + rng.normal(scale=0.1, size=35)
    actual = fit_linear(y, x)
    expected = lstsq(x, y, lapack_driver="gelsy")[0]
    np.testing.assert_allclose(actual.coefficients, expected, atol=1e-11, rtol=1e-9)
    transform = np.eye(4) + 0.1 * rng.normal(size=(4, 4))
    changed = fit_linear(y, x @ transform)
    np.testing.assert_allclose(
        transform @ changed.coefficients, actual.coefficients, atol=1e-11
    )
    np.testing.assert_allclose(changed.fitted, actual.fitted, atol=1e-11)
    np.testing.assert_allclose(
        transform @ changed.covariance @ transform.T, actual.covariance, atol=1e-11
    )


@pytest.mark.parametrize("seed", range(6))
def test_randomized_iv_against_explicit_projection(seed):
    """Inputs: well-conditioned X,Z; expected: direct projected normal equations."""
    rng = np.random.default_rng(33107 + seed)
    z = np.column_stack([np.ones(50), rng.normal(size=(50, 3))])
    x = np.column_stack(
        [
            np.ones(50),
            z[:, 1] + 0.2 * rng.normal(size=50),
            z[:, 2] + 0.2 * rng.normal(size=50),
        ]
    )
    y = x @ np.array([2.0, 0.5, -0.3]) + rng.normal(scale=0.2, size=50)
    projection = z @ np.linalg.solve(z.T @ z, z.T)
    expected = np.linalg.solve(x.T @ projection @ x, x.T @ projection @ y)
    result = fit_linear(y, x, instruments=z)
    np.testing.assert_allclose(result.coefficients, expected, atol=1e-11)
    np.testing.assert_allclose(
        result.covariance,
        result.variance * np.linalg.solve(x.T @ projection @ x, np.eye(3)),
        atol=1e-11,
    )


@pytest.mark.parametrize("seed", range(6))
def test_redundant_restrictions_and_response_translation(seed):
    """Inputs: duplicated equality slope=.75; expected: same constrained optimum."""
    rng = np.random.default_rng(92001 + seed)
    x = np.column_stack([np.ones(30), rng.normal(size=(30, 2))])
    y = rng.normal(size=30)
    first = fit_linear(y, x, restrictions=([[0, 1, 0]], [0.75]))
    second = fit_linear(y + 3, x, restrictions=([[0, 1, 0], [0, 7, 0]], [0.75, 5.25]))
    np.testing.assert_allclose(
        second.coefficients, first.coefficients + [3, 0, 0], atol=1e-11
    )
    np.testing.assert_allclose(second.residuals, first.residuals, atol=1e-11)
    assert first.df == second.df == 28


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize("periods", [2, 7, 15])
def test_lag_lead_horizon_against_independently_assembled_matrix(backend, periods):
    """Inputs: .2 lag + .1 lead + forcing; expected: direct tridiagonal solve."""
    index = PeriodIndex(Calendar.fixed(4), start=(2010, 1), length=periods)
    complete = PeriodIndex(index.calendar, start=(2009, 4), length=periods + 2)
    boundary = Series([2] + [0] * periods + [4], index=complete)
    forcing = np.linspace(0.5, 2, periods)
    matrix = np.eye(periods) - 0.2 * np.eye(periods, k=-1) - 0.1 * np.eye(periods, k=1)
    rhs = forcing.copy()
    rhs[0] += 0.2 * 2
    rhs[-1] += 0.1 * 4
    expected = np.linalg.solve(matrix, rhs)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("forcing", "exo")),
        (Equation("y", parse_expression("0.2*lag(y,1)+0.1*lead(y,1)+forcing")),),
    )
    result = solve(
        prepare(
            model, {"y": boundary, "forcing": Series(forcing, index=index)}, index=index
        ),
        solver=SolverOptions(linear_solver=backend),
    )
    np.testing.assert_allclose(result.trajectory["y"].values, expected, atol=1e-8)
    assert np.max(abs(matrix @ result.trajectory["y"].values - rhs)) < 2e-8


@pytest.mark.parametrize("method", ["newton", "gauss_seidel"])
@pytest.mark.parametrize("renamed", [False, True])
def test_nonlinear_manufactured_root_survives_names_and_equation_order(method, renamed):
    """Inputs: contracting two-equation nonlinear system; expected: (1,2)."""
    a, b = ("inventory", "output") if renamed else ("a", "b")
    equations = (
        Equation(a, parse_expression(f"0.1*{b}**2+0.6")),
        Equation(b, parse_expression(f"0.2*{a}**2+1.8")),
    )
    if renamed:
        equations = equations[::-1]
    model = ModelSpec((Variable(a, "endo"), Variable(b, "endo")), equations)
    index = PeriodIndex(Calendar.fixed(1), start=(2012, 1), length=3)
    result = solve(
        prepare(model, {}, index=index),
        initial={a: 0.8, b: 1.8},
        solver=SolverOptions(method=method),
    )
    np.testing.assert_allclose(result.trajectory[a].values, 1, atol=2e-8)
    np.testing.assert_allclose(result.trajectory[b].values, 2, atol=2e-8)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_newton_uses_declared_variable_units_for_differences_and_acceptance(scale):
    """Inputs: the same root in three units; expected: y/scale=2 and accurate J."""
    from tsema.simulation import _jacobian, _system

    index = PeriodIndex(Calendar.fixed(1), start=(2012, 1), length=1)
    model = ModelSpec(
        (Variable("y", "endo", scale=scale),),
        (Equation("y", parse_expression(f"0.5*(y+{4 * scale * scale!r}/y)")),),
    )
    problem = prepare(model, {}, index=index)
    point = np.array([scale])
    jacobian = _jacobian(
        problem, point, _system(problem, point)[0], False, scales=np.array([scale])
    )
    np.testing.assert_allclose(jacobian, [[2.5]], rtol=1e-7)
    options = SolverOptions(
        residual_atol=1e-13 * scale,
        residual_rtol=1e-10,
        step_atol=1e-13 * scale,
        step_rtol=1e-10,
        equation_scales={"y": scale},
        variable_scales={"y": scale},
    )
    result = solve(problem, initial={"y": scale}, solver=options)
    np.testing.assert_allclose(result.trajectory["y"].values / scale, [2], rtol=1e-9)
