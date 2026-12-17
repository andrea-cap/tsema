"""Measure local output responses to scalar model parameters.

Parameter changes apply across the whole horizon. Implicit responses reuse the
accepted state factorization; central responses use complete canonical solves.
Boundaries and active regimes remain part of the derivative contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._response_inputs import (
    _central_difference,
    _ParameterPlan,
    _probe_steps,
    _response_options,
    _response_solver,
)
from ._simulation_evaluation import _system
from .errors import ConvergenceError, ModelValidationError
from .interventions import Output, extract
from .linearization import (
    EvaluationBudget,
    _response_blocks,
    accepted_linearization,
    output_coordinates,
)
from .numerics import FloatArray, frozen_array
from .simulation import PreparedProblem, SolverOptions, solve


@dataclass(frozen=True, slots=True)
class ParameterSensitivity:
    """Output-by-parameter responses, nominal probe steps and effective solver
    policy.

    Attributes
    ----------
    values : ndarray
        Response matrix with shape (outputs, parameters), in the requested
        coordinate order.
    outputs : tuple[Output, ...]
        Endogenous outputs identified by variable and period, in result-row order.
    parameters : tuple[str, ...]
        Scalar parameter names in response-column order.
    steps : ndarray
        Nominal parameter probe sizes in column order; zero when fully analytic
        derivatives need no probes.
    method : str
        Response calculation used: implicit differentiation or central full-solve
        differences.
    solver : SolverOptions
        Root-solver settings actually used for this calculation.
    response_method : str
        Implicit response strategy: "forward" or fully analytic "adjoint".
    batch_size : int
        Maximum number of columns or realizations processed in one numerical
        workspace.

    Notes
    -----
    steps is zero when both state and input derivatives are analytic and no
    finite probes are needed. Otherwise it records the requested numerical probe
    scale; slopes use actual representable offsets. response_method records the
    forward/adjoint choice and batch_size the requested input-block ceiling.
    """

    values: FloatArray
    outputs: tuple[Output, ...]
    parameters: tuple[str, ...]
    steps: FloatArray
    method: str
    solver: SolverOptions = SolverOptions()
    response_method: str = "forward"
    batch_size: int = 32

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "values", frozen_array(self.values))
        object.__setattr__(self, "steps", frozen_array(self.steps))


def differentiate_parameters(
    problem: PreparedProblem,
    *,
    parameters: str | Sequence[str],
    outputs: Sequence[Output],
    method: str = "implicit",
    steps: ArrayLike | None = None,
    residual_atol: float = 1e-13,
    residual_rtol: float = 1e-13,
    max_evaluations: int = 10000,
    solver: SolverOptions = SolverOptions(),
    response_method: str = "forward",
    batch_size: int = 32,
) -> ParameterSensitivity:
    """Differentiate with respect to named scalar parameters at a regular root.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    parameters : str | Sequence[str]
        One scalar parameter name or an ordered sequence of names; independent probes
        must satisfy parameter equalities.
    outputs : Sequence[Output]
        Endogenous outputs identified by variable and period, in result-row order.
    method : str, optional
        Response calculation: "implicit" or full-solve "central" finite
        differences. Default is 'implicit'.
    steps : array_like | None, optional
        Positive nominal finite probe sizes in parameter order. None selects
        numerical steps; fully analytic implicit responses reject explicit
        steps.
    residual_atol : float, optional
        Absolute tolerance on original equation residuals, in equation units.
        Default is 1e-13.
    residual_rtol : float, optional
        Relative tolerance applied to each declared equation scale. Default is
        1e-13.
    max_evaluations : int, optional
        Maximum counted work events for the selected estimator or target
        algorithm. Default is 10000.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    response_method : str, optional
        Implicit response strategy: "forward" or fully analytic "adjoint".
        Default is 'forward'.
    batch_size : int, optional
        Maximum number of columns or realizations processed in one numerical
        workspace. Default is 32.

    Returns
    -------
    ParameterSensitivity
        Response matrix with rows in output order and columns in parameter
        order.

    Notes
    -----
    Each probe changes one parameter globally, holding inputs and AR histories
    fixed. Coefficient equalities involving that coordinate require an explicit
    reparameterization; they are never broken for a probe. Two-sided probes must
    remain in declared bounds and the same regime. max_evaluations counts
    linearization/probe work or complete solves, not scalar equation operations.
    solver.input_derivatives selects numerical or analytic fixed-state partials,
    including derivatives of polynomial-lag weights. Fully analytic implicit
    responses need no steps; supplied steps then raise rather than be ignored.
    Coefficient equalities require reparameterization for independent columns;
    directional_response supports explicitly feasible joint directions instead.
    response_method="forward" solves bounded input-column blocks; "adjoint" uses
    transposed solves for selected outputs and requires fully analytic ordinary
    implicit responses. Both reuse the accepted state factorization. batch_size
    caps columns per block, reduced further when required by the memory budget.
    """
    plan = _ParameterPlan.bind(problem, parameters)
    names, base = plan.names, plan.values
    if (
        not isinstance(method, str)
        or method not in {"implicit", "central"}
        or type(max_evaluations) is not int
        or max_evaluations < 1
    ):
        raise ModelValidationError("invalid parameter sensitivity method/budget")
    fully_analytic = (
        method == "implicit"
        and solver.input_derivatives == "analytic"
        and solver.jacobian in {"analytic", "hybrid"}
    )
    if fully_analytic:
        if steps is not None:
            raise ModelValidationError(
                "explicit steps require numerical input derivatives or method=central"
            )
        plan.check_interior()
        h = np.zeros_like(base)
    else:
        h = _probe_steps(base, steps)
    if not fully_analytic and (
        method == "central"
        or solver.input_derivatives == "finite_difference"
        or steps is not None
    ):
        plan.check_steps(h)
    elif not fully_analytic:
        plan.check_interior()
        declared = {p.name: p for p in problem.model.parameters}
        for j, name in enumerate(names):
            if bounds := declared[name].bounds:
                h[j] = min(h[j], (base[j] - bounds[0]) / 2, (bounds[1] - base[j]) / 2)
        h = _probe_steps(base, h)
    indices = output_coordinates(problem, outputs)
    _response_options(
        solver, len(outputs), len(names), method, response_method, batch_size
    )
    solver = _response_solver(solver, residual_atol, residual_rtol)
    if method == "central" and 1 + 2 * len(names) > max_evaluations:
        raise ConvergenceError("parameter sensitivity full-solve budget exceeded")
    baseline = solve(problem, solver=solver)
    budget = EvaluationBudget(max_evaluations)
    if method == "implicit":
        _, linear = accepted_linearization(problem, baseline, solver, budget)
        values = np.empty((len(outputs), len(names)))
        for columns, result, states in _response_blocks(
            linear,
            budget,
            indices,
            parameters=names,
            steps=h,
            response_method=response_method,
            batch_size=batch_size,
        ):
            values[:, columns] = result
            if not fully_analytic:
                assert states is not None
                for local, j in enumerate(range(columns.start, columns.stop)):
                    for sign in (1.0, -1.0):
                        budget.charge()
                        candidate_values = base.copy()
                        candidate_values[j] += sign * h[j]
                        candidate = plan.apply(candidate_values)
                        if (
                            _system(
                                candidate, linear.point + sign * h[j] * states[:, local]
                            )[1]
                            != linear.regimes
                        ):
                            raise ModelValidationError(
                                "parameter response crosses an active regime"
                            )
    else:
        values = np.empty((len(outputs), len(names)))
        before = extract(baseline, outputs)
        for j in range(len(names)):
            changed = []
            for sign in (1.0, -1.0):
                candidate_values = base.copy()
                candidate_values[j] += sign * h[j]
                solved = solve(plan.apply(candidate_values), solver=solver)
                if solved.regimes != baseline.regimes:
                    raise ModelValidationError(
                        "parameter probe crosses an active regime"
                    )
                changed.append(extract(solved, outputs))
            values[:, j] = _central_difference(
                changed[0],
                changed[1],
                before,
                float((base[j] + h[j]) - base[j]),
                float(base[j] - (base[j] - h[j])),
            )
    return ParameterSensitivity(
        values, tuple(outputs), names, h, method, solver, response_method, batch_size
    )
