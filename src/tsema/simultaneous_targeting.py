"""Solve inverse model targets using state linearizations.

The simultaneous Newton method couples target changes with the original model
residuals, using the same labelled coordinates, bounds and acceptance checks
as other targeting services."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ._simulation_evaluation import _system
from .errors import DomainError, IdentificationError
from .interventions import Control, Output, _InterventionPlan, control_values
from .linearization import (
    EvaluationBudget,
    StateLinearization,
    output_coordinates,
    state_trajectory,
    state_vector,
)
from .numerics import FloatArray, rank
from .simulation import PreparedProblem, SolveResult, SolverOptions, solve


def simultaneous_target(
    problem: PreparedProblem,
    outputs: Sequence[Output],
    desired: FloatArray,
    controls: Sequence[Control],
    atol: float,
    rtol: float,
    max_evaluations: int,
    solver: SolverOptions,
    rank_rtol: float | None = None,
) -> tuple[FloatArray, int, int, SolveResult]:
    """Use a state factor and small Schur response, preserving all residuals."""
    budget = EvaluationBudget(max_evaluations)
    values = control_values(problem, controls).copy()
    interventions = _InterventionPlan.bind(problem, controls)
    coordinates = output_coordinates(problem, outputs)
    budget.charge()
    baseline = solve(problem, solver=solver)
    point = state_vector(problem, baseline)
    names = problem.model.endogenous
    equation_tolerance = np.tile(
        [
            solver.residual_atol
            + solver.residual_rtol * solver.equation_scales.get(n, 1.0)
            for n in names
        ],
        len(problem.index),
    )
    target_tolerance = atol + rtol * np.maximum(1, abs(desired))
    identification = 0
    previous_regimes = None

    def merit(residual: FloatArray, state: FloatArray) -> float:
        return float(
            np.linalg.norm(
                np.r_[
                    residual / equation_tolerance,
                    (state[coordinates] - desired) / target_tolerance,
                ]
            )
        )

    for _ in range(solver.max_iterations):
        changed = interventions.apply(values)
        linear = StateLinearization.build(
            changed, point, replace(solver, linear_solver="sparse"), budget
        )
        error = point[coordinates] - desired
        small = np.all(abs(error) <= target_tolerance) and np.all(
            abs(linear.residual) <= equation_tolerance
        )
        if (
            small
            and identification == len(values)
            and (previous_regimes is None or previous_regimes == linear.regimes)
        ):
            break
        sensitivity = linear.responses(controls, budget)
        response = sensitivity[coordinates]
        identification = rank(response, rank_rtol)
        if identification < len(values):
            raise IdentificationError("target Jacobian is rank deficient")
        unconstrained = linear.factor.solve(-linear.residual)
        control_step = np.linalg.solve(response, -error - unconstrained[coordinates])
        state_step = unconstrained + sensitivity @ control_step
        if small:
            previous_regimes = linear.regimes
            continue
        before = merit(linear.residual, point)
        for reduction in range(26):
            alpha = 0.5**reduction
            candidate_values, candidate_point = (
                values + alpha * control_step,
                point + alpha * state_step,
            )
            budget.charge()
            try:
                candidate_problem = interventions.apply(candidate_values)
                residual = _system(candidate_problem, candidate_point)[0]
            except DomainError:
                continue
            if merit(residual, candidate_point) <= (1 - 1e-4 * alpha) * before:
                values, point = candidate_values, candidate_point
                break
        else:
            break
        previous_regimes = linear.regimes
    changed = interventions.apply(values)
    budget.charge()
    final = solve(changed, solver=solver, initial=state_trajectory(changed, point))
    return values, budget.used, identification, final
