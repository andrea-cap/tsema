"""Measure model-output responses to controllable inputs.

Choose implicit differentiation at an accepted root or central differences of
complete model solves. Regime changes, domains and numerical work limits are
checked explicitly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._response_inputs import (
    _central_difference,
    _probe_steps,
    _response_options,
    _response_solver,
)
from ._simulation_evaluation import _system
from .errors import ConvergenceError, ModelValidationError
from .interventions import (
    Control,
    Output,
    _InterventionPlan,
    control_values,
    extract,
)
from .numerics import FloatArray, frozen_array
from .simulation import PreparedProblem, SolverOptions, solve


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    """Labelled output-by-control sensitivities and the method used.

    Attributes
    ----------
    values : ndarray
        Response matrix with shape (outputs, controls), in the requested
        coordinate order.
    outputs : tuple[Output, ...]
        Endogenous outputs identified by variable and period, in result-row order.
    controls : tuple[Control, ...]
        Exogenous inputs or equation adjustments at specified periods,
        in control coordinate order.
    steps : ndarray
        Nominal full-solve perturbations for central responses; zero for
        implicit responses.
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
    steps records nominal full-solve perturbations for method='central'; it is zero for
    implicit responses, which use the accepted state linearization instead.
    solver records the actual root-accuracy and derivative policies used.
    response_method records forward or adjoint linear responses. batch_size is
    the requested maximum number of input columns per workspace; memory limits
    may reduce it. Arrays are immutable snapshots. No ordinary derivative is asserted across
    a detected regime boundary.
    """

    values: FloatArray
    outputs: tuple[Output, ...]
    controls: tuple[Control, ...]
    steps: FloatArray
    method: str = "central"
    solver: SolverOptions = SolverOptions()
    response_method: str = "forward"
    batch_size: int = 32

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "controls", tuple(self.controls))
        object.__setattr__(self, "values", frozen_array(self.values))
        object.__setattr__(self, "steps", frozen_array(self.steps))


def differentiate(
    problem: PreparedProblem,
    *,
    outputs: Sequence[Output],
    controls: Sequence[Control],
    steps: ArrayLike | None = None,
    method: str = "implicit",
    allow_one_sided: bool = False,
    residual_atol: float = 1e-13,
    residual_rtol: float = 1e-13,
    max_evaluations: int = 10000,
    solver: SolverOptions = SolverOptions(),
    response_method: str = "forward",
    batch_size: int = 32,
) -> SensitivityResult:
    """Compute output responses to labelled changes in model controls.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    outputs : Sequence[Output]
        Endogenous outputs identified by variable and period, in result-row order.
    controls : Sequence[Control]
        Exogenous values or equation adjustments at specified periods,
        in response-column order.
    steps : array_like | None, optional
        Positive nominal finite probe sizes in control order. None selects
        numerical steps; fully analytic implicit responses reject explicit
        steps.
    method : str, optional
        Response calculation: "implicit" or full-solve "central" finite
        differences. Default is 'implicit'.
    allow_one_sided : bool, optional
        Permit a one-sided numerical probe satisfying the acceptance criteria when a central probe is
        unavailable. Default is False.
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
    SensitivityResult
        Response matrix with rows in output order and columns in control
        order.

    Notes
    -----
    `method="implicit"` reuses a state factorization for `F_z*S = -F_u`. Explicit
    steps require `method="central"`, which solves complete perturbed systems.
    allow_one_sided=False rejects detected regime crossings as ordinary
    derivatives. residual_atol/rtol tighten the root acceptance used for this
    calculation. max_evaluations counts linearization work after the baseline
    in implicit mode, or complete solves including the baseline in central
    mode; it does not count individual scalar equation calls.
    solver.input_derivatives selects fixed-state numerical or analytic input
    partials. With analytic state and input derivatives, regularity is checked
    at the point; no finite-step extrapolation across nearby regimes is needed.
    response_method="forward" solves input columns in memory-bounded blocks.
    "adjoint" solves transposed equations for the selected outputs and requires
    fully analytic ordinary implicit responses. batch_size caps input columns
    per block; it is not a sample count. Central slopes use actual representable
    positive/negative offsets, even when rounding makes them unequal.
    """
    if (
        not isinstance(method, str)
        or method not in {"implicit", "central"}
        or type(allow_one_sided) is not bool
        or type(max_evaluations) is not int
        or max_evaluations < 1
    ):
        raise ModelValidationError("invalid sensitivity method, tolerance or budget")
    if method == "implicit" and steps is not None:
        raise ModelValidationError("explicit full-solve steps require method=central")
    if method == "central" and allow_one_sided:
        raise ModelValidationError("central responses require two-sided probes")
    from .linearization import output_coordinates

    indices = output_coordinates(problem, outputs)
    base = control_values(problem, controls)
    _response_options(
        solver,
        len(outputs),
        len(base),
        method,
        response_method,
        batch_size,
        allow_one_sided=allow_one_sided,
    )
    fully_analytic = (
        method == "implicit"
        and solver.input_derivatives == "analytic"
        and solver.jacobian in {"analytic", "hybrid"}
    )
    h = np.zeros_like(base) if fully_analytic else _probe_steps(base, steps)
    interventions = _InterventionPlan.bind(problem, controls)
    solver = _response_solver(solver, residual_atol, residual_rtol)
    baseline = solve(problem, solver=solver)
    if method == "implicit":
        from .linearization import (
            EvaluationBudget,
            _response_blocks,
            accepted_linearization,
        )

        budget = EvaluationBudget(max_evaluations)
        _, linear = accepted_linearization(problem, baseline, solver, budget)
        matrix = np.empty((len(outputs), len(controls)))
        for columns, values, states in _response_blocks(
            linear,
            budget,
            indices,
            controls=controls,
            response_method=response_method,
            batch_size=batch_size,
            allow_one_sided=allow_one_sided,
        ):
            matrix[:, columns] = values
            if (
                not fully_analytic
                and not allow_one_sided
                and any(eq.branches for eq in problem.model.equations)
            ):
                assert states is not None
                for local, j in enumerate(range(columns.start, columns.stop)):
                    for sign in [-1.0, 1.0]:
                        budget.charge()
                        candidate = base.copy()
                        candidate[j] += sign * h[j]
                        changed = interventions.apply(candidate)
                        _, regimes, _ = _system(
                            changed, linear.point + sign * h[j] * states[:, local]
                        )
                        if regimes != linear.regimes:
                            raise ModelValidationError(
                                "regime crossing: ordinary derivative is not asserted"
                            )
        return SensitivityResult(
            matrix,
            tuple(outputs),
            tuple(controls),
            np.zeros(len(controls)),
            method="implicit",
            solver=solver,
            response_method=response_method,
            batch_size=batch_size,
        )
    if 1 + 2 * len(base) > max_evaluations:
        raise ConvergenceError("sensitivity full-solve budget exceeded")
    matrix = np.empty((len(outputs), len(controls)))
    before = extract(baseline, outputs)
    for j in range(len(base)):
        plus, minus = base.copy(), base.copy()
        plus[j] += h[j]
        minus[j] -= h[j]
        upper = solve(interventions.apply(plus), solver=solver)
        lower = solve(interventions.apply(minus), solver=solver)
        if upper.regimes != baseline.regimes or lower.regimes != baseline.regimes:
            raise ModelValidationError(
                "regime crossing: ordinary derivative is not asserted"
            )
        matrix[:, j] = _central_difference(
            extract(upper, outputs),
            extract(lower, outputs),
            before,
            float(plus[j] - base[j]),
            float(base[j] - minus[j]),
        )
    return SensitivityResult(
        matrix,
        tuple(outputs),
        tuple(controls),
        h,
        solver=solver,
        response_method=response_method,
        batch_size=batch_size,
    )
