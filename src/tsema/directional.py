"""Estimate one-sided model responses along an explicitly supplied input direction.

Complete, residual-qualified solves approach the baseline along epsilon*d with
epsilon positive. A stabilized numerical quotient is reported, not an ordinary
Jacobian or a proof of differentiability across regimes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._name_selection import select_names
from ._response_inputs import _ParameterPlan, _response_solver
from .errors import (
    ConvergenceError,
    ModelValidationError,
    ResourceLimitError,
    TsemaError,
)
from .evaluation import Value
from .interventions import (
    Control,
    Output,
    _InterventionPlan,
    control_values,
    extract,
)
from .linearization import output_coordinates
from .numerics import FloatArray, _valid_tolerance, finite_array, frozen_array
from .simulation import PreparedProblem, SolveResult, SolverOptions, solve


@dataclass(frozen=True, slots=True)
class DirectionalResponse:
    """Numerical dY/d(epsilon) along the recorded direction, epsilon -> 0+.

    Attributes
    ----------
    outputs : tuple[Output, ...]
        Endogenous outputs identified by variable and period, in result-row order.
    controls : tuple[Control, ...]
        Exogenous inputs or equation adjustments at specified periods,
        in control coordinate order.
    parameters : tuple[str, ...]
        Scalar parameter names in vector order for a parameter direction.
    direction : ndarray
        Requested joint direction in the selected coordinate order.
    actual_direction : ndarray
        Representable coordinate direction used by the final probe.
    steps : ndarray
        Actual positive epsilon values at successive refinement levels.
    estimates : ndarray
        Quotient history with shape (positive steps, requested outputs).
    error : ndarray
        Absolute change between the last two quotient estimates, or infinity
        if only one estimate is available.
    success : bool
        Whether all acceptance conditions for the requested operation were met.
    message : str
        Human-readable numerical outcome or failure reason.
    baseline : SolveResult
        Accepted model solution at the unperturbed inputs and parameters.
    trajectory : SolveResult
        Model solution at the final probe.
    solver : SolverOptions
        Root-solver settings actually used for this calculation.

    Notes
    -----
    Each row in `estimates` contains the quotients from one accepted probe.
    The baseline solution initializes every probe independently. The final
    quotient change in `error` measures numerical stabilization.
    """

    outputs: tuple[Output, ...]
    controls: tuple[Control, ...]
    parameters: tuple[str, ...]
    direction: FloatArray
    actual_direction: FloatArray
    steps: FloatArray
    estimates: FloatArray
    error: FloatArray
    success: bool
    message: str
    baseline: SolveResult
    trajectory: SolveResult
    solver: SolverOptions

    def __post_init__(self) -> None:
        for name in ("outputs", "controls", "parameters"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("direction", "actual_direction", "steps", "estimates", "error"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))

    @property
    def values(self) -> FloatArray:
        """The final one-sided quotient, in output units per unit epsilon."""
        return self.estimates[-1]

    @property
    def regime_changed(self) -> bool:
        """Whether the final positive probe uses a different regime from baseline."""
        return self.trajectory.regimes != self.baseline.regimes


def directional_response(
    problem: PreparedProblem,
    *,
    outputs: Sequence[Output],
    direction: ArrayLike,
    controls: Sequence[Control] | None = None,
    parameters: str | Sequence[str] | None = None,
    step: float = 1e-3,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    direction_rtol: float = 1e-6,
    max_refinements: int = 8,
    constraint_atol: float = 0.0,
    constraint_rtol: float = 1e-12,
    residual_atol: float = 1e-13,
    residual_rtol: float = 1e-13,
    solver: SolverOptions = SolverOptions(),
    initial: Mapping[str, Value] | None = None,
    failure: str = "raise",
) -> DirectionalResponse:
    """Estimate lim(epsilon->0+) [Y(u+epsilon*d)-Y(u)]/epsilon.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    outputs : Sequence[Output]
        Endogenous outputs identified by variable and period, in result-row order.
    direction : array_like
        Literal joint input direction. It is not normalized; positive epsilon
        multiplies this vector.
    controls : Sequence[Control] | None, optional
        Exogenous inputs or equation adjustments at specified periods,
        in control coordinate order. Default is None.
    parameters : str | Sequence[str] | None, optional
        Scalar parameter names to perturb globally, in direction-vector order after
        controls. Default is None.
    step : float, optional
        Positive initial perturbation magnitude for a one-sided response.
        Default is 0.001.
    atol : float, optional
        Nonnegative absolute acceptance tolerance, in the units of the compared
        values. Default is 1e-06.
    rtol : float, optional
        Nonnegative relative acceptance tolerance, applied to the documented
        comparison scale. Default is 0.0001.
    direction_rtol : float, optional
        Tolerance for checking parameter directions against coefficient
        equalities. Default is 1e-06.
    max_refinements : int, optional
        Maximum number of positive-step halvings. Default is 8.
    constraint_atol : float, optional
        Absolute tolerance for path constraint feasibility, in constraint
        units. Default is 0.0.
    constraint_rtol : float, optional
        Relative tolerance applied to each declared path constraint scale.
        Default is 1e-12.
    residual_atol : float, optional
        Absolute tolerance on original equation residuals, in equation units.
        Default is 1e-13.
    residual_rtol : float, optional
        Relative tolerance applied to each declared equation scale. Default is
        1e-13.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    failure : str, optional
        Failure policy: "raise" or "return". Returned failures remain marked
        unsuccessful. Default is 'raise'.

    Returns
    -------
    DirectionalResponse
        One-sided quotient estimates, actual steps, paths and stabilization
        diagnostics.

    Notes
    -----
    Select exactly one coordinate family, controls or scalar parameters.
    The physical direction is never normalized. Parameter directions must be
    tangent to coefficient equalities within the explicit constraint tolerances.
    Steps are halved until three successive quotients agree within atol/rtol
    in the same positive-probe regime, or max_refinements is exhausted.

    direction_rtol bounds the relative rounding error in the actually applied
    direction. Invalid probe domains are not repaired or reversed: reduce step
    or select a feasible direction. Every inner solve must succeed; failure
    controls only an unconverged directional estimate. Finite-step agreement
    does not prove existence of the mathematical directional derivative.
    """
    tolerances = (step, atol, rtol, direction_rtol, constraint_atol, constraint_rtol)
    if any(not _valid_tolerance(v) for v in tolerances) or step == 0:
        raise ModelValidationError(
            "directional steps and tolerances must be finite and nonnegative; step must be positive"
        )
    if (
        type(max_refinements) is not int
        or max_refinements < 2
        or failure not in {"raise", "return"}
    ):
        raise ModelValidationError(
            "directional response requires at least two refinements and failure=raise/return"
        )
    if (controls is None) == (parameters is None):
        raise ModelValidationError("select exactly one of controls or parameters")
    output_coordinates(problem, outputs)
    if 16 * (max_refinements + 1) * len(outputs) > solver.memory_budget_bytes:
        raise ResourceLimitError(
            "directional response history exceeds memory_budget_bytes"
        )
    selected_controls = tuple(controls) if controls is not None else ()
    selected_parameters = (
        select_names(parameters, label="parameters") if parameters is not None else ()
    )
    if controls is not None:
        base = control_values(problem, selected_controls)
        apply = _InterventionPlan.bind(problem, selected_controls).apply
        plan = None
    else:
        plan = _ParameterPlan.bind(problem, selected_parameters, independent=False)
        base = plan.values
        apply = plan.apply
    change = finite_array(direction, ndim=1)
    if change.shape != base.shape or not np.any(change != 0):
        raise ModelValidationError(
            "one finite direction per coordinate, with at least one nonzero component, required"
        )
    if plan is not None:
        plan.check_direction(change, constraint_atol, constraint_rtol)
    moving = change != 0

    def probe_inputs(h: float) -> tuple[FloatArray, FloatArray] | None:
        if h == 0:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = finite_array(base + h * change, ndim=1)
        applied = (candidate - base) / h
        if np.any(candidate[moving] == base[moving]) or np.any(
            np.abs(applied[moving] / change[moving] - 1) > direction_rtol
        ):
            return None
        return candidate, applied

    first_probe = probe_inputs(step)
    if first_probe is None:
        raise ModelValidationError(
            "directional step does not resolve the requested direction; increase step"
        )
    solver = _response_solver(solver, residual_atol, residual_rtol)
    try:
        baseline = solve(problem, solver=solver, initial=initial)
    except TsemaError as exc:
        raise type(exc)(f"directional baseline solve failed: {exc}") from exc
    before = extract(baseline, outputs)
    steps_used = []
    estimates: list[FloatArray] = []
    stable = 0
    previous_regimes = None
    actual_direction = change.copy()
    last = baseline
    error = np.full(len(outputs), np.inf)
    success = False
    message = "directional quotients did not stabilize within max_refinements"
    for refinement in range(max_refinements + 1):
        h = math.ldexp(step, -refinement)
        prepared = first_probe if refinement == 0 else probe_inputs(h)
        if prepared is None:
            message = "floating-point resolution reached before directional quotients stabilized"
            break
        candidate, actual_direction = prepared
        try:
            last = solve(apply(candidate), solver=solver, initial=baseline.trajectory)
        except TsemaError as exc:
            raise type(exc)(f"directional probe failed at step={h:g}: {exc}") from exc
        estimate = finite_array((extract(last, outputs) - before) / h, ndim=1)
        if estimates:
            error = abs(estimate - estimates[-1])
            agrees = np.all(
                error <= atol + rtol * np.maximum(abs(estimate), abs(estimates[-1]))
            )
            stable = stable + 1 if agrees and last.regimes == previous_regimes else 0
        steps_used.append(h)
        estimates.append(estimate)
        previous_regimes = last.regimes
        if stable >= 2:
            success = True
            message = (
                "three successive one-sided quotients agree in the same probe regime"
            )
            break
    result = DirectionalResponse(
        tuple(outputs),
        selected_controls,
        selected_parameters,
        change,
        actual_direction,
        np.asarray(steps_used),
        np.asarray(estimates),
        error,
        success,
        message,
        baseline,
        last,
        solver,
    )
    if not success and failure == "raise":
        raise ConvergenceError(message)
    return result
