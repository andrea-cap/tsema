"""Find model inputs that meet targets or improve an objective.

Targeting and policy search use labelled controllable coordinates, explicit
bounds and model solutions satisfying the numerical tolerances. Local
optimization and sampled search do not guarantee a global optimum."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, least_squares, minimize

from ._simulation_evaluation import _Workspace
from .errors import (
    ConvergenceError,
    IdentificationError,
    ModelValidationError,
    TsemaError,
)
from .evaluation import Value, _run
from .expressions import Expression, Kind, temporal_references, validate_expression
from .interventions import (
    Control,
    Output,
    _InterventionPlan,
    control_scales,
    control_values,
    extract,
)
from .linearization import (
    EvaluationBudget,
    StateLinearization,
    accepted_linearization,
    output_coordinates,
)
from .model import PathConstraint
from .numerics import FloatArray, finite_array, frozen_array, rank
from .simulation import (
    PreparedProblem,
    SolveResult,
    SolverOptions,
    _affine_context,
    _InitialGuesses,
    solve,
)


@dataclass(frozen=True, slots=True)
class TargetResult:
    """Achieved targets and control values; local minimum is not target
    success.

    Attributes
    ----------
    values : ndarray
        Solved control values in the requested control order.
    achieved : ndarray
        Achieved output values in the requested output order.
    residuals : ndarray
        Achieved minus desired target values, in output order and original output
        units.
    changes : ndarray
        Control changes relative to their baseline values.
    success : bool
        Whether all acceptance conditions for the requested operation were met.
    evaluations : int
        Number of counted numerical work events.
    identification_rank : int
        Numerical rank of the estimated or controlled free directions.
    trajectory : SolveResult
        Accepted model solution at the reported control values.

    """

    values: FloatArray
    achieved: FloatArray
    residuals: FloatArray
    changes: FloatArray
    success: bool
    evaluations: int
    identification_rank: int
    trajectory: SolveResult

    def __post_init__(self) -> None:
        for name in ("values", "achieved", "residuals", "changes"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))


def _bounds(
    bounds: tuple[ArrayLike, ArrayLike] | None, n: int
) -> tuple[FloatArray, FloatArray]:
    """Validate bounded control coordinates; unbounded search is explicit."""
    if bounds is None:
        return np.full(n, -np.inf), np.full(n, np.inf)
    lo, hi = finite_array(bounds[0], ndim=1), finite_array(bounds[1], ndim=1)
    if lo.shape != (n,) or hi.shape != (n,) or np.any(lo >= hi):
        raise ModelValidationError(
            "one strictly ordered bound pair per control required"
        )
    return lo, hi


class _TargetObjective:
    """One cached inverse objective; the optimizer only consumes fun/Jacobian."""

    def __init__(
        self,
        problem: PreparedProblem,
        controls: Sequence[Control],
        outputs: Sequence[Output],
        desired: FloatArray,
        weights: FloatArray,
        bounds: tuple[FloatArray, FloatArray],
        solver: SolverOptions,
        budget: EvaluationBudget,
    ) -> None:
        self.problem, self.controls = problem, controls
        self.outputs, self.desired, self.weights = outputs, desired, weights
        self.bounds, self.solver, self.budget = bounds, solver, budget
        self.interventions = _InterventionPlan.bind(problem, controls)
        self.coordinates = output_coordinates(problem, outputs)
        self.values: FloatArray | None = None
        self.path: SolveResult | None = None
        self.linear: StateLinearization | None = None
        self.response: FloatArray | None = None

    def evaluate(self, values: FloatArray) -> tuple[SolveResult, StateLinearization]:
        if self.values is None or not np.array_equal(values, self.values):
            self.budget.charge()
            changed = self.interventions.apply(values)
            root = solve(changed, solver=self.solver)
            self.path, self.linear = accepted_linearization(
                changed, root, self.solver, self.budget
            )
            self.values, self.response = values.copy(), None
        assert self.path is not None and self.linear is not None
        return self.path, self.linear

    def residual(self, values: FloatArray) -> FloatArray:
        path, _ = self.evaluate(values)
        return (extract(path, self.outputs) - self.desired) * self.weights

    def jacobian(self, values: FloatArray) -> FloatArray:
        _, linear = self.evaluate(values)
        if self.response is None:
            self.response = (
                linear.responses(self.controls, self.budget, self.bounds)[
                    self.coordinates
                ]
                * self.weights[:, None]
            )
        return self.response


def target(
    problem: PreparedProblem,
    *,
    outputs: Sequence[Output],
    desired: ArrayLike,
    controls: Sequence[Control],
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    weights: ArrayLike | None = None,
    atol: float = 1e-9,
    rtol: float = 1e-8,
    max_evaluations: int = 1000,
    solver: SolverOptions = SolverOptions(),
    failure: str = "raise",
    method: str = "auto",
    optimizer_ftol: float = 1e-12,
    optimizer_xtol: float = 1e-12,
    optimizer_gtol: float | None = 1e-12,
    rank_rtol: float | None = None,
) -> TargetResult:
    """Find policy control values that attain the targets within tolerance.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    outputs : Sequence[Output]
        Endogenous outputs identified by variable and period, in result-row order.
    desired : array_like
        Target values in the same order as `outputs`.
    controls : Sequence[Control]
        Exogenous inputs or equation adjustments at specified periods,
        in control coordinate order.
    bounds : tuple[array_like, array_like] | None, optional
        Lower and upper control bounds in control order. None leaves
        controls unbounded. Default is None.
    weights : array_like | None, optional
        Strictly positive target weights in output order; None assigns equal
        weights. Default is None.
    atol : float, optional
        Nonnegative absolute acceptance tolerance, in the units of the compared
        values. Default is 1e-09.
    rtol : float, optional
        Nonnegative relative acceptance tolerance, applied to the documented
        comparison scale. Default is 1e-08.
    max_evaluations : int, optional
        Maximum counted work events for the selected estimator or target
        algorithm. Default is 1000.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    failure : str, optional
        Failure policy: "raise" or "return". Returned failures remain marked
        unsuccessful. Default is 'raise'.
    method : str, optional
        Inverse method: "auto", nested "least_squares" or "simultaneous"
        equations/targets. Default is 'auto'.
    optimizer_ftol : float, optional
        Objective-change tolerance of the local inverse or policy optimizer.
        Default is 1e-12.
    optimizer_xtol : float, optional
        Step tolerance of the local inverse optimizer. Default is 1e-12.
    optimizer_gtol : float | None, optional
        Gradient tolerance of the local optimizer. None disables that stopping
        rule where supported. Default is 1e-12.
    rank_rtol : float | None, optional
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon. Default is None.

    Returns
    -------
    TargetResult
        Achieved target values, controlled values, residuals and the
        corresponding accepted solution path.

    Raises
    ------
    IdentificationError
        If the control response is underdetermined or rank deficient.
    ConvergenceError
        If the work budget is exhausted or a required model solve fails.

    Notes
    -----
    Overdetermined systems use local bounded least squares. Underdetermined or
    rank-deficient problems are rejected, not silently regularized.
    """
    if (
        not np.isfinite(optimizer_ftol + optimizer_xtol)
        or min(optimizer_ftol, optimizer_xtol) <= np.finfo(float).eps
        or (
            optimizer_gtol is not None
            and (
                not np.isfinite(optimizer_gtol) or optimizer_gtol <= np.finfo(float).eps
            )
        )
        or (rank_rtol is not None and (not np.isfinite(rank_rtol) or rank_rtol <= 0))
    ):
        raise ModelValidationError("invalid optimizer or rank tolerances")
    base = control_values(problem, controls)
    wanted = finite_array(desired, ndim=1)
    if wanted.shape != (len(outputs),) or len(outputs) < len(base):
        raise IdentificationError(
            "target dimensions are incompatible or underidentified"
        )
    if (
        failure not in {"raise", "return"}
        or not np.isfinite(atol + rtol)
        or min(atol, rtol) <= 0
        or type(max_evaluations) is not int
        or max_evaluations < 1
    ):
        raise ModelValidationError("invalid target options")
    w = np.ones(len(outputs)) if weights is None else finite_array(weights, ndim=1)
    if w.shape != wanted.shape or np.any(w <= 0):
        raise ModelValidationError("positive weight per target required")
    if method not in {"auto", "least_squares", "simultaneous"}:
        raise ModelValidationError("unknown target method")
    simultaneous = method == "simultaneous" or (
        method == "auto"
        and bounds is None
        and len(outputs) == len(base)
        and len(base) >= 8
        and solver.linear_solver == "sparse"
    )
    if simultaneous:
        if bounds is not None or len(outputs) != len(base):
            raise ModelValidationError(
                "simultaneous targeting requires an unbounded square target system"
            )
        from .simultaneous_targeting import simultaneous_target

        values, count, identification, path = simultaneous_target(
            problem,
            outputs,
            wanted,
            controls,
            atol,
            rtol,
            max_evaluations,
            solver,
            rank_rtol,
        )
        achieved = extract(path, outputs)
        error = achieved - wanted
        success = bool(np.all(abs(error) <= atol + rtol * np.maximum(1, abs(wanted))))
        result = TargetResult(
            values, achieved, error, values - base, success, count, identification, path
        )
        if not success and failure == "raise":
            raise ConvergenceError(
                "simultaneous target solve does not attain every target"
            )
        return result
    lo, hi = _bounds(bounds, len(base))
    budget = EvaluationBudget(max_evaluations)
    objective = _TargetObjective(
        problem, controls, outputs, wanted, w, (lo, hi), solver, budget
    )
    scales = control_scales(problem, controls)

    def physical(values: FloatArray) -> FloatArray:
        return np.clip(values * scales, lo, hi)

    def scaled_jacobian(values: FloatArray) -> FloatArray:
        return objective.jacobian(physical(values)) * scales[None, :]

    def optimize(start: FloatArray, gradient_tolerance: float | None) -> OptimizeResult:
        return least_squares(
            lambda values: objective.residual(physical(values)),
            start,
            jac=scaled_jacobian,
            bounds=(lo / scales, hi / scales),
            x_scale=1.0,
            max_nfev=max_evaluations,
            ftol=optimizer_ftol,
            xtol=optimizer_xtol,
            gtol=gradient_tolerance,
        )

    optimized = optimize(np.clip(base, lo, hi) / scales, optimizer_gtol)
    identification = rank(scaled_jacobian(optimized.x), rank_rtol)
    if identification < len(base):
        raise IdentificationError("target Jacobian is rank deficient")
    values = physical(optimized.x)
    path, _ = objective.evaluate(values)
    achieved = extract(path, outputs)
    error = achieved - wanted
    success = bool(np.all(abs(error) <= atol + rtol * np.maximum(1, abs(wanted))))
    if not success:
        # A small bound-scaled gradient is a constrained-minimum criterion,
        # not evidence that an attainable inverse target has been reached.
        # Continue the same full-rank local problem without that stop rule;
        # both stages share the unchanged work budget and target tolerances.
        optimized = optimize(optimized.x, None)
        identification = rank(scaled_jacobian(optimized.x), rank_rtol)
        if identification < len(base):
            raise IdentificationError("target Jacobian is rank deficient")
        values = physical(optimized.x)
        path, _ = objective.evaluate(values)
        achieved = extract(path, outputs)
        error = achieved - wanted
        success = bool(np.all(abs(error) <= atol + rtol * np.maximum(1, abs(wanted))))

    result = TargetResult(
        values,
        achieved,
        error,
        values - base,
        success,
        budget.used,
        identification,
        path,
    )
    if not success and failure == "raise":
        raise ConvergenceError("bounded local minimum does not attain every target")
    return result


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """Best feasible sampled/local policy, never a global-optimality certificate.

    Attributes
    ----------
    values : ndarray
        Best feasible candidate values in the requested control order.
    objective : float
        Utility at the selected policy; negative infinity if no feasible candidate
        was found.
    success : bool
        Whether all acceptance conditions for the requested operation were met.
    method : str
        Policy search method used: sampled search or the selected local refinement.
    evaluations : int
        Candidate/refinement evaluations, including candidates rejected by
        control-only feasibility checks before a model solve.
    failed_candidates : int
        Number of policy candidates whose model solve failed.
    trajectory : SolveResult | None
        Accepted solution for the selected feasible policy, or None if no candidate
        succeeded.
    warm_start : bool
        Use the last successful root to initialize the next ordered scenario or
        realization. False keeps starts independent.
    """

    values: FloatArray
    objective: float
    success: bool
    method: str
    evaluations: int
    failed_candidates: int
    trajectory: SolveResult | None
    warm_start: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", frozen_array(self.values))


def _path_values(
    problem: PreparedProblem,
    result: SolveResult,
    expression: Expression,
    aggregation: str,
) -> FloatArray:
    """Aggregate a path expression on the full solved context and boundaries."""
    point = np.column_stack(
        [result.trajectory[n].values for n in problem.model.endogenous]
    ).ravel()
    context = _Workspace(problem, point)
    values = np.asarray([float(_run(expression, context, p)) for p in problem.index])
    if aggregation == "each":
        return values
    if aggregation == "sum":
        return np.array([values.sum()])
    if aggregation == "mean":
        return np.array([values.mean()])
    if aggregation == "terminal":
        return values[-1:]
    raise ModelValidationError("unsupported path aggregation")


def _constraint_margins(
    problem: PreparedProblem,
    result: SolveResult | None,
    constraints: Sequence[PathConstraint],
    controls: Sequence[Control],
    atol: float,
    rtol: float,
) -> FloatArray:
    """Use the same units, aggregation and tolerances before or after a solve."""
    margins: list[float] = []
    for constraint in constraints:
        if constraint.scope == "controls":
            context = {**problem.data, **problem.parameters}
            for control in controls:
                if control.role == "adjustment":
                    context[control.name] = problem.adjustments.get(control.name, 0.0)
            values = np.asarray(
                [
                    float(_run(constraint.expression, context, period))
                    for period in problem.index
                ]
            )
            if constraint.aggregation == "terminal":
                values = values[-1:]
            elif constraint.aggregation == "sum":
                values = np.asarray([values.sum()])
            elif constraint.aggregation == "mean":
                values = np.asarray([values.mean()])
        else:
            assert result is not None
            values = _path_values(
                problem, result, constraint.expression, constraint.aggregation
            )
        if constraint.relation == "predicate":
            margins.extend(np.where(values != 0, 1.0, -1.0))
        else:
            tolerance = atol + rtol * constraint.scale
            margins.extend(
                tolerance - abs(values)
                if constraint.relation == "eq"
                else tolerance - values
            )
    return np.asarray(margins)


def search_policy(
    problem: PreparedProblem,
    *,
    controls: Sequence[Control],
    bounds: tuple[ArrayLike, ArrayLike],
    objective: Expression | Callable[[SolveResult, FloatArray], float],
    candidates: ArrayLike | None = None,
    samples: int = 100,
    rng: np.random.Generator | None = None,
    aggregation: str = "sum",
    constraints: Sequence[PathConstraint] | None = None,
    refine: bool = False,
    execution: str = "auto",
    batch_size: int = 64,
    memory_budget_bytes: int = 256 * 1024 * 1024,
    constraint_atol: float = 1e-10,
    constraint_rtol: float = 1e-9,
    optimizer_ftol: float = 1e-12,
    max_iterations: int = 200,
    solver: SolverOptions = SolverOptions(),
    initial: Mapping[str, Value] | None = None,
    warm_start: bool = False,
) -> PolicyResult:
    """Maximize utility over explicit or uniform candidates, optionally SLSQP-
    refined.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    controls : Sequence[Control]
        Exogenous inputs or equation adjustments at specified periods,
        in control coordinate order.
    bounds : tuple[array_like, array_like]
        Finite lower and upper bounds for each control, in control order.
    objective : Expression | Callable[[SolveResult, ndarray], float]
        Utility expression or callable(result, control_values), aggregated
        over the declared horizon.
    candidates : array_like | None, optional
        Explicit policy candidates, with shape (candidates, controls). None
        requests sampling. Default is None.
    samples : int, optional
        Positive number of realizations to generate.
    rng : numpy.random.Generator | None, optional
        Explicit NumPy Generator. Its state advances when draws are generated.
        Default is None.
    aggregation : str, optional
        Combine period values with "sum", "mean" or "terminal"; constraints
        also support "each". Default is 'sum'.
    constraints : Sequence[PathConstraint] | None, optional
        Path constraints to enforce. None uses the constraints declared by the
        model. Default is None.
    refine : bool, optional
        Refine the best sampled feasible candidate with local SLSQP
        optimization. Default is False.
    execution : str, optional
        Execution policy: "auto", "scalar" or "batch". Explicit batch mode
        requires structural eligibility. Default is 'auto'.
    batch_size : int, optional
        Maximum number of columns or realizations processed in one numerical
        workspace. Default is 64.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.
    constraint_atol : float, optional
        Absolute tolerance for path constraint feasibility, in constraint
        units. Default is 1e-10.
    constraint_rtol : float, optional
        Relative tolerance applied to each declared path constraint scale.
        Default is 1e-09.
    optimizer_ftol : float, optional
        Objective-change tolerance of the local inverse or policy optimizer.
        Default is 1e-12.
    max_iterations : int, optional
        Maximum accepted outer iterations; exhaustion does not count as
        convergence. Default is 200.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    warm_start : bool, optional
        Use the last successful root to initialize the next ordered scenario or
        realization. False keeps starts independent. Default is False.

    Returns
    -------
    PolicyResult
        Best feasible sampled or locally refined candidate, with model-solve
        failures counted.

    Notes
    -----
    Constraints are evaluated in declared units and tolerances, both after
    sampling and local refinement. All failed solves are counted explicitly.
    Independent sampled candidates with infeasible control-only constraints
    are rejected before solving. Warm starts and callable objectives preserve
    the complete evaluation sequence. Local refinement retains the complete
    objective and constraint evaluation at each trial point.
    Python callables are trusted application code, unavailable to the DSL.
    By default initial supplies the same independent guess for every candidate;
    it never replaces observations. warm_start=True explicitly reuses the last
    accepted solution in candidate order.
    Failed solves leave that root unchanged. In multiple-equilibrium models,
    this can change both root selection and the chosen policy; the default is
    independent starts. Local refinement uses the best sampled root as a fixed
    common initial guess when warm starts are selected; it never chains optimizer
    probes. Callable objectives receive immutable coordinates.
    Explicit initial guesses or warm starts select scalar execution; execution='batch' rejects
    them instead of silently ignoring the requested initialization.
    """
    starts = _InitialGuesses(initial, warm_start)
    if (initial is not None or warm_start) and execution == "batch":
        raise ModelValidationError(
            "explicit initialization/warm_start requires scalar policy execution"
        )
    if aggregation not in {"sum", "mean", "terminal"}:
        raise ModelValidationError("objective aggregation must be sum/mean/terminal")
    if (
        execution not in {"auto", "scalar", "batch"}
        or type(batch_size) is not int
        or batch_size < 1
        or type(memory_budget_bytes) is not int
        or memory_budget_bytes < 1
        or not np.isfinite(constraint_atol + constraint_rtol + optimizer_ftol)
        or min(constraint_atol, constraint_rtol) < 0
        or optimizer_ftol <= 0
        or type(max_iterations) is not int
        or max_iterations < 1
    ):
        raise ModelValidationError("invalid policy execution or tolerance options")
    base = control_values(problem, controls)
    lo, hi = _bounds(bounds, len(base))
    if candidates is None:
        if (
            not isinstance(rng, np.random.Generator)
            or type(samples) is not int
            or samples < 1
        ):
            raise ModelValidationError(
                "generated candidates require explicit RNG and positive sample count"
            )
        proposals = rng.uniform(lo, hi, size=(samples, len(base)))
    else:
        if rng is not None:
            raise ModelValidationError("explicit candidates do not use a generator")
        proposals = finite_array(candidates, ndim=2)
        if proposals.shape[1] != len(base) or not len(proposals):
            raise ModelValidationError("candidate dimensions do not match controls")
    selected = (
        problem.model.path_constraints if constraints is None else tuple(constraints)
    )
    symbols: dict[str, Kind] = {
        name: "real" for name in (*problem._variables, *problem.parameters)
    }
    if (
        not callable(objective)
        and validate_expression(objective, symbols, limits=problem.model.limits)
        != "real"
    ):
        raise ModelValidationError("objectives must be real-valued")
    for constraint in selected:
        expected = "bool" if constraint.relation == "predicate" else "real"
        if (
            validate_expression(
                constraint.expression, symbols, limits=problem.model.limits
            )
            != expected
        ):
            raise ModelValidationError(
                "constraint expression type disagrees with its relation"
            )
        if constraint.scope == "controls" and set(
            temporal_references(constraint.expression)
        ) - {i.name for i in controls} - set(problem.parameters):
            raise ModelValidationError(
                "control constraints must name selected controls or parameters"
            )
    if refine and any(c.relation == "predicate" for c in selected):
        raise ModelValidationError(
            "predicate constraints require sampling; use real residual constraints for smooth local refinement"
        )
    batch = None
    if execution != "scalar" and initial is None and not warm_start:
        from .affine_batching import affine_batch

        try:
            batch = affine_batch(problem, solver)
        except TsemaError:
            if execution == "batch":
                raise
    if execution == "batch" and batch is None:
        raise ModelValidationError(
            "explicit batch policy requires a globally affine identity system"
        )
    width = batch_size
    if batch is not None:
        width = min(
            width,
            (memory_budget_bytes - batch.memory_bytes)
            // max(1, 8 * (6 * batch.size + 3 * len(batch.coordinates))),
        )
        if width < 1:
            if execution == "batch":
                raise ModelValidationError("policy batch exceeds memory budget")
            batch = None
    affine = (
        _affine_context(problem, solver)
        if batch is None and initial is None and not warm_start
        else None
    )
    cache: dict[bytes, tuple[FloatArray, FloatArray]] = {}
    count, failed = 0, 0
    interventions = _InterventionPlan.bind(problem, controls)

    def assess(
        values: FloatArray, changed: PreparedProblem | None = None
    ) -> tuple[float, FloatArray, SolveResult]:
        nonlocal count, failed
        count += 1
        try:
            if changed is None:
                changed = interventions.apply(values)
            cached = cache.get(values.tobytes())
            result = (
                batch.result(*cached)
                if cached is not None and batch is not None
                else affine.solve(changed)
                if affine is not None
                else solve(changed, solver=solver, initial=starts.guess)
            )
        except TsemaError:
            failed += 1
            raise
        starts.accept(result)
        utility = (
            float(objective(result, frozen_array(values)))
            if callable(objective)
            else float(_path_values(changed, result, objective, aggregation)[0])
        )
        if not np.isfinite(utility):
            raise ModelValidationError("objective must be finite")
        return (
            utility,
            _constraint_margins(
                changed, result, selected, controls, constraint_atol, constraint_rtol
            ),
            result,
        )

    best = None
    best_value = -np.inf
    best_path = None
    # Independent candidates can be discarded before any model evaluation.
    # Warm starts must retain every intermediate root, even if infeasible.
    screening = (
        tuple(c for c in selected if c.scope == "controls")
        if not warm_start and not callable(objective)
        else ()
    )
    for i, values in enumerate(proposals):
        if batch is not None and i % width == 0:
            chunk = proposals[i : i + width]
            inputs = batch.inputs(len(chunk))
            cache.clear()
            for j, control in enumerate(controls):
                column = batch.column(control)
                if column is not None:
                    inputs[column] = chunk[:, j]
            points, valid = batch.solve(inputs)
            for j, proposal in enumerate(chunk):
                if valid[j]:
                    cache[proposal.tobytes()] = (points[:, j], batch.residuals[:, j])
        if np.any(values < lo) or np.any(values > hi):
            continue
        try:
            changed = None
            if screening:
                count += 1
                try:
                    changed = interventions.apply(values)
                except TsemaError:
                    failed += 1
                    continue
                if np.any(
                    _constraint_margins(
                        changed,
                        None,
                        screening,
                        controls,
                        constraint_atol,
                        constraint_rtol,
                    )
                    < 0
                ):
                    continue
                count -= 1  # assess counts the same candidate's model evaluation.
            utility, margins, path = assess(values, changed)
        except TsemaError:
            continue
        if np.all(margins >= 0) and utility > best_value:
            best, best_value, best_path = values.copy(), utility, path
    method = "sampled-best"
    if refine and best is not None:
        if warm_start:
            assert best_path is not None
            # A local optimizer needs a function of its coordinates, rather
            # than an objective that depends on the preceding optimizer probe.
            starts = _InitialGuesses(best_path.trajectory, False)
        try:
            optimized = minimize(
                lambda v: -assess(v)[0],
                best,
                method="SLSQP",
                bounds=list(zip(lo, hi)),
                constraints=({"type": "ineq", "fun": lambda v: assess(v)[1]},)
                if selected
                else (),
                options={"maxiter": max_iterations, "ftol": optimizer_ftol},
            )
            utility, margins, path = assess(optimized.x)
            if np.all(margins >= 0) and utility >= best_value:
                best, best_value, best_path = optimized.x, utility, path
                method = (
                    "local SLSQP refinement; no global guarantee"
                    if optimized.success
                    else "local SLSQP candidate; termination not converged"
                )
        except TsemaError:
            method = "sampled-best; local refinement failed"
    return PolicyResult(
        np.full(len(base), np.nan) if best is None else best,
        best_value,
        best is not None,
        method,
        count,
        failed,
        best_path,
        warm_start,
    )
