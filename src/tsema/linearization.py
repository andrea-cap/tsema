"""Compute local model responses around an accepted trajectory.

State linearizations factor the original residual Jacobian and reuse it for
implicit responses. Probes respect coordinate bounds, active regimes and
explicit evaluation budgets."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ._jacobian import _jacobian
from ._response_inputs import _central_difference, _ParameterPlan, _probe_steps
from ._simulation_evaluation import _evaluate_rows, _system
from .dataset import Dataset
from .errors import ConvergenceError, DomainError, ModelValidationError
from .interventions import (
    Control,
    Output,
    _InterventionPlan,
    control_scales,
    control_values,
)
from .linear_solvers import LinearFactor, factorize, select_backend
from .numerics import FloatArray, finite_array
from .series import Series
from .simulation import PreparedProblem, SolveResult, SolverOptions, solve


@dataclass
class EvaluationBudget:
    """Work-event budget: solve, residual, Jacobian assembly or control probe.

    A state or analytic input-Jacobian assembly is one event; this is not a wall-time or
    individual-equation-evaluation limit. Root solvers retain their own limits.
    """

    limit: int
    used: int = 0

    def charge(self) -> None:
        if self.used >= self.limit:
            raise ConvergenceError("target evaluation budget exceeded")
        self.used += 1


def state_vector(problem: PreparedProblem, result: SolveResult) -> FloatArray:
    """Extract time-major state order, shared by all response consumers."""
    return np.column_stack(
        [result.trajectory[n].values for n in problem.model.endogenous]
    ).ravel()


def state_trajectory(problem: PreparedProblem, point: FloatArray) -> Dataset:
    """Return labelled original-unit states for root acceptance and initialization."""
    return Dataset(
        {
            name: Series(
                point.reshape(len(problem.index), -1)[:, j], index=problem.index
            )
            for j, name in enumerate(problem.model.endogenous)
        }
    )


def output_coordinates(
    problem: PreparedProblem, outputs: Sequence[Output]
) -> np.ndarray:
    """Validate distinct endogenous observation coordinates."""
    if not outputs or len(set(outputs)) != len(outputs):
        raise ModelValidationError("outputs must be nonempty and unique")
    names = problem.model.endogenous
    if any(o.name not in names for o in outputs):
        raise ModelValidationError("target outputs must name endogenous variables")
    return np.asarray(
        [
            problem.index.position(o.period) * len(names) + names.index(o.name)
            for o in outputs
        ]
    )


@dataclass(frozen=True)
class StateLinearization:
    """One original-residual linearization at a specified state and active regime."""

    problem: PreparedProblem
    point: FloatArray
    residual: FloatArray
    regimes: tuple[int, ...]
    factor: LinearFactor
    memory_budget_bytes: int
    input_derivatives: str = "finite_difference"
    derivative_boundary_atol: float = 0.0

    @classmethod
    def build(
        cls,
        problem: PreparedProblem,
        point: FloatArray,
        solver: SolverOptions,
        budget: EvaluationBudget,
    ) -> StateLinearization:
        budget.charge()
        residual, regimes, _ = _system(problem, point)
        if solver.jacobian in {"analytic", "hybrid"}:
            width = len(problem._positions)
            codes = np.asarray(regimes)
            for name, j in problem._positions.items():
                bounds = problem._variables[name].domain
                if bounds:
                    active = codes[j::width] >= -1
                    values = point[j::width]
                    if np.any(active & ((values <= bounds[0]) | (values >= bounds[1]))):
                        raise DomainError(
                            f"analytic Jacobian not certified at state domain boundary for {name!r}"
                        )
        sparse = (
            select_backend(
                len(point),
                backend=solver.linear_solver,
                memory_budget_bytes=solver.memory_budget_bytes,
            )
            == "sparse"
        )
        if not sparse and 8 * point.size**2 > solver.memory_budget_bytes:
            raise ConvergenceError("state Jacobian exceeds configured memory budget")
        scales = np.tile(
            [
                solver.variable_scales.get(n, problem._variables[n].scale)
                for n in problem.model.endogenous
            ],
            len(problem.index),
        )
        budget.charge()
        matrix = _jacobian(
            problem,
            point,
            residual,
            sparse,
            scales=scales,
            method=solver.jacobian,
            boundary_atol=solver.derivative_boundary_atol,
            memory_budget_bytes=solver.memory_budget_bytes,
            require_smooth=True,
        )
        factor = factorize(
            matrix,
            backend="sparse" if sparse else "dense",
            sparse_ordering=solver.sparse_ordering,
        )
        return cls(
            problem,
            point.copy(),
            residual,
            regimes,
            factor,
            solver.memory_budget_bytes,
            solver.input_derivatives,
            solver.derivative_boundary_atol,
        )

    def control_partials(
        self,
        controls: Sequence[Control],
        budget: EvaluationBudget,
        bounds: tuple[FloatArray, FloatArray] | None = None,
        *,
        allow_one_sided: bool = True,
    ) -> FloatArray:
        """Differentiate F at fixed states, respecting bounds, domains and regimes.

        The selected input_derivatives policy evaluates the same original RHS.
        Analytic input partials are certified at the point, without finite probes.
        Adjustments have exact -1 columns. Exogenous probes touch only rows
        present in the full structural incidence graph. A boundary permits a
        local one-sided derivative; probes in different regimes are discarded.
        """
        problem = self.problem
        values = control_values(problem, controls)
        if 2 * self.point.size * len(values) * 8 > self.memory_budget_bytes:
            raise ConvergenceError("implicit response exceeds configured memory budget")
        lower, upper = (
            bounds
            if bounds is not None
            else (np.full(len(values), -np.inf), np.full(len(values), np.inf))
        )
        if self.input_derivatives == "analytic":
            for j, control in enumerate(controls):
                domain = (
                    problem._variables[control.name].domain
                    if control.role == "exo"
                    else None
                )
                lo, hi = lower[j], upper[j]
                if domain:
                    lo, hi = max(lo, domain[0]), min(hi, domain[1])
                if not lo <= values[j] <= hi:
                    raise DomainError(
                        "control value is outside its declared bounds/domain"
                    )
                if not allow_one_sided and not lo < values[j] < hi:
                    raise ModelValidationError(
                        "ordinary input derivative requires an interior coordinate"
                    )
            from ._analytic_partials import _input_partials

            budget.charge()
            return _input_partials(
                problem,
                self.point,
                self.regimes,
                controls=controls,
                boundary_atol=self.derivative_boundary_atol,
                memory_budget_bytes=self.memory_budget_bytes,
            )
        interventions = _InterventionPlan.bind(problem, controls)
        scales = control_scales(problem, controls)
        columns = np.zeros((self.point.size, len(values)))
        names = problem.model.endogenous
        width = len(names)
        periods = tuple(problem.index)
        for j, control in enumerate(controls):
            when = problem.index.position(control.period)
            if control.role == "adjustment":
                row = when * width + names.index(control.name)
                if self.regimes[row] not in {-2, -3}:
                    columns[row, j] = -1
                continue
            variable = problem._variables[control.name]
            lo, hi = lower[j], upper[j]
            if variable.domain:
                lo, hi = max(lo, variable.domain[0]), min(hi, variable.domain[1])
            if not lo <= values[j] <= hi:
                raise DomainError("control value is outside its declared bounds/domain")
            step = np.cbrt(np.finfo(float).eps) * max(scales[j], abs(values[j]))
            plus_step, minus_step = min(step, hi - values[j]), min(step, values[j] - lo)
            if min(plus_step, minus_step) >= step / 2:
                plus_step = minus_step = min(plus_step, minus_step)
            elif plus_step >= minus_step:
                minus_step = 0
            else:
                plus_step = 0
            selected = sorted(
                {
                    t * width + names.index(name)
                    for name in names
                    for offset in problem._analysis.temporal[name].get(control.name, ())
                    if 0 <= (t := when - offset) < len(periods)
                }
            )
            if not selected:
                continue
            active = tuple(self.regimes[row] for row in selected)

            def probe(delta: float) -> tuple[FloatArray, float] | None:
                if delta == 0:
                    return None
                candidate = values.copy()
                candidate[j] += delta
                actual = candidate[j] - values[j]
                if actual == 0:
                    raise ConvergenceError(
                        "control probe is below floating-point resolution"
                    )
                budget.charge()
                try:
                    changed = interventions.apply(candidate)
                    rows = _evaluate_rows(
                        changed,
                        self.point,
                        np.asarray(selected, dtype=np.int64),
                        targets=False,
                    )
                except DomainError:
                    return None
                if rows[1] != active:
                    return None
                return rows[0], actual

            plus, minus = probe(float(plus_step)), probe(float(-minus_step))
            if not allow_one_sided and (plus is None or minus is None):
                raise ModelValidationError(
                    "regime crossing or domain boundary: ordinary derivative is not asserted"
                )
            if plus is not None and minus is not None:
                # Use actual representable steps; they need not be exactly equal.
                hp, hm = plus[1], -minus[1]
                columns[selected, j] = _central_difference(
                    plus[0], minus[0], self.residual[selected], hp, hm
                )
            elif plus is not None:
                columns[selected, j] = (plus[0] - self.residual[selected]) / plus[1]
            elif minus is not None:
                columns[selected, j] = (minus[0] - self.residual[selected]) / minus[1]
            else:
                raise DomainError("no domain-safe stable control derivative")
        return columns

    def responses(
        self,
        controls: Sequence[Control],
        budget: EvaluationBudget,
        bounds: tuple[FloatArray, FloatArray] | None = None,
        *,
        allow_one_sided: bool = True,
    ) -> FloatArray:
        """Solve F_z*S=-F_u for all controls using this same factorization."""
        return -self.factor.solve(
            self.control_partials(
                controls, budget, bounds, allow_one_sided=allow_one_sided
            )
        )

    def parameter_partials(
        self,
        parameters: Sequence[str],
        budget: EvaluationBudget,
        *,
        steps: FloatArray | None = None,
    ) -> FloatArray:
        """Differentiate fixed-state residuals in independent parameter coordinates."""
        plan = _ParameterPlan.bind(self.problem, parameters)
        if 24 * self.point.size * len(plan.names) > self.memory_budget_bytes:
            raise ModelValidationError("parameter response exceeds memory budget")
        if self.input_derivatives == "analytic":
            from ._analytic_partials import _input_partials

            plan.check_interior()
            budget.charge()
            return _input_partials(
                self.problem,
                self.point,
                self.regimes,
                parameters=plan.names,
                boundary_atol=self.derivative_boundary_atol,
                memory_budget_bytes=self.memory_budget_bytes,
            )
        h = _probe_steps(plan.values, steps)
        plan.check_steps(h)
        columns = np.empty((self.point.size, len(plan.names)))
        for j in range(len(plan.names)):
            changed = []
            for sign in (1.0, -1.0):
                values = plan.values.copy()
                values[j] += sign * h[j]
                budget.charge()
                residual, regimes, _ = _system(plan.apply(values), self.point)
                if regimes != self.regimes:
                    raise ModelValidationError(
                        "parameter probe crosses an active regime"
                    )
                changed.append(residual)
            columns[:, j] = _central_difference(
                changed[0],
                changed[1],
                self.residual,
                float((plan.values[j] + h[j]) - plan.values[j]),
                float(plan.values[j] - (plan.values[j] - h[j])),
            )
        return columns


def _response_blocks(
    linear: StateLinearization,
    budget: EvaluationBudget,
    indices: np.ndarray,
    *,
    controls: Sequence[Control] = (),
    parameters: Sequence[str] = (),
    steps: FloatArray | None = None,
    batch_size: int = 32,
    response_method: str = "forward",
    allow_one_sided: bool = False,
) -> Iterator[tuple[slice, FloatArray, FloatArray | None]]:
    """Reuse one factor and bounded input blocks; retain full states only forward.

    Adjoint solves J.T*lambda=C.T for the requested outputs, then returns
    -lambda.T*F_u. It requires certified ordinary derivatives at the caller.
    """
    size = linear.point.size
    count = len(controls) + len(parameters)
    reserved = linear.factor.memory_bytes + 16 * size + 16 * len(indices) * count
    if response_method == "adjoint":
        reserved += 16 * size * len(indices)
    available = linear.memory_budget_bytes - reserved
    width = min(batch_size, available // max(1, 48 * size))
    if width < 1:
        raise ModelValidationError("response workspace exceeds memory_budget_bytes")
    partial_linear = replace(linear, memory_budget_bytes=available)
    adjoint = None
    if response_method == "adjoint":
        selectors = np.zeros((size, len(indices)))
        selectors[indices, np.arange(len(indices))] = 1.0
        budget.charge()
        adjoint = linear.factor.solve(selectors, transpose=True).T
        del selectors
    for first in range(0, count, width):
        columns = slice(first, min(count, first + width))
        partials = (
            partial_linear.control_partials(
                controls[columns], budget, allow_one_sided=allow_one_sided
            )
            if controls
            else partial_linear.parameter_partials(
                parameters[columns],
                budget,
                steps=None if steps is None else steps[columns],
            )
        )
        if adjoint is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                values = finite_array(-adjoint @ partials, ndim=2)
            yield columns, values, None
        else:
            states = -linear.factor.solve(partials)
            yield columns, states[indices], states


def accepted_linearization(
    problem: PreparedProblem,
    result: SolveResult,
    solver: SolverOptions,
    budget: EvaluationBudget,
) -> tuple[SolveResult, StateLinearization]:
    """Polish accepted roots before differentiating an outer objective.

    An inner root can satisfy its tolerance while small outer probes look flat.
    Two local Newton corrections remove that avoidable noise when possible.
    Every correction must decrease the original residual in the same regime,
    and is certified through the public root acceptance path. Failure to
    improve floating-point residuals keeps the previously accepted solution.
    """
    point = state_vector(problem, result)
    linear = StateLinearization.build(problem, point, solver, budget)
    tolerance = np.tile(
        [
            solver.residual_atol
            + solver.residual_rtol * solver.equation_scales.get(n, 1.0)
            for n in problem.model.endogenous
        ],
        len(problem.index),
    )
    for _ in range(2):
        if not np.any(linear.residual):
            break
        direction = linear.factor.solve(-linear.residual)
        candidate = linear.point + direction
        budget.charge()
        try:
            residual, regimes, _ = _system(problem, candidate)
        except DomainError:
            break
        if regimes != linear.regimes or np.linalg.norm(
            residual / tolerance
        ) >= np.linalg.norm(linear.residual / tolerance):
            break
        budget.charge()
        result = solve(
            problem, solver=solver, initial=state_trajectory(problem, candidate)
        )
        linear = StateLinearization.build(
            problem, state_vector(problem, result), solver, budget
        )
    return result, linear
