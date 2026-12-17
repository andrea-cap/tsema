"""Evaluate prepared equation residuals on scalar updates or bounded row batches.

Both execution paths share the canonical expression operations and preserve
branch, boundary, domain and observation-transform contracts. All workspaces
belong to a single candidate trajectory; model structure is immutable.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._array_evaluation import _ROWS, _ArrayCache, _Batch, _read_observed
from .errors import (
    AmbiguousRegime,
    BoundaryError,
    DomainError,
    MissingObservation,
    ModelValidationError,
)
from .evaluation import _read, _TemporalValues
from .numerics import FloatArray, finite_array
from .time import Period

if TYPE_CHECKING:
    from .simulation import PreparedProblem


class _Workspace(_TemporalValues):
    """Read one stacked path, keeping static lags and boundaries observed."""

    def __init__(
        self,
        problem: PreparedProblem,
        point: FloatArray,
        counts: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.problem = problem
        self.counts = counts
        self.point = point.reshape(problem.index.length, len(problem._positions))
        self.positions = problem._positions
        self.origin = problem.index.first.ordinal
        self.period: Period | None = None
        self.period_position = 0

    def read(self, name: str, period: Period | None, shift: int) -> float | bool:
        if name in self.problem.parameters:
            return self.problem.parameters[name]
        assert period is not None
        if period is not self.period:
            self.period_position = self.problem._period_positions[period]
            self.period = period
        i = self.period_position + shift
        if (
            name in self.positions
            and 0 <= i < len(self.point)
            and not (self.problem.mode == "static" and shift < 0)
        ):
            return float(self.point[i, self.positions[name]])
        value = self.problem._observations.get(name)
        if value is None:
            if name in self.positions and not 0 <= i < len(self.point):
                raise BoundaryError(
                    f"missing historical/terminal support for {name!r} at {period.shift(shift)}"
                )
            raise ModelValidationError(
                f"undefined symbol {name!r} at {period.shift(shift)}"
            )
        if isinstance(value, tuple):
            start, observations = value
            position = self.origin + i - start
            if not 0 <= position < len(observations):
                raise BoundaryError(
                    f"missing temporal support for {name!r} at {period}, offset {shift}"
                )
            number = float(observations[position])
        else:
            number = value
        if math.isnan(number):
            raise MissingObservation(f"missing {name!r} at {period}, offset {shift}")
        if not math.isfinite(number):
            raise DomainError(f"non-finite symbol {name!r} at {period}")
        variable = self.problem._variables.get(name)
        if (
            variable is not None
            and variable.domain is not None
            and not variable.domain[0] <= number <= variable.domain[1]
        ):
            raise DomainError(f"observed input {name!r} is outside its variable domain")
        return number


def _row(
    problem: PreparedProblem,
    context: _Workspace,
    name: str,
    period: Period,
    *,
    targets: bool = True,
) -> tuple[float, int, float]:
    """Evaluate one writer; request inverse targets only for fixed-point updates."""
    if context.counts is not None:
        context.counts["equation_evaluations"] += 1
    equation = problem._equations[name]
    current = float(context.read(name, period, 0))
    variable = problem._variables[name]
    if variable.domain and not variable.domain[0] <= current <= variable.domain[1]:
        raise DomainError("candidate is outside its variable domain")
    fixed = problem.exogenized.get(name)
    if (
        fixed is not None
        and fixed.index.first.ordinal
        <= period.ordinal
        < fixed.index.first.ordinal + fixed.index.length
    ):
        target = fixed.at(period)
        return current - target, -2, target
    expression, regime = equation.expression, -1
    assert problem._structure is not None
    plans = problem._structure.scalar_plans
    if equation.branches:
        active = [
            j
            for j, b in enumerate(equation.branches)
            if plans[id(b.when)](context, period, 0)
        ]
        if len(active) > 1:
            raise AmbiguousRegime("overlapping active equation branches")
        if not active:
            if equation.fallback != "observed":
                raise ModelValidationError("no active branch and no observed fallback")
            target = float(_read(name, problem.data, period))
            return current - target, -3, target
        regime = active[0]
        expression = equation.branches[regime].expression
    assert expression is not None
    rhs = float(plans[id(expression)](context, period, 0))
    contribution = problem._ar_contributions.get(name)
    if contribution is not None:
        rhs += float(contribution.values[context.period_position])
    if name in problem.adjustments:
        rhs += float(_read(name, problem.adjustments, period))
    transform = equation.observation_transform
    previous = (
        float(context.read(name, period, -transform.periods))
        if transform.temporal
        else None
    )
    return (
        transform.apply(current, previous=previous) - rhs,
        regime,
        transform.apply(rhs, previous=previous, inverse=True) if targets else 0.0,
    )


class _StateArrays:
    """Resolve state/observation slices without constructing temporary Series."""

    estimated: frozenset[str] = frozenset()

    def __init__(
        self,
        problem: PreparedProblem,
        point: FloatArray,
        counts: dict[str, int] | None,
        cache: _ArrayCache | None = None,
    ) -> None:
        self.problem = problem
        self.cache = cache
        self.index = problem.index
        self.values = _Workspace(problem, point, counts)

    def _observed(
        self, name: str, positions: NDArray[np.int64], shift: int
    ) -> FloatArray:
        """Read inputs already bound to this calendar; diagnose only invalid slices."""
        value = self.problem._observations.get(name)
        if isinstance(value, tuple):
            start, observations = value
            offset = self.values.origin + shift - start
            if -len(self.index) <= offset <= len(observations):
                locations = positions + offset
                if ((locations >= 0) & (locations < len(observations))).all():
                    result = observations[locations]
                    if np.isfinite(result).all():
                        variable = self.problem._variables.get(name)
                        if variable is not None and variable.domain is not None:
                            lo, hi = variable.domain
                            if ((result < lo) | (result > hi)).any():
                                raise DomainError(
                                    f"observed input {name!r} is outside its variable domain"
                                )
                        return result
        # Scalars and invalid support use the same reader as sequential updates.
        # Scalar domains are checked once, then broadcast without per-row work.
        if value is not None and not isinstance(value, tuple):
            scalar = self.values.read(name, self.index.first, shift)
            return np.full(len(positions), float(scalar))
        return np.asarray(
            [self.values.read(name, self.index.at(int(i)), shift) for i in positions]
        )

    def read(self, name: str, positions: NDArray[np.int64], shift: int) -> FloatArray:
        problem = self.problem
        if name in problem.parameters:
            return np.full(len(positions), problem.parameters[name])
        column = problem._positions.get(name)
        if column is None or (problem.mode == "static" and shift < 0):
            return self._observed(name, positions, shift)
        if not -len(self.index) < shift < len(self.index):
            return self._observed(name, positions, shift)
        locations = positions + shift
        inside = (locations >= 0) & (locations < len(self.index))
        if inside.all():
            return self.values.point[locations, column]
        if not inside.any():
            return self._observed(name, positions, shift)
        result = np.empty(len(positions))
        result[inside] = self.values.point[locations[inside], column]
        result[~inside] = self._observed(name, positions[~inside], shift)
        return result


def _vector_row(
    owner: _StateArrays,
    name: str,
    positions: NDArray[np.int64],
    *,
    targets: bool = True,
) -> tuple[FloatArray, NDArray[np.int64], FloatArray]:
    """Evaluate one writer across selected times, preserving lazy branch reads."""
    problem = owner.problem
    equation, variable = problem._equations[name], problem._variables[name]
    current = owner.read(name, positions, 0)
    if variable.domain:
        lo, hi = variable.domain
        if np.any((current < lo) | (current > hi)):
            raise DomainError("candidate is outside its variable domain")
    residual, target = np.empty(len(positions)), np.zeros(len(positions))
    regimes = np.full(len(positions), -1, dtype=np.int64)
    fixed = problem.exogenized.get(name)
    imposed = np.zeros(len(positions), dtype=bool)
    if fixed is not None:
        offset = fixed.index.first.ordinal - problem.index.first.ordinal
        imposed = (positions >= offset) & (positions < offset + len(fixed))
        target[imposed] = fixed.values[positions[imposed] - offset]
        residual[imposed] = current[imposed] - target[imposed]
        regimes[imposed] = -2
    active = ~imposed
    if not np.any(active):
        return residual, regimes, target
    selected = positions[active]
    rhs = np.empty(len(selected))
    batch = _Batch(owner, selected)
    if equation.expression is not None:
        rhs[:] = batch.value(equation.expression)
    else:
        masks = [batch.value(b.when).astype(bool) for b in equation.branches]
        hits = np.sum(masks, axis=0)
        if np.any(hits > 1):
            raise AmbiguousRegime("overlapping active equation branches")
        missing = hits == 0
        if np.any(missing):
            if equation.fallback != "observed":
                raise ModelValidationError("no active branch and no observed fallback")
            slots = np.flatnonzero(active)[missing]
            target[slots] = _read_observed(
                problem.data, problem.index, name, selected[missing], 0
            )
            residual[slots] = current[slots] - target[slots]
            regimes[slots] = -3
        for j, (branch, mask) in enumerate(zip(equation.branches, masks, strict=True)):
            if np.any(mask):
                rhs[mask] = _Batch(owner, selected[mask]).value(branch.expression)
                regimes[np.flatnonzero(active)[mask]] = j
        # Fallback equations impose an observed value without using the transform.
        if np.any(missing):
            active[np.flatnonzero(active)[missing]] = False
            selected, rhs = selected[~missing], rhs[~missing]
    if len(selected):
        contribution = problem._ar_contributions.get(name)
        if contribution is not None:
            rhs += contribution.values[selected]
        if name in problem.adjustments:
            rhs += _read_observed(problem.adjustments, problem.index, name, selected, 0)
        transform = equation.observation_transform
        previous = (
            owner.read(name, selected, -transform.periods)
            if transform.temporal
            else None
        )
        residual[active] = (
            transform._observations(current[active], previous=previous) - rhs
        )
        if targets:
            target[active] = transform._observations(
                rhs, previous=previous, inverse=True
            )
    return residual, regimes, target


def _evaluate_rows(
    problem: PreparedProblem,
    point: FloatArray,
    selected: NDArray[np.int64] | None = None,
    counts: dict[str, int] | None = None,
    *,
    cache: _ArrayCache | None = None,
    targets: bool = True,
) -> tuple[FloatArray, tuple[int, ...], FloatArray]:
    """Evaluate complete or structurally selected rows in their supplied order."""
    owner = _StateArrays(problem, point, counts, cache)
    names, periods = tuple(problem._positions), tuple(problem._period_positions)
    width = len(names)
    size = len(point) if selected is None else len(selected)
    if len(problem.index) < 8:
        chosen = range(len(point)) if selected is None else selected
        rows = [
            _row(
                problem,
                owner.values,
                names[i % width],
                periods[i // width],
                targets=targets,
            )
            for i in chosen
        ]
        return (
            finite_array([r[0] for r in rows], ndim=1),
            tuple(r[1] for r in rows),
            finite_array([r[2] for r in rows], ndim=1) if targets else np.empty(0),
        )
    residual, proposed = np.empty(size), np.empty(size)
    regimes = np.empty(size, dtype=np.int64)
    output_codes = None if selected is None else selected % width
    for j, name in enumerate(names):
        if selected is None:
            slots = np.arange(j, size, width, dtype=np.int64)
            positions = np.arange(len(periods), dtype=np.int64)
        else:
            slots = np.flatnonzero(output_codes == j)
            positions = selected[slots] // width
        for first in range(0, len(slots), _ROWS):
            own, times = slots[first : first + _ROWS], positions[first : first + _ROWS]
            if counts is not None:
                counts["equation_evaluations"] += len(times)
            with np.errstate(
                over="ignore", invalid="ignore", divide="ignore", under="ignore"
            ):
                residual[own], regimes[own], proposed[own] = _vector_row(
                    owner, name, times, targets=targets
                )
    return (
        finite_array(residual, ndim=1),
        tuple(map(int, regimes)),
        finite_array(proposed, ndim=1) if targets else np.empty(0),
    )


def _system(
    problem: PreparedProblem,
    point: FloatArray,
    counts: dict[str, int] | None = None,
    *,
    cache: _ArrayCache | None = None,
    targets: bool = False,
) -> tuple[FloatArray, tuple[int, ...], FloatArray]:
    """Evaluate the original residuals; fixed/fallback rows remain included."""
    if counts is not None:
        counts["residual_evaluations"] += 1
    return _evaluate_rows(problem, point, counts=counts, cache=cache, targets=targets)
