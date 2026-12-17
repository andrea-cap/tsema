"""Assemble sparse original-residual derivatives from local expression partials.

Fixed and observed fallback rows retain identity derivatives. Temporal response
maps and active branches share the same domain and calendar services as solves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix

from ._array_evaluation import _ROWS, _ArrayCache
from ._derivatives import (
    _DerivativeBatch,
    _DerivativeBoundary,
    _DerivativeTargets,
    _Partials,
)
from ._simulation_evaluation import _evaluate_rows, _StateArrays
from .errors import DomainError, ModelValidationError, ResourceLimitError
from .expressions import Call, PolynomialLag, children, postorder, window_bounds
from .numerics import FloatArray

if TYPE_CHECKING:
    from ._jacobian import _JacobianLookup
    from .simulation import PreparedProblem


def _workspace_rows(
    problem: PreparedProblem,
    name: str,
    budget: int,
    *,
    extra_references: int = 0,
    targets: _DerivativeTargets | None = None,
) -> int:
    """Bound numeric value, dependency and gradient storage per expression batch."""
    size = 1
    for expression in problem._equations[name].expressions():
        counts: dict[int, int] = {}
        for node in postorder(expression, problem.model.limits):
            if isinstance(node, PolynomialLag):
                count = node.basis.length * counts[id(node.operand)]
            elif isinstance(node, Call) and node.name in {"window_sum", "window_mean"}:
                first, last = window_bounds(node)
                count = (last - first + 1) * counts[id(node.arguments[0])]
            else:
                count = sum(counts[id(child)] for child in children(node))
            counts[id(node)] = 1 + count
        size += counts[id(expression)]
    references = extra_references + sum(
        len(offsets)
        for source, offsets in problem._analysis.temporal[name].items()
        if targets is None or source in targets
    )
    # Four buffers per partial cover weighted terms, stable sums and retained
    # gradients; the remaining slots cover values, masks and local chain rules.
    per_row = 8 * size * (4 * references + 16)
    if per_row > budget:
        raise ResourceLimitError(
            "analytic Jacobian expression workspace exceeds memory_budget_bytes"
        )
    # Prefer small blocks, but allow one wide row when the declared budget
    # permits it instead of imposing a second, unchangeable memory ceiling.
    return min(_ROWS, max(1, min(32 * 1024**2, budget) // per_row))


def _row_partials(
    states: _StateArrays,
    name: str,
    times: NDArray[np.int64],
    regimes: NDArray[np.int64],
    boundary_atol: float,
    targets: _DerivativeTargets | None = None,
) -> _Partials:
    """Compute a complete row block before committing any sparse entries."""
    problem = states.problem
    equation = problem._equations[name]
    ordinary = regimes != -2
    if ordinary.any() and equation.branches:
        conditions = _DerivativeBatch(states, times[ordinary], boundary_atol, targets)
        for branch in equation.branches:
            conditions.condition(branch.when)
    fixed = regimes < -1
    result: _Partials = {(name, 0): fixed.astype(float)} if targets is None else {}
    chosen = ~fixed
    if targets is None and chosen.any():
        selected = times[chosen]
        transform = equation.observation_transform
        previous = (
            states.read(name, selected, -transform.periods)
            if transform.temporal
            else None
        )
        current = states.read(name, selected, 0)
        previous_active = (selected >= transform.periods) & (problem.mode != "static")
        if transform.kind in {"log", "log_difference"}:
            boundary = current <= boundary_atol
            if np.any(boundary):
                raise _DerivativeBoundary(
                    selected[boundary],
                    "analytic Jacobian not certified at log response boundary",
                )
        if previous is not None and transform.kind in {
            "log_difference",
            "percent_change",
        }:
            boundary = previous_active & (np.abs(previous) <= boundary_atol)
            if np.any(boundary):
                raise _DerivativeBoundary(
                    selected[boundary],
                    "analytic Jacobian not certified at temporal response boundary",
                )
        own, lag = transform._partials(
            current, previous=previous, previous_active=previous_active
        )
        result[name, 0][chosen] = own
        if lag is not None:
            result[name, -transform.periods] = np.zeros(len(times))
            result[name, -transform.periods][chosen] = lag
    alternatives = (
        ((-1, equation.expression),)
        if equation.expression is not None
        else tuple((k, b.expression) for k, b in enumerate(equation.branches))
    )
    for regime, expression in alternatives:
        mask = regimes == regime
        if expression is None or not mask.any():
            continue
        batch = _DerivativeBatch(states, times[mask], boundary_atol, targets)
        for key, value in batch.partials(expression).items():
            if key not in result:
                result[key] = np.zeros(len(times))
            result[key][mask] -= value
    return result


def _analytic_jacobian(
    problem: PreparedProblem,
    point: FloatArray,
    base: FloatArray,
    sparse: bool,
    counts: dict[str, int] | None,
    scales: FloatArray | None,
    boundary_atol: float,
    memory_budget_bytes: int,
    cache: _ArrayCache | None,
    *,
    allow_fallback: bool = False,
    lookup: _JacobianLookup | None = None,
) -> FloatArray | csc_matrix:
    pattern = problem._jacobian_pattern
    if lookup is not None and lookup.pattern is not pattern:
        raise ModelValidationError("Jacobian lookup belongs to a different structure")
    storage = (24 if allow_fallback else 16) * len(pattern.rows) + (
        0 if sparse else 8 * len(point) ** 2
    )
    budget = (memory_budget_bytes - storage) // 2
    if budget < 1:
        raise ResourceLimitError("analytic Jacobian matrix exceeds memory_budget_bytes")
    _, regimes, _ = _evaluate_rows(
        problem, point, counts=counts, cache=cache, targets=False
    )
    states = _StateArrays(problem, point, None, cache)
    regime_codes = np.asarray(regimes, dtype=np.int64)
    width = len(problem._positions)
    entries = np.zeros(len(pattern.rows))
    fallback_rows = np.zeros(len(point), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for name, j in problem._positions.items():
            block = (
                min(_ROWS, budget // 64)
                if np.all(regime_codes[j::width] == -2)
                else _workspace_rows(problem, name, budget)
            )
            if block < 1:
                raise ResourceLimitError(
                    "analytic Jacobian expression workspace exceeds memory_budget_bytes"
                )
            for first in range(0, len(problem.index), block):
                times = np.arange(
                    first, min(len(problem.index), first + block), dtype=np.int64
                )
                while len(times):
                    rows = times * width + j
                    try:
                        partials = _row_partials(
                            states, name, times, regime_codes[rows], boundary_atol
                        )
                    except _DerivativeBoundary as exc:
                        if not allow_fallback:
                            raise DomainError(f"equation {name!r}: {exc}") from exc
                        bad = np.isin(times, exc.positions)
                        assert bad.any()
                        fallback_rows[rows[bad]] = True
                        times = times[~bad]
                        continue
                    for (source, shift), value in partials.items():
                        if problem.mode == "static" and shift < 0:
                            continue
                        locations = times + shift
                        inside = (locations >= 0) & (locations < len(problem.index))
                        columns = locations[inside] * width + problem._positions[source]
                        own = (
                            pattern.entries_for(rows[inside], columns)
                            if lookup is None
                            else lookup.entries(
                                j, problem._positions[source], shift, times[inside]
                            )
                        )
                        entries[own] += value[inside]
                    break
    if fallback_rows.any():
        from ._jacobian import _difference_values

        values = _difference_values(
            problem, point, base, counts, scales, cache, fallback_rows
        )
        selected = fallback_rows[pattern.rows]
        entries[selected] = values[selected]
        if counts is not None:
            counts["nonsmooth_jacobian_rows"] = counts.get(
                "nonsmooth_jacobian_rows", 0
            ) + int(fallback_rows.sum())
    if not np.isfinite(entries).all():
        raise DomainError("non-finite analytic residual Jacobian")
    matrix = csc_matrix(
        (entries, pattern.rows, pattern.starts), shape=(len(point), len(point))
    )
    return matrix if sparse else np.asarray(matrix.toarray())
