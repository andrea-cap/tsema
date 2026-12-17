"""Assemble fixed-state control and parameter partials with shared chain rules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ._analytic_jacobian import _row_partials, _workspace_rows
from ._derivatives import _DerivativeBoundary
from ._simulation_evaluation import _StateArrays
from .errors import DomainError, ResourceLimitError
from .numerics import FloatArray

if TYPE_CHECKING:
    from .interventions import Control
    from .simulation import PreparedProblem


def _input_partials(
    problem: PreparedProblem,
    point: FloatArray,
    regimes: tuple[int, ...],
    *,
    controls: Sequence[Control] = (),
    parameters: Sequence[str] = (),
    boundary_atol: float = 0.0,
    memory_budget_bytes: int = 256 * 1024**2,
) -> FloatArray:
    """Hold states, histories and supplied paths fixed; vary declared coordinates."""
    count = len(controls) + len(parameters)
    budget = (memory_budget_bytes - 24 * len(point) * count) // 2
    if budget < 1:
        raise ResourceLimitError("analytic input partials exceed memory_budget_bytes")
    result = np.zeros((len(point), count))
    targets: dict[str, frozenset[int] | None] = {n: None for n in parameters}
    columns: dict[tuple[str, int | None], int] = {
        (n, None): len(controls) + j for j, n in enumerate(parameters)
    }
    codes = np.asarray(regimes, dtype=np.int64)
    width = len(problem._positions)
    for j, control in enumerate(controls):
        time = problem.index.position(control.period)
        if control.role == "adjustment":
            row = time * width + problem._positions[control.name]
            if codes[row] not in {-2, -3}:
                result[row, j] = -1
        else:
            previous = targets.get(control.name) or frozenset()
            targets[control.name] = previous | {time}
            columns[control.name, time] = j
    if not targets:
        return result
    states = _StateArrays(problem, point, None)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for name, writer in problem._positions.items():
            # The temporal topology lists variables, not scalar parameters.
            if not parameters and not set(targets).intersection(
                problem._analysis.temporal[name]
            ):
                continue
            block = _workspace_rows(
                problem, name, budget, extra_references=len(parameters), targets=targets
            )
            for first in range(0, len(problem.index), block):
                times = np.arange(
                    first, min(len(problem.index), first + block), dtype=np.int64
                )
                rows = times * width + writer
                try:
                    partials = _row_partials(
                        states, name, times, codes[rows], boundary_atol, targets
                    )
                except _DerivativeBoundary as exc:
                    raise DomainError(
                        f"input derivative for equation {name!r}: {exc}"
                    ) from exc
                for (source, shift), value in partials.items():
                    if source in parameters:
                        result[rows, columns[source, None]] += value
                    else:
                        for when in targets[source] or ():
                            mask = times + shift == when
                            result[rows[mask], columns[source, when]] += value[mask]
    if not np.isfinite(result).all():
        raise DomainError("non-finite analytic input partials")
    return result
