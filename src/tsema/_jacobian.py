"""Select and assemble sparse state Jacobians on the shared structural pattern.

Analytic, numerical and hybrid root derivatives retain explicit contracts.
Column coloring depends only on model structure, horizon and simulation mode;
candidate values, probe steps and matrix entries stay run-local.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csc_matrix

from ._array_evaluation import _ArrayCache
from ._simulation_evaluation import _evaluate_rows
from .errors import DomainError, ModelValidationError
from .numerics import FloatArray

if TYPE_CHECKING:
    from .simulation import PreparedProblem


def _indices(values: ArrayLike) -> NDArray[np.int64]:
    """Own integer storage through an immutable buffer."""
    return np.frombuffer(np.asarray(values, dtype=np.int64).tobytes(), dtype=np.int64)


@dataclass(frozen=True, slots=True)
class _ProbeGroup:
    columns: NDArray[np.int64]
    rows: NDArray[np.int64]
    entries: NDArray[np.int64]
    local_rows: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _JacobianPattern:
    """CSC row indices and disjoint-row colored groups, independent of data."""

    rows: NDArray[np.int64]
    starts: NDArray[np.int64]
    groups: tuple[_ProbeGroup, ...]

    def entries_for(
        self, rows: NDArray[np.int64], columns: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Locate labelled pairs in CSC storage without a dense lookup table."""
        low, high = self.starts[columns].copy(), self.starts[columns + 1].copy()
        while np.any(low < high):
            active = low < high
            middle = (low[active] + high[active]) // 2
            right = self.rows[middle] < rows[active]
            low[active] = np.where(right, middle + 1, low[active])
            high[active] = np.where(right, high[active], middle)
        if np.any(low >= self.starts[columns + 1]) or np.any(self.rows[low] != rows):
            raise ModelValidationError(
                "derivative lies outside structural Jacobian pattern"
            )
        return low

    @classmethod
    def build(cls, rowsets: tuple[tuple[int, ...], ...]) -> _JacobianPattern:
        colors: list[list[int]] = []
        row_colors: dict[int, set[int]] = {}
        for column in sorted(range(len(rowsets)), key=lambda j: -len(rowsets[j])):
            forbidden: set[int] = set()
            for row in rowsets[column]:
                forbidden.update(row_colors.get(row, ()))
            color = 0
            while color in forbidden:
                color += 1
            if color == len(colors):
                colors.append([])
            colors[color].append(column)
            for row in rowsets[column]:
                row_colors.setdefault(row, set()).add(color)
        rows = _indices([r for support in rowsets for r in support])
        starts = _indices(np.r_[0, np.cumsum([len(s) for s in rowsets])])
        groups = []
        for columns in colors:
            entries = _indices(
                np.concatenate([np.arange(starts[c], starts[c + 1]) for c in columns])
            )
            selected = _indices(np.sort(rows[entries]))
            groups.append(
                _ProbeGroup(
                    _indices(columns),
                    selected,
                    entries,
                    _indices(np.searchsorted(selected, rows[entries])),
                )
            )
        return cls(rows, starts, tuple(groups))


class _JacobianLookup:
    """Bounded run-local cache of temporal-stencil locations in CSC storage.

    Only integer topology is retained. Values, active regimes and parameters
    never enter this cache; a full budget falls back to the existing lookup.
    """

    def __init__(self, problem: PreparedProblem, budget: int):
        self.pattern = problem._jacobian_pattern
        self.width = len(problem._positions)
        self.length = len(problem.index)
        self.budget = budget
        self.bytes = 0
        self.cache: dict[tuple[int, int, int], tuple[int, NDArray[np.int64]]] = {}

    def entries(
        self, output: int, source: int, shift: int, times: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        if not len(times):
            return np.empty(0, dtype=np.int64)
        key = output, source, shift
        if key not in self.cache:
            first, last = max(0, -shift), min(self.length, self.length - shift)
            if 8 * (last - first) <= self.budget - self.bytes:
                full = np.arange(first, last, dtype=np.int64)
                entries = _indices(
                    self.pattern.entries_for(
                        full * self.width + output, (full + shift) * self.width + source
                    )
                )
                self.cache[key] = first, entries
                self.bytes += entries.nbytes
        if key in self.cache:
            first, entries = self.cache[key]
            return entries[times - first]
        return self.pattern.entries_for(
            times * self.width + output, (times + shift) * self.width + source
        )


class _DifferenceCache(_ArrayCache):
    """Reuse unchanged subtrees only within one finite-difference base point.

    Dependence on any perturbed variable disables reuse at every time/shift.
    This conservative rule also covers lags, leads and lazy branch operands.
    Only unperturbed values enter storage; no probe value can contaminate it.
    """

    def __init__(
        self,
        shared: _ArrayCache,
        dependencies: Mapping[int | str, frozenset[str]],
    ) -> None:
        super().__init__(
            frozenset(key for key in dependencies if isinstance(key, int)),
            shared.length,
            shared.budget,
        )
        self.shared, self.dependencies = shared, dependencies
        self.changed: frozenset[str] = frozenset()

    def get(
        self, key: tuple[int | str, int], positions: NDArray[np.int64]
    ) -> FloatArray | None:
        sources = self.dependencies[key[0]]
        if not sources:
            return self.shared.get(key, positions)
        if sources.isdisjoint(self.changed):
            return super().get(key, positions)
        return None

    def put(
        self,
        key: tuple[int | str, int],
        positions: NDArray[np.int64],
        values: FloatArray,
    ) -> None:
        sources = self.dependencies[key[0]]
        if not sources:
            self.shared.put(key, positions, values)
        elif sources.isdisjoint(self.changed):
            super().put(key, positions, values)


def _jacobian(
    problem: PreparedProblem,
    point: FloatArray,
    base: FloatArray,
    sparse: bool,
    counts: dict[str, int] | None = None,
    scales: FloatArray | None = None,
    *,
    cache: _ArrayCache | None = None,
    method: str = "finite_difference",
    boundary_atol: float = 0.0,
    memory_budget_bytes: int = 256 * 1024**2,
    require_smooth: bool = False,
    lookup: _JacobianLookup | None = None,
) -> FloatArray | csc_matrix:
    """Assemble the selected state Jacobian; never change derivative methods implicitly."""
    if method in {"analytic", "hybrid"}:
        from ._analytic_jacobian import _analytic_jacobian

        return _analytic_jacobian(
            problem,
            point,
            base,
            sparse,
            counts,
            scales,
            boundary_atol,
            memory_budget_bytes,
            cache,
            allow_fallback=method == "hybrid" and not require_smooth,
            lookup=lookup,
        )
    if method != "finite_difference":
        raise ModelValidationError("unknown Jacobian method")
    entries = _difference_values(problem, point, base, counts, scales, cache)
    pattern = problem._jacobian_pattern
    matrix = csc_matrix(
        (entries, pattern.rows, pattern.starts), shape=(len(point), len(point))
    )
    return matrix if sparse else np.asarray(matrix.toarray())


def _difference_values(
    problem: PreparedProblem,
    point: FloatArray,
    base: FloatArray,
    counts: dict[str, int] | None,
    scales: FloatArray | None,
    cache: _ArrayCache | None,
    row_mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Use the same colored difference rule on all rows or an explicit subset."""
    pattern = problem._jacobian_pattern
    assert problem._structure is not None
    probes = (
        _DifferenceCache(cache, problem._structure.state_dependencies)
        if cache is not None and cache.budget and len(problem.index) >= 8
        else None
    )
    names = tuple(problem._positions)

    def probe_cache(columns: NDArray[np.int64]) -> _ArrayCache | None:
        if probes is None:
            return cache
        probes.changed = frozenset(names[int(c) % len(names)] for c in columns)
        return probes

    steps = np.sqrt(np.finfo(float).eps) * np.maximum(
        np.ones_like(point) if scales is None else scales, np.abs(point)
    )
    entries = (
        np.zeros(len(pattern.rows))
        if row_mask is not None
        else np.empty(len(pattern.rows))
    )

    def check_domains(candidate: FloatArray, columns: NDArray[np.int64]) -> None:
        # A selected row need not include the perturbed variable's own writer,
        # which normally performs its domain check in a complete residual.
        names = tuple(problem._positions)
        for column in columns:
            domain = problem._variables[names[column % len(names)]].domain
            if domain is not None and not domain[0] <= candidate[column] <= domain[1]:
                raise DomainError("Jacobian probe is outside its variable domain")

    for original in pattern.groups:
        if row_mask is None:
            group = original
            denominators = None
        else:
            keep = row_mask[pattern.rows[original.entries]]
            if not np.any(keep):
                continue
            selected_entries = original.entries[keep]
            widths = (
                pattern.starts[original.columns + 1] - pattern.starts[original.columns]
            )
            entry_columns = np.repeat(original.columns, widths)[keep]
            selected_rows = np.unique(pattern.rows[selected_entries])
            group = _ProbeGroup(
                np.unique(entry_columns),
                selected_rows,
                selected_entries,
                np.searchsorted(selected_rows, pattern.rows[selected_entries]),
            )
            denominators = steps[entry_columns]
        shifted = point.copy()
        shifted[group.columns] += steps[group.columns]
        try:
            if row_mask is not None:
                check_domains(shifted, group.columns)
            delta = (
                _evaluate_rows(
                    problem,
                    shifted,
                    group.rows,
                    counts,
                    cache=probe_cache(group.columns),
                    targets=False,
                )[0]
                - base[group.rows]
            )
        except DomainError:
            for column in group.columns:
                first, last = pattern.starts[column : column + 2]
                own = np.arange(first, last)
                if row_mask is not None:
                    own = own[row_mask[pattern.rows[own]]]
                local = pattern.rows[own]
                shifted = point.copy()
                shifted[column] += steps[column]
                try:
                    if row_mask is not None:
                        check_domains(shifted, np.asarray([column]))
                    change = (
                        _evaluate_rows(
                            problem,
                            shifted,
                            local,
                            counts,
                            cache=probe_cache(np.asarray([column])),
                            targets=False,
                        )[0]
                        - base[local]
                    )
                except DomainError:
                    shifted[column] = point[column] - steps[column]
                    if row_mask is not None:
                        check_domains(shifted, np.asarray([column]))
                    change = (
                        base[local]
                        - _evaluate_rows(
                            problem,
                            shifted,
                            local,
                            counts,
                            cache=probe_cache(np.asarray([column])),
                            targets=False,
                        )[0]
                    )
                entries[own] = change / steps[column]
            continue
        # CSC entries are contiguous within each column; grouping only changes
        # probe order, never the residual support or the numerical step policy.
        widths = pattern.starts[group.columns + 1] - pattern.starts[group.columns]
        entries[group.entries] = delta[group.local_rows] / (
            np.repeat(steps[group.columns], widths)
            if denominators is None
            else denominators
        )
    return entries
