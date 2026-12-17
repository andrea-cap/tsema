"""Evaluate canonical expressions and affine designs on labelled array batches.

Observed structure and symbols are checked once per used expression. Bounded row
batches keep temporary arrays independent of the full sample size; runtime
reads and arithmetic retain finite-domain and temporal-boundary checks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .errors import ModelValidationError
from .evaluation import _ARITHMETIC, _COMPARISONS, Value, _read, _run, _symbols
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    ExpressionLimits,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    validate_expression,
    window_bounds,
)
from .numerics import FloatArray
from .series import Series
from .time import PeriodIndex

_ROWS = 8192
_CACHE_BYTES = 8 * 1024**2
_OPERATORS: dict[str, Callable[[FloatArray, FloatArray], ArrayLike]] = {
    **_ARITHMETIC,
    **_COMPARISONS,
    "**": np.power,
}
_FUNCTIONS: dict[str, Callable[[FloatArray], ArrayLike]] = {
    "abs": np.abs,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
}


class _Accumulator:
    """Neumaier summation across arrays without stacking a lag window."""

    def __init__(self, size: int) -> None:
        self.total, self.correction = np.zeros(size), np.zeros(size)

    def add(self, value: FloatArray) -> None:
        updated = self.total + value
        self.correction += np.where(
            np.abs(self.total) >= np.abs(value),
            (self.total - updated) + value,
            (value - updated) + self.total,
        )
        self.total = updated

    def result(self) -> FloatArray:
        return self.total + self.correction


def _sum(vectors: Iterable[FloatArray], size: int) -> FloatArray:
    """Accumulate along time shifts with compensated, O(batch-size) storage."""
    accumulator = _Accumulator(size)
    for value in vectors:
        accumulator.add(value)
    return accumulator.result()


def _read_observed(
    values: Mapping[str, Value],
    index: PeriodIndex,
    name: str,
    positions: NDArray[np.int64],
    shift: int,
) -> FloatArray:
    """Read aligned observations with scalar diagnostics on invalid support."""
    value = values.get(name)
    if isinstance(value, Series) and value.calendar == index.calendar:
        offset = index.first.ordinal - value.index.first.ordinal + shift
        # Check Python integers before converting temporal positions to int64.
        if offset < -len(index) or offset > len(value):
            _read(name, values, index.at(int(positions[0])), shift)
        locations = positions + offset
        bad = (locations < 0) | (locations >= len(value))
        if np.any(bad):
            _read(
                name,
                values,
                index.at(int(positions[np.flatnonzero(bad)[0]])),
                shift,
            )
        result = value.values[locations]
        invalid = ~np.isfinite(result)
        if np.any(invalid):
            _read(
                name,
                values,
                index.at(int(positions[np.flatnonzero(invalid)[0]])),
                shift,
            )
        return result
    scalar = _read(name, values, index.at(int(positions[0])), shift)
    return np.full(len(positions), float(scalar))


class _ArrayCache:
    """Bounded, solve-local values for structurally state-independent subtrees."""

    def __init__(self, independent: frozenset[int], length: int, budget: int) -> None:
        self.independent, self.length, self.budget = independent, length, budget
        self.bytes = 0
        self.entries: dict[
            tuple[int | str, int], tuple[FloatArray, NDArray[np.bool_]]
        ] = {}

    def get(
        self, key: tuple[int | str, int], positions: NDArray[np.int64]
    ) -> FloatArray | None:
        entry = self.entries.get(key)
        if entry is not None and entry[1][positions].all():
            return entry[0][positions]
        return None

    def put(
        self,
        key: tuple[int | str, int],
        positions: NDArray[np.int64],
        values: FloatArray,
    ) -> None:
        entry = self.entries.get(key)
        if entry is None:
            required = self.length * (
                np.dtype(float).itemsize + np.dtype(bool).itemsize
            )
            if self.bytes + required > self.budget:
                return
            entry = np.empty(self.length), np.zeros(self.length, dtype=bool)
            self.entries[key] = entry
            self.bytes += required
        entry[0][positions], entry[1][positions] = values, True


class _ArrayContext(Protocol):
    @property
    def cache(self) -> _ArrayCache | None: ...

    @property
    def values(self) -> Mapping[str, Value]: ...

    @property
    def index(self) -> PeriodIndex: ...

    @property
    def estimated(self) -> frozenset[str]: ...

    def read(
        self, name: str, positions: NDArray[np.int64], shift: int
    ) -> FloatArray: ...


class _ObservedEvaluator:
    """A call-local observed context; no mutable global compilation cache."""

    cache: _ArrayCache | None = None

    def __init__(
        self,
        values: Mapping[str, Value],
        index: PeriodIndex,
        limits: ExpressionLimits,
        estimated: tuple[str, ...] = (),
    ) -> None:
        self.values = dict(values)
        self.index, self.limits = index, limits
        self.estimated = frozenset(estimated)
        self.symbols = _symbols(self.values)
        self.checked: set[int] = set()

    def read(self, name: str, positions: NDArray[np.int64], shift: int) -> FloatArray:
        return _read_observed(self.values, self.index, name, positions, shift)

    def _check(self, expression: Expression) -> None:
        if id(expression) not in self.checked:
            try:
                validate_expression(expression, self.symbols, limits=self.limits)
            except ModelValidationError as exc:
                raise ModelValidationError(
                    f"{exc}; observation sample {self.index.first} to {self.index.last}"
                ) from exc
            self.checked.add(id(expression))

    def evaluate(
        self,
        expression: Expression,
        positions: NDArray[np.int64],
        *,
        shift: int = 0,
    ) -> FloatArray:
        """Read only the selected rows, retaining temporal shifts and lazy predicates."""
        output = np.empty(len(positions))
        if not len(positions):
            return output
        self._check(expression)
        for first in range(0, len(positions), _ROWS):
            part = positions[first : first + _ROWS]
            with np.errstate(
                over="ignore", invalid="ignore", divide="ignore", under="ignore"
            ):
                output[first : first + len(part)] = _Batch(self, part).value(
                    expression, shift
                )
        return output

    def affine(
        self,
        expression: Expression,
        positions: NDArray[np.int64],
        names: tuple[str, ...],
    ) -> tuple[FloatArray, FloatArray]:
        """Return the calibrated offset and exact affine coefficient columns."""
        base, design = np.empty(len(positions)), np.zeros((len(positions), len(names)))
        if not len(positions):
            return base, design
        self._check(expression)
        for first in range(0, len(positions), _ROWS):
            part = positions[first : first + _ROWS]
            batch = _Batch(self, part)
            with np.errstate(
                over="ignore", invalid="ignore", divide="ignore", under="ignore"
            ):
                base[first : first + len(part)] = batch.value(expression)
                coefficients = batch.coefficients(expression)
            for j, name in enumerate(names):
                if name in coefficients:
                    design[first : first + len(part), j] = coefficients[name]
        return base, design


class _Batch:
    def __init__(self, owner: _ArrayContext, positions: NDArray[np.int64]) -> None:
        self.owner, self.positions = owner, positions
        self.cache: dict[tuple[int | str, int], FloatArray] = {}
        self.cache_bytes = 0

    def _read(self, name: str, shift: int) -> FloatArray:
        return self.owner.read(name, self.positions, shift)

    def _finite(self, value: FloatArray, node: Expression, shift: int) -> FloatArray:
        bad = ~np.isfinite(value)
        if bad.any():
            # Use the scalar evaluator for precise domain diagnostics and rare
            # cases where vector arithmetic overflows but scalar math remains finite.
            value = value.copy()
            for j in np.flatnonzero(bad):
                value[j] = float(
                    _run(
                        node,
                        self.owner.values,
                        self.owner.index.at(int(self.positions[j])),
                        shift,
                    )
                )
        return value

    def value(self, node: Expression, shift: int = 0) -> FloatArray:
        key = (node.name if isinstance(node, Reference) else id(node)), shift
        if key in self.cache:
            return self.cache[key]
        shared = self.owner.cache
        independent = shared is not None and id(node) in shared.independent
        if independent and shared is not None:
            stored = shared.get(key, self.positions)
            if stored is not None:
                return stored
        result = self._finite(self._value(node, shift), node, shift)
        if independent and shared is not None and np.isfinite(result).all():
            shared.put(key, self.positions, result)
        if self.cache_bytes + result.nbytes <= _CACHE_BYTES:
            self.cache[key] = result
            self.cache_bytes += result.nbytes
        return result

    def _weights(self, node: PolynomialLag) -> tuple[float, ...]:
        parameters = {}
        for name in node.basis.coefficients:
            value = self.owner.values.get(name)
            if isinstance(value, Series) or type(value) is bool:
                raise ModelValidationError(
                    "polynomial coefficients require real scalar parameters"
                )
            parameters[name] = float(_read(name, self.owner.values, None))
        return node.basis.expand(parameters)

    def _value(self, node: Expression, shift: int) -> FloatArray:
        size = len(self.positions)
        if isinstance(node, Constant):
            return np.full(size, float(node.value))
        if isinstance(node, Reference):
            return self._read(node.name, shift)
        if isinstance(node, Offset):
            return self.value(node.operand, shift + node.steps)
        if isinstance(node, Unary):
            value = self.value(node.operand, shift)
            return np.asarray(
                np.logical_not(value)
                if node.operator == "not"
                else -value
                if node.operator == "-"
                else value,
                dtype=float,
            )
        if isinstance(node, Binary):
            left = self.value(node.left, shift)
            if node.operator in {"and", "or"}:
                active = (
                    left.astype(bool) if node.operator == "and" else ~left.astype(bool)
                )
                result = left.copy()
                if np.any(active):
                    result[active] = _Batch(self.owner, self.positions[active]).value(
                        node.right, shift
                    )
                return result
            return np.asarray(
                _OPERATORS[node.operator](left, self.value(node.right, shift)),
                dtype=float,
            )
        if isinstance(node, PolynomialLag):
            return _sum(
                (
                    weight * self.value(node.operand, shift - j)
                    for j, weight in enumerate(self._weights(node))
                ),
                size,
            )
        if isinstance(node, Call):
            if node.name in {"window_sum", "window_mean"}:
                a, b = window_bounds(node)
                divisor = b - a + 1 if node.name == "window_mean" else 1
                return _sum(
                    (
                        self.value(node.arguments[0], shift + j) / divisor
                        for j in range(a, b + 1)
                    ),
                    size,
                )
            return np.asarray(
                _FUNCTIONS[node.name](self.value(node.arguments[0], shift)), dtype=float
            )
        raise ModelValidationError("unrecognized expression node")

    def coefficients(self, node: Expression, shift: int = 0) -> dict[str, FloatArray]:
        """Propagate exact affine coefficients, without subtracting response offsets."""
        if isinstance(node, Constant):
            return {}
        if isinstance(node, Reference):
            return (
                {node.name: np.ones(len(self.positions))}
                if node.name in self.owner.estimated
                else {}
            )
        if isinstance(node, Offset):
            return self.coefficients(node.operand, shift + node.steps)
        if isinstance(node, Unary):
            sign = -1 if node.operator == "-" else 1
            return {
                n: sign * v for n, v in self.coefficients(node.operand, shift).items()
            }
        if isinstance(node, Binary):
            if node.operator == "**" and isinstance(node.right, Constant):
                if node.right.value == 0:
                    return {}
                if node.right.value == 1:
                    return self.coefficients(node.left, shift)
            left, right = (
                self.coefficients(node.left, shift),
                self.coefficients(node.right, shift),
            )
            if node.operator in {"+", "-"}:
                result = dict(left)
                for name, value in right.items():
                    value = value if node.operator == "+" else -value
                    result[name] = result[name] + value if name in result else value
                return result
            if node.operator == "*":
                if left and right:
                    raise ModelValidationError(
                        "regression must be affine in estimated parameters"
                    )
                return {
                    **{n: v * self.value(node.right, shift) for n, v in left.items()},
                    **{n: self.value(node.left, shift) * v for n, v in right.items()},
                }
            if node.operator == "/" and not right:
                return {n: v / self.value(node.right, shift) for n, v in left.items()}
            if not left and not right:
                return {}
        if isinstance(node, (Call, PolynomialLag)):
            if isinstance(node, Call):
                if node.name not in {"window_sum", "window_mean"}:
                    # Nonlinear calls can only occur in coefficient-free subtrees.
                    if self.coefficients(node.arguments[0], shift):
                        raise ModelValidationError(
                            "regression must be affine in estimated parameters"
                        )
                    return {}
                a, b = window_bounds(node)
                divisor = b - a + 1 if node.name == "window_mean" else 1
                terms = (
                    (self.coefficients(node.arguments[0], shift + j), 1 / divisor)
                    for j in range(a, b + 1)
                )
            else:
                weights = self._weights(node)
                terms = (
                    (self.coefficients(node.operand, shift - j), weight)
                    for j, weight in enumerate(weights)
                )
            # Keep summation order and compensation for each coefficient separately.
            sums: dict[str, _Accumulator] = {}
            for row, weight in terms:
                for name, value in row.items():
                    if name not in sums:
                        sums[name] = _Accumulator(len(self.positions))
                    sums[name].add(weight * value)
            total = {name: accumulator.result() for name, accumulator in sums.items()}
            if isinstance(node, PolynomialLag):
                for k, name in enumerate(node.basis.coefficients):
                    if name in self.owner.estimated:
                        total[name] = _sum(
                            (
                                (
                                    j / (node.basis.length - 1)
                                    if node.basis.length > 1
                                    else 0.0
                                )
                                ** k
                                * self.value(node.operand, shift - j)
                                for j in range(node.basis.length)
                            ),
                            len(self.positions),
                        )
            return total
        raise ModelValidationError("regression must be affine in estimated parameters")
