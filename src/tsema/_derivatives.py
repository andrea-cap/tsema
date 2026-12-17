"""Differentiate canonical numeric expressions on bounded state-array batches.

Values and domains use the shared array evaluator. Only local chain rules are
added here; references identify labelled state offsets, not dense global vectors.
Boolean predicates are inspected for switching boundaries with lazy reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

from ._array_evaluation import _Batch, _sum
from ._simulation_evaluation import _StateArrays
from .errors import DomainError, ModelValidationError
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    children,
    window_bounds,
)
from .numerics import FloatArray

type _Partials = dict[tuple[str, int], FloatArray]
type _DerivativeTargets = Mapping[str, frozenset[int] | None]


class _DerivativeBoundary(DomainError):
    """A finite residual lacks an ordinary derivative at these selected periods."""

    def __init__(self, positions: NDArray[np.int64], message: str):
        super().__init__(message)
        self.positions = positions


class _DerivativeBatch(_Batch):
    """Forward sparse chain rules, local to one state and selected periods."""

    def __init__(
        self,
        owner: _StateArrays,
        positions: NDArray[np.int64],
        boundary_atol: float,
        targets: _DerivativeTargets | None = None,
    ):
        super().__init__(owner, positions)
        self.state = owner
        self.boundary_atol = boundary_atol
        self.targets = targets
        self.gradients: dict[tuple[int, int], _Partials] = {}
        self.dependencies: dict[tuple[int, int], NDArray[np.bool_]] = {}

    def _reference_mask(self, name: str, shift: int) -> NDArray[np.bool_]:
        problem = self.state.problem
        if self.targets is not None:
            if name not in self.targets:
                return np.zeros(len(self.positions), dtype=bool)
            if name in problem.parameters:
                return np.ones(len(self.positions), dtype=bool)
            return np.isin(self.positions + shift, tuple(self.targets[name] or ()))
        if name not in problem._positions or (problem.mode == "static" and shift < 0):
            return np.zeros(len(self.positions), dtype=bool)
        return (self.positions + shift >= 0) & (
            self.positions + shift < len(problem.index)
        )

    def dependent(self, node: Expression, shift: int = 0) -> NDArray[np.bool_]:
        """Structural dependence, including zero slopes at the current point."""
        key = id(node), shift
        if key not in self.dependencies:
            if isinstance(node, Reference):
                result = self._reference_mask(node.name, shift)
            elif isinstance(node, Offset):
                result = self.dependent(node.operand, shift + node.steps)
            elif isinstance(node, PolynomialLag):
                result = np.zeros(len(self.positions), dtype=bool)
                for j in range(node.basis.length):
                    result |= self.dependent(node.operand, shift - j)
                if self.targets is not None:
                    for coefficient in node.basis.coefficients:
                        result |= self._reference_mask(coefficient, 0)
            elif isinstance(node, Call) and node.name in {"window_sum", "window_mean"}:
                first, last = window_bounds(node)
                result = np.zeros(len(self.positions), dtype=bool)
                for j in range(first, last + 1):
                    result |= self.dependent(node.arguments[0], shift + j)
            else:
                result = np.zeros(len(self.positions), dtype=bool)
                for child in children(node):
                    result |= self.dependent(child, shift)
            self.dependencies[key] = result
        return self.dependencies[key]

    def _boundary(self, mask: NDArray[np.bool_], operation: str) -> None:
        if np.any(mask):
            first = self.owner.index.at(int(self.positions[np.flatnonzero(mask)[0]]))
            raise _DerivativeBoundary(
                self.positions[mask],
                f"analytic Jacobian not certified at {operation} boundary "
                f"at {first} (derivative_boundary_atol={self.boundary_atol})",
            )

    def condition(self, node: Expression, shift: int = 0) -> None:
        """Reject state-sensitive switches; do not inspect short-circuited operands."""
        if isinstance(node, Offset):
            self.condition(node.operand, shift + node.steps)
        elif isinstance(node, Unary):
            self.condition(node.operand, shift)
        elif isinstance(node, Binary):
            if node.operator in {"and", "or"}:
                self.condition(node.left, shift)
                active = self.value(node.left, shift).astype(bool)
                if node.operator == "or":
                    active = ~active
                if np.any(active):
                    _DerivativeBatch(
                        self.state,
                        self.positions[active],
                        self.boundary_atol,
                        self.targets,
                    ).condition(node.right, shift)
            else:
                dependent = self.dependent(node.left, shift) | self.dependent(
                    node.right, shift
                )
                self._boundary(
                    dependent
                    & (
                        np.abs(
                            self.value(node.left, shift) - self.value(node.right, shift)
                        )
                        <= self.boundary_atol
                    ),
                    "branch comparison",
                )

    def _combine(
        self, terms: Iterable[tuple[_Partials, FloatArray | float]]
    ) -> _Partials:
        grouped: dict[tuple[str, int], list[FloatArray]] = {}
        for partials, weight in terms:
            for key, value in partials.items():
                grouped.setdefault(key, []).append(value * weight)
        return {
            key: values[0]
            if len(values) == 1
            else _sum(iter(values), len(self.positions))
            for key, values in grouped.items()
        }

    def partials(self, node: Expression, shift: int = 0) -> _Partials:
        key = id(node), shift
        if key not in self.gradients:
            result = self._partials(node, shift)
            if any(not np.isfinite(value).all() for value in result.values()):
                raise DomainError("non-finite analytic expression derivative")
            self.gradients[key] = result
        return self.gradients[key]

    def _partials(self, node: Expression, shift: int) -> _Partials:
        if isinstance(node, Constant):
            return {}
        if isinstance(node, Reference):
            mask = self._reference_mask(node.name, shift)
            offset = 0 if node.name in self.state.problem.parameters else shift
            return {(node.name, offset): mask.astype(float)} if mask.any() else {}
        if isinstance(node, Offset):
            return self.partials(node.operand, shift + node.steps)
        if isinstance(node, Unary):
            return self._combine(
                (
                    (
                        self.partials(node.operand, shift),
                        -1.0 if node.operator == "-" else 1.0,
                    ),
                )
            )
        if isinstance(node, PolynomialLag):
            result = self._combine(
                (self.partials(node.operand, shift - j), weight)
                for j, weight in enumerate(self._weights(node))
            )
            if self.targets is not None:
                for coefficient in node.basis.coefficients:
                    if coefficient not in self.targets:
                        continue
                    weights = node.basis.expand(
                        {n: float(n == coefficient) for n in node.basis.coefficients}
                    )
                    value = _sum(
                        (
                            w * self.value(node.operand, shift - j)
                            for j, w in enumerate(weights)
                        ),
                        len(self.positions),
                    )
                    key = coefficient, 0
                    result[key] = result[key] + value if key in result else value
            return result
        if isinstance(node, Call):
            if node.name in {"window_sum", "window_mean"}:
                first, last = window_bounds(node)
                divisor = last - first + 1 if node.name == "window_mean" else 1
                return self._combine(
                    (self.partials(node.arguments[0], shift + j), 1.0 / divisor)
                    for j in range(first, last + 1)
                )
            argument = node.arguments[0]
            partials = self.partials(argument, shift)
            if not partials:
                return {}
            value = self.value(argument, shift)
            active = self.dependent(argument, shift)
            slope = np.zeros(len(value))
            if node.name == "abs":
                self._boundary(active & (np.abs(value) <= self.boundary_atol), "abs")
                slope[active] = np.sign(value[active])
            elif node.name == "exp":
                slope[active] = self.value(node, shift)[active]
            elif node.name == "log":
                self._boundary(active & (value <= self.boundary_atol), "log")
                slope[active] = 1 / value[active]
            else:
                self._boundary(active & (value <= self.boundary_atol), "sqrt")
                slope[active] = 0.5 / self.value(node, shift)[active]
            return self._combine(((partials, slope),))
        if isinstance(node, Binary):
            left, right = (
                self.partials(node.left, shift),
                self.partials(node.right, shift),
            )
            if not left and not right:
                return {}
            if node.operator in {"+", "-"}:
                return self._combine(
                    ((left, 1.0), (right, -1.0 if node.operator == "-" else 1.0))
                )
            a, b = self.value(node.left, shift), self.value(node.right, shift)
            if node.operator == "*":
                return self._combine(((left, b), (right, a)))
            if node.operator == "/":
                da, db = np.zeros(len(a)), np.zeros(len(a))
                active_a, active_b = (
                    self.dependent(node.left, shift),
                    self.dependent(node.right, shift),
                )
                da[active_a] = 1 / b[active_a]
                db[active_b] = -(a[active_b] / b[active_b]) / b[active_b]
                return self._combine(((left, da), (right, db)))
            if node.operator == "**":
                da, db = np.zeros(len(a)), np.zeros(len(a))
                active_a, active_b = (
                    self.dependent(node.left, shift),
                    self.dependent(node.right, shift),
                )
                self._boundary(
                    active_a & (np.abs(a) <= self.boundary_atol) & (b != np.floor(b)),
                    "noninteger power",
                )
                # A fixed zero base is locally constant for positive exponents.
                fixed_zero = (a == 0) & ~active_a & (b > self.boundary_atol)
                self._boundary(
                    active_b & ~fixed_zero & (a <= self.boundary_atol),
                    "variable exponent",
                )
                selected = active_a & (b != 0)
                da[selected] = b[selected] * np.power(a[selected], b[selected] - 1)
                selected = active_b & ~fixed_zero
                db[selected] = self.value(node, shift)[selected] * np.log(a[selected])
                return self._combine(((left, da), (right, db)))
        raise ModelValidationError("analytic derivatives require a numeric expression")
