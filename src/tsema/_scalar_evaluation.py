"""Prepare reusable scalar evaluation plans from validated expression trees.

Plans retain only structure and literal values. Every reference is read from
the supplied workspace at execution time, including sequential solver updates.
No source code is generated or executed and inactive operands remain lazy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from types import MappingProxyType

from .errors import DomainError, ModelValidationError
from .evaluation import _COMPARISONS, _arithmetic, _finite, _function, _TemporalValues
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    window_bounds,
)
from .time import Period

type _Scalar = Callable[[_TemporalValues, Period, int], float | bool]


def _plans(expressions: Iterable[Expression]) -> MappingProxyType[int, _Scalar]:
    """Bind node dispatch once; share plans for identical nodes, never values."""
    plans: dict[int, _Scalar] = {}

    def build(node: Expression) -> _Scalar:
        if id(node) in plans:
            return plans[id(node)]
        result = bind(node)
        plans[id(node)] = result
        return result

    def bind(node: Expression) -> _Scalar:
        if isinstance(node, Constant):
            value = node.value
            return lambda values, period, shift: value
        if isinstance(node, Reference):
            name = node.name
            return lambda values, period, shift: values.read(name, period, shift)
        if isinstance(node, Offset):
            operand, steps = build(node.operand), node.steps
            return lambda values, period, shift: operand(values, period, shift + steps)
        if isinstance(node, Unary):
            operand = build(node.operand)
            if node.operator == "not":
                return lambda values, period, shift: not operand(values, period, shift)
            if node.operator == "+":
                return lambda values, period, shift: float(
                    operand(values, period, shift)
                )
            return lambda values, period, shift: -float(operand(values, period, shift))
        if isinstance(node, Binary):
            left, right = build(node.left), build(node.right)
            operation = node.operator
            if operation == "and":
                return lambda v, p, s: bool(left(v, p, s) and right(v, p, s))
            if operation == "or":
                return lambda v, p, s: bool(left(v, p, s) or right(v, p, s))
            if operation in _COMPARISONS:
                compare = _COMPARISONS[operation]
                return lambda v, p, s: compare(left(v, p, s), right(v, p, s))
            return lambda v, p, s: _arithmetic(
                operation, float(left(v, p, s)), float(right(v, p, s))
            )
        if isinstance(node, PolynomialLag):
            operand, basis = build(node.operand), node.basis

            def polynomial(v: _TemporalValues, p: Period, s: int) -> float:
                weights = basis.expand(
                    {name: float(v.read(name, p, 0)) for name in basis.coefficients}
                )
                try:
                    return _finite(
                        math.fsum(
                            w * float(operand(v, p, s - j))
                            for j, w in enumerate(weights)
                        )
                    )
                except OverflowError as exc:
                    raise DomainError("polynomial lag overflow") from exc

            return polynomial
        if isinstance(node, Call):
            argument = build(node.arguments[0])
            if node.name in {"window_sum", "window_mean"}:
                first, last = window_bounds(node)
                offsets = range(first, last + 1)
                divisor = last - first + 1 if node.name == "window_mean" else 1

                def window(v: _TemporalValues, p: Period, s: int) -> float:
                    try:
                        return _finite(
                            math.fsum(
                                float(argument(v, p, s + j)) / divisor for j in offsets
                            )
                        )
                    except OverflowError as exc:
                        raise DomainError("window reduction overflow") from exc

                return window
            name = node.name
            return lambda v, p, s: _function(name, float(argument(v, p, s)))
        raise ModelValidationError("unrecognized expression node")

    for expression in expressions:
        build(expression)
    return MappingProxyType(plans)
