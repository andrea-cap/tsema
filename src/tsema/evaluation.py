"""Evaluate scalar and temporal expressions on supplied observations.

Evaluation reads labelled data and checks real-valued domains and boundaries.
It computes expressions or equation values without solving for unknown paths."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping

import numpy as np

from .errors import (
    AmbiguousRegime,
    BoundaryError,
    DomainError,
    InvalidIndex,
    MissingObservation,
    ModelValidationError,
)
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    ExpressionLimits,
    Kind,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    validate_expression,
    window_bounds,
)
from .model import ModelSpec
from .series import BooleanSeries, Series
from .time import Period, PeriodIndex

type Value = float | bool | Series


_COMPARISONS: dict[str, Callable] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
_ARITHMETIC: dict[str, Callable] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": math.pow,
}
_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "abs": math.fabs,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
}


class _TemporalValues(dict[str, Value]):
    """Internal explicit temporal reader for run-local model workspaces."""

    def read(self, name: str, period: Period | None, shift: int) -> float | bool:
        """Read a variable from the selected observed/solved temporal path."""
        raise NotImplementedError


def _read(
    name: str, values: Mapping[str, Value], period: Period | None, shift: int = 0
) -> float | bool:
    """Read an observed/scalar symbol, preserving scalar time invariance."""
    if isinstance(values, _TemporalValues):
        return values.read(name, period, shift)
    if name not in values:
        when = f" at {period.shift(shift)}" if period is not None else ""
        raise ModelValidationError(f"undefined symbol {name!r}{when}")
    value = values[name]
    if isinstance(value, Series):
        if period is None:
            raise ModelValidationError(f"a period is required to read series {name!r}")
        try:
            value = value.at(period.shift(shift))
        except InvalidIndex as exc:
            raise BoundaryError(
                f"missing temporal support for {name!r} at {period}, offset {shift}"
            ) from exc
    if type(value) is bool:
        return value
    if not isinstance(value, (int, float, np.number)) or np.iscomplexobj(value):
        raise ModelValidationError(f"symbol {name!r} is not a real scalar/series")
    number = float(value)
    if math.isnan(number):
        raise MissingObservation(f"missing {name!r} at {period}, offset {shift}")
    if not math.isfinite(number):
        raise DomainError(f"non-finite symbol {name!r} at {period}")
    return number


def _finite(value: float) -> float:
    """Reject arithmetic outside the finite real domain."""
    if not math.isfinite(value):
        raise DomainError("expression produced a non-finite real value")
    return value


def _arithmetic(operation: str, a: float, b: float) -> float:
    """Apply finite real arithmetic shared by scalar execution paths."""
    if operation == "/" and b == 0:
        raise DomainError("expression division by zero")
    if operation == "**" and a < 0 and not b.is_integer():
        raise DomainError("negative base with noninteger exponent")
    try:
        return _finite(_ARITHMETIC[operation](a, b))
    except (OverflowError, ValueError) as exc:
        raise DomainError(f"invalid real arithmetic: {exc}") from exc


def _function(name: str, argument: float) -> float:
    """Apply an allowlisted real function with the same domain diagnostics."""
    try:
        return _finite(_FUNCTIONS[name](argument))
    except (OverflowError, ValueError) as exc:
        raise DomainError(f"invalid {name} input {argument}") from exc


def _run(
    node: Expression, values: Mapping[str, Value], period: Period | None, shift: int = 0
) -> float | bool:
    """Evaluate an already validated bounded tree; booleans are never numeric."""
    if isinstance(node, Constant):
        return node.value
    if isinstance(node, Reference):
        return _read(node.name, values, period, shift)
    if isinstance(node, Offset):
        return _run(node.operand, values, period, shift + node.steps)
    if isinstance(node, Unary):
        operand = _run(node.operand, values, period, shift)
        return (
            not operand
            if node.operator == "not"
            else float(operand)
            if node.operator == "+"
            else -float(operand)
        )
    if isinstance(node, Binary):
        left = _run(node.left, values, period, shift)
        if node.operator == "and" and not left:
            return False
        if node.operator == "or" and left:
            return True
        right = _run(node.right, values, period, shift)
        if node.operator in {"and", "or"}:
            return (
                bool(left and right) if node.operator == "and" else bool(left or right)
            )
        if node.operator in _COMPARISONS:
            return _COMPARISONS[node.operator](left, right)
        return _arithmetic(node.operator, float(left), float(right))
    if isinstance(node, PolynomialLag):
        params = {}
        for name in node.basis.coefficients:
            if isinstance(values.get(name), Series) or type(values.get(name)) is bool:
                raise ModelValidationError(
                    "polynomial coefficients require real scalar parameters"
                )
            params[name] = float(_read(name, values, period))
        weights = node.basis.expand(params)
        try:
            return _finite(
                math.fsum(
                    weight * float(_run(node.operand, values, period, shift - j))
                    for j, weight in enumerate(weights)
                )
            )
        except OverflowError as exc:
            raise DomainError("polynomial lag overflow") from exc
    if isinstance(node, Call):
        if node.name in {"window_sum", "window_mean"}:
            a, b = window_bounds(node)
            divisor = b - a + 1 if node.name == "window_mean" else 1
            try:
                return _finite(
                    math.fsum(
                        float(_run(node.arguments[0], values, period, shift + j))
                        / divisor
                        for j in range(a, b + 1)
                    )
                )
            except OverflowError as exc:
                raise DomainError("window reduction overflow") from exc
        argument = float(_run(node.arguments[0], values, period, shift))
        return _function(node.name, argument)
    raise ModelValidationError("unrecognized expression node")


def _symbols(values: Mapping[str, Value]) -> dict[str, Kind]:
    """Infer only the public real/bool types accepted in a numeric context."""
    return {
        name: "bool" if type(value) is bool else "real"
        for name, value in values.items()
    }


def evaluate(
    expression: Expression,
    values: Mapping[str, Value],
    *,
    period: Period | None = None,
    limits: ExpressionLimits | None = None,
) -> float | bool:
    """Evaluate one expression on supplied values at an optional explicit period.

    Parameters
    ----------
    expression : Expression
        A direct AST or the result of parse_expression.
    values : mapping
        Finite real scalars, booleans, and immutable Series indexed by name.
    period : Period, optional
        Required when a series is referenced. Offsets shift this period.
    limits : ExpressionLimits, optional
        Structural and expansion budgets, also applied to direct ASTs.

    Returns
    -------
    float or bool
        The value at the requested point, without mutating the context.
    """
    validate_expression(expression, _symbols(values), limits=limits)
    return _run(expression, values, period)


def evaluate_over(
    expression: Expression,
    values: Mapping[str, Value],
    *,
    index: PeriodIndex,
    limits: ExpressionLimits | None = None,
) -> Series | BooleanSeries:
    """Evaluate on an explicit complete support; missing/boundary inputs fail.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    values : Mapping[str, Value]
        Variable and parameter names mapped to scalar or labelled series values.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.

    Returns
    -------
    Series | BooleanSeries
        Numeric values in the same period order as the requested index.
    """
    kind = validate_expression(expression, _symbols(values), limits=limits)
    output = [_run(expression, values, p) for p in index]
    if kind == "bool":
        return BooleanSeries([bool(v) for v in output], index=index)
    return Series([float(v) for v in output], index=index)


def evaluate_equation(
    model: ModelSpec,
    output: str,
    data: Mapping[str, Value],
    *,
    parameters: Mapping[str, float] | None = None,
    period: Period | None = None,
) -> float:
    """Evaluate one equation with conditional branches; do not solve simultaneous feedback.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    output : str
        Endogenous variable whose equation or response is requested.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    parameters : Mapping[str, float] | None, optional
        Scalar parameter values keyed by declared name. Values override calibrated
        model values; other calibrated values are retained. Default is None.
    period : Period | None, optional
        Explicit calendar period to read or evaluate. Default is None.

    Returns
    -------
    float
        Equation-implied variable level, after the inverse observation
        transform.

    Notes
    -----
    Output is in the variable's original units, after inverting the declared
    left transformation. Every condition is evaluated; overlapping branches
    fail. An observed fallback requires a finite supplied current value.
    """
    parameters = parameters or {}
    declared = {p.name for p in model.parameters}
    if set(parameters) - declared or set(data).intersection(declared):
        raise ModelValidationError(
            "parameter overrides must use declared names and the parameter argument"
        )
    values = dict(data)
    for parameter in model.parameters:
        candidate = parameters.get(parameter.name, parameter.value)
        if candidate is None:
            continue
        if (
            type(candidate) is bool
            or not isinstance(candidate, (int, float))
            or not math.isfinite(candidate)
        ):
            raise ModelValidationError(
                "parameter overrides must be finite real scalars"
            )
        if (
            parameter.bounds is not None
            and not parameter.bounds[0] <= candidate <= parameter.bounds[1]
        ):
            raise ModelValidationError("parameter override violates its bounds")
        values[parameter.name] = float(candidate)
    for variable in model.variables:
        if type(values.get(variable.name)) is bool:
            raise ModelValidationError("model variables must be real-valued")
    equation = model.equation(output)
    expression = equation.expression
    if equation.branches:
        active = [
            b
            for b in equation.branches
            if evaluate(b.when, values, period=period, limits=model.limits)
        ]
        if len(active) > 1:
            raise AmbiguousRegime(
                f"multiple active branches for {output!r} at {period}"
            )
        if not active:
            if equation.fallback != "observed":
                raise ModelValidationError(
                    f"no active branch or observed fallback for {output!r}"
                )
            result = float(_read(output, values, period))
            variable = next(v for v in model.variables if v.name == output)
            if (
                variable.domain is not None
                and not variable.domain[0] <= result <= variable.domain[1]
            ):
                raise DomainError("observed fallback is outside its variable domain")
            return result
        expression = active[0].expression
    assert expression is not None
    rhs = float(evaluate(expression, values, period=period, limits=model.limits))
    transform = equation.observation_transform
    previous = (
        float(_read(output, values, period, -transform.periods))
        if transform.temporal
        else None
    )
    result = transform.apply(rhs, previous=previous, inverse=True)
    result = _finite(result)
    variable = next(v for v in model.variables if v.name == output)
    if (
        variable.domain is not None
        and not variable.domain[0] <= result <= variable.domain[1]
    ):
        raise DomainError("equation result is outside its variable domain")
    return result
