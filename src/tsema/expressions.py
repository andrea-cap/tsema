"""Represent and inspect mathematical and temporal expressions.

Immutable nodes describe constants, references, operators and lag structures.
Validation and structural queries support parsing, dependency analysis,
estimation and simulation without evaluating an unknown trajectory."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from .errors import ModelValidationError, ResourceLimitError
from .time import integer

type Kind = Literal["real", "bool"]
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_MATH = frozenset({"abs", "exp", "log", "sqrt"})
_WINDOWS = frozenset({"window_sum", "window_mean"})
_BUILTINS = (
    _MATH
    | _WINDOWS
    | {"lag", "lead", "difference", "poly_lag", "true", "false", "and", "or", "not"}
)
_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})


def validate_name(name: str, *, declaration: bool = True) -> None:
    """Validate ASCII identifiers and reserve language builtins at declaration."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ModelValidationError(f"invalid identifier: {name!r}")
    if declaration and name in _BUILTINS:
        raise ModelValidationError(f"reserved identifier: {name}")


@dataclass(frozen=True, slots=True)
class ExpressionLimits:
    """Finite budgets shared by direct ASTs and declarative frontends.

    Parameters
    ----------
    document_bytes : int, optional
        Maximum combined byte count for a model document and its referenced
        files. Default is 10 * 1024 * 1024.
    expression_bytes : int, optional
        Maximum byte length of one expression string. Default is 64 * 1024.
    nodes : int, optional
        Maximum number of expression nodes. Default is 10000.
    nesting : int, optional
        Maximum allowed nesting depth. Default is 128.
    literal_digits : int, optional
        Maximum digits in a numeric literal. Default is 256.
    offset : int, optional
        Maximum absolute temporal offset after expansion. Default is 10000
        periods.
    expanded_nodes : int, optional
        Maximum total nodes after temporal and polynomial-lag expansion.
        Default is 1000000.

    """

    document_bytes: int = 10 * 1024 * 1024
    expression_bytes: int = 64 * 1024
    nodes: int = 10_000
    nesting: int = 128
    literal_digits: int = 256
    offset: int = 10_000
    expanded_nodes: int = 1_000_000

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if integer(getattr(self, name), name) < 1:
                raise ModelValidationError("expression limits must be positive")
        if self.nesting > 128:
            raise ModelValidationError(
                "nesting cannot exceed the evaluator safety ceiling 128"
            )


@dataclass(frozen=True, slots=True)
class Constant:
    """A finite real literal or an explicitly boolean literal.

    Parameters
    ----------
    value : float | bool
        Finite real number or an explicitly boolean literal.
    """

    value: float | bool

    def __post_init__(self) -> None:
        if type(self.value) is bool:
            return
        if type(self.value) not in (int, float):
            raise ModelValidationError(
                "constants must be finite real numbers or booleans"
            )
        try:
            value = float(self.value)
        except OverflowError as exc:
            raise ModelValidationError("constant exceeds finite precision") from exc
        if not math.isfinite(value):
            raise ModelValidationError("constant exceeds finite precision")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True)
class Reference:
    """A declared scalar parameter or time-indexed variable name.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    """

    name: str

    def __post_init__(self) -> None:
        validate_name(self.name, declaration=False)


@dataclass(frozen=True, slots=True)
class Unary:
    """Numeric sign or boolean negation.

    Parameters
    ----------
    operator : str
        Supported arithmetic, comparison or logical operator.
    operand : Expression
        Expression to transform or evaluate at another period.
    """

    operator: str
    operand: Expression

    def __post_init__(self) -> None:
        if self.operator not in {"+", "-", "not"}:
            raise ModelValidationError("unknown unary operator")


@dataclass(frozen=True, slots=True)
class Binary:
    """An arithmetic, comparison or logical operation on typed operands.

    Parameters
    ----------
    operator : str
        Supported arithmetic, comparison or logical operator.
    left : Expression
        First operand; its role and support follow the selected operation.
    right : Expression
        Second operand; its role and support follow the selected operation.
    """

    operator: str
    left: Expression
    right: Expression

    def __post_init__(self) -> None:
        if self.operator not in {"+", "-", "*", "/", "**", "and", "or"} | _COMPARISONS:
            raise ModelValidationError("unknown binary operator")


@dataclass(frozen=True, slots=True)
class Offset:
    """Evaluate the complete operand at t+steps; parameters remain constant.

    Parameters
    ----------
    operand : Expression
        Expression to transform or evaluate at another period.
    steps : int
        Signed period offset: negative values implement lag, positive values
        implement lead, and zero leaves the evaluation period unchanged.

    Notes
    -----
    The complete operand is evaluated at the shifted calendar period. Expression
    text uses lag(expression, periods) or lead(expression, periods); constants
    and scalar parameters remain constant.

    """

    operand: Expression
    steps: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", integer(self.steps, "offset"))


@dataclass(frozen=True, slots=True)
class Call:
    """An allowlisted mathematical or complete-window reduction.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    arguments : tuple[Expression, ...]
        Ordered argument expressions for the selected function.
    """

    name: str
    arguments: tuple[Expression, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", tuple(self.arguments))
        if self.name not in _MATH | _WINDOWS:
            raise ModelValidationError(f"unknown expression function {self.name!r}")
        expected = 1 if self.name in _MATH else 3
        if len(self.arguments) != expected:
            raise ModelValidationError(f"{self.name} requires {expected} arguments")


@dataclass(frozen=True, slots=True)
class LagBasis:
    """A normalized polynomial basis over q lag positions 0 through q-1.

    Parameters
    ----------
    coefficients : tuple[str, ...]
        Ordered names of the polynomial basis coefficients, from degree zero
        upward.
    length : int
        Number of lag weights, at offsets zero through length minus one.
    """

    coefficients: tuple[str, ...]
    length: int

    def __post_init__(self) -> None:
        names = tuple(self.coefficients)
        q = integer(self.length, "lag length")
        if not names or len(set(names)) != len(names) or q < len(names):
            raise ModelValidationError(
                "lag length must exceed degree; coefficients must be unique"
            )
        for name in names:
            validate_name(name)
        object.__setattr__(self, "coefficients", names)
        object.__setattr__(self, "length", q)

    def expand(self, parameters: Mapping[str, float]) -> tuple[float, ...]:
        """Return expanded lag coefficients; no estimator is involved.

        Parameters
        ----------
        parameters : Mapping[str, float]
            Scalar parameter values keyed by declared name.

        Returns
        -------
        tuple[float, ...]
            Ordinary lag weights, from lag zero through the last basis position.
        """
        if any(type(parameters[name]) is bool for name in self.coefficients):
            raise ModelValidationError("lag coefficients must be real, not boolean")
        values = [float(parameters[name]) for name in self.coefficients]
        if not all(math.isfinite(v) for v in values):
            raise ModelValidationError("lag coefficients must be finite")
        expanded = tuple(
            sum(
                v * (j / (self.length - 1) if self.length > 1 else 0.0) ** r
                for r, v in enumerate(values)
            )
            for j in range(self.length)
        )
        if not all(math.isfinite(v) for v in expanded):
            raise ModelValidationError(
                "expanded lag coefficients exceed finite precision"
            )
        return expanded


@dataclass(frozen=True, slots=True)
class PolynomialLag:
    """A weighted sum of a shifted expression and a declared polynomial basis.

    Parameters
    ----------
    operand : Expression
        Expression to transform or evaluate at another period.
    basis : LagBasis
        Polynomial lag basis defining the coefficient names and lag count.
    """

    operand: Expression
    basis: LagBasis

    def __post_init__(self) -> None:
        if not isinstance(self.basis, LagBasis):
            raise ModelValidationError("polynomial lag requires a LagBasis")


type Expression = Constant | Reference | Unary | Binary | Offset | Call | PolynomialLag


def children(expression: Expression) -> tuple[Expression, ...]:
    """Enumerate structural children without recursively expanding windows/lags."""
    if isinstance(expression, (Constant, Reference)):
        return ()
    if isinstance(expression, (Unary, Offset, PolynomialLag)):
        return (expression.operand,)
    if isinstance(expression, Binary):
        return expression.left, expression.right
    if isinstance(expression, Call):
        return expression.arguments
    raise ModelValidationError("unrecognized expression node")


def postorder(expression: Expression, limits: ExpressionLimits) -> Iterator[Expression]:
    """Traverse with finite depth/size budgets, including directly built ASTs."""
    tasks = [(expression, 1, False)]
    visits = 0
    while tasks:
        node, depth, done = tasks.pop()
        if done:
            yield node
            continue
        visits += 1
        if visits > limits.nodes or depth > limits.nesting:
            raise ResourceLimitError("expression node/depth budget exceeded")
        tasks.append((node, depth, True))
        tasks.extend((child, depth + 1, False) for child in reversed(children(node)))


def literal_integer(expression: Expression) -> int:
    """Resolve signed literal integer controls without evaluating arbitrary code."""
    sign = 1
    while isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        sign *= -1 if expression.operator == "-" else 1
        expression = expression.operand
    if (
        not isinstance(expression, Constant)
        or type(expression.value) is bool
        or not float(expression.value).is_integer()
    ):
        raise ModelValidationError("temporal controls must be signed integer literals")
    return sign * int(expression.value)


def window_bounds(expression: Call) -> tuple[int, int]:
    """Validate inclusive compile-time window endpoints."""
    a, b = map(literal_integer, expression.arguments[1:])
    if a > b:
        raise ModelValidationError("window start exceeds its end")
    return a, b


@dataclass(frozen=True, slots=True)
class ExpressionInfo:
    """Validated result type and bounded structural cost before expansion.

    Attributes
    ----------
    kind : Kind
        Validated expression result type: real or bool.
    nodes : int
        Number of nodes visited while validating the expression.
    expanded_nodes : int
        Bounded expression size after temporal and lag expansion.
    min_offset : int
        Minimum signed temporal offset; negative values denote lags.
    max_offset : int
        Maximum signed temporal offset; positive values denote leads.
    """

    kind: Kind
    nodes: int
    expanded_nodes: int
    min_offset: int
    max_offset: int


def inspect_expression(
    expression: Expression,
    symbols: Mapping[str, Kind] | None = None,
    *,
    limits: ExpressionLimits | None = None,
) -> ExpressionInfo:
    """Infer types and bound structural expansion before any numeric evaluation.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    symbols : Mapping[str, Kind] | None, optional
        Known real/boolean names for structural validation. None performs
        context-free checks. Default is None.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.

    Returns
    -------
    ExpressionInfo
        Validated expression type and bounded structural expansion costs.

    Notes
    -----
    With no symbol registry, references are treated as real. A supplied registry
    rejects every undeclared reference, including polynomial coefficients.
    """
    limits = limits or ExpressionLimits()
    kinds: dict[int, Kind] = {}
    costs: dict[int, int] = {}
    spans: dict[int, tuple[int, int]] = {}
    visits = 0
    for node in postorder(expression, limits):
        visits += 1
        parts = children(node)
        child_kinds = [kinds[id(c)] for c in parts]
        kind: Kind = "real"
        cost = 1 + sum(costs[id(c)] for c in parts)
        lo = min((spans[id(c)][0] for c in parts), default=0)
        hi = max((spans[id(c)][1] for c in parts), default=0)
        if isinstance(node, Constant):
            kind = "bool" if type(node.value) is bool else "real"
        elif isinstance(node, Reference):
            if symbols is not None and node.name not in symbols:
                raise ModelValidationError(f"undefined symbol {node.name!r}")
            kind = symbols[node.name] if symbols is not None else "real"
        elif isinstance(node, Unary):
            required: Kind = "bool" if node.operator == "not" else "real"
            if child_kinds != [required]:
                raise ModelValidationError(
                    f"{node.operator} requires {required} operands"
                )
            kind = required
        elif isinstance(node, Binary):
            if node.operator in {"and", "or"}:
                if child_kinds != ["bool", "bool"]:
                    raise ModelValidationError("logical operators require booleans")
                kind = "bool"
            elif node.operator in {"==", "!="}:
                if child_kinds[0] != child_kinds[1]:
                    raise ModelValidationError("equality operands have different types")
                kind = "bool"
            else:
                if child_kinds != ["real", "real"]:
                    raise ModelValidationError("numeric operands are required")
                kind = "bool" if node.operator in _COMPARISONS else "real"
        elif isinstance(node, Offset):
            kind = child_kinds[0]
            lo += node.steps
            hi += node.steps
        elif isinstance(node, Call):
            if any(k != "real" for k in child_kinds):
                raise ModelValidationError(
                    "mathematical functions require real arguments"
                )
            if node.name in _WINDOWS:
                a, b = window_bounds(node)
                lo, hi = (
                    spans[id(node.arguments[0])][0] + a,
                    spans[id(node.arguments[0])][1] + b,
                )
                cost = 1 + (b - a + 1) * costs[id(node.arguments[0])]
        elif isinstance(node, PolynomialLag):
            if child_kinds != ["real"]:
                raise ModelValidationError("polynomial lag operand must be real")
            if symbols is not None and any(
                symbols.get(n) != "real" for n in node.basis.coefficients
            ):
                raise ModelValidationError("undefined or non-real lag coefficient")
            lo -= node.basis.length - 1
            cost = 1 + node.basis.length * (
                costs[id(node.operand)] + len(node.basis.coefficients)
            )
        if max(abs(lo), abs(hi)) > limits.offset or cost > limits.expanded_nodes:
            raise ResourceLimitError(
                "temporal offset or expanded-expression budget exceeded"
            )
        kinds[id(node)], costs[id(node)], spans[id(node)] = kind, cost, (lo, hi)
    lo, hi = spans[id(expression)]
    return ExpressionInfo(kinds[id(expression)], visits, costs[id(expression)], lo, hi)


def validate_expression(
    expression: Expression,
    symbols: Mapping[str, Kind] | None = None,
    *,
    limits: ExpressionLimits | None = None,
) -> Kind:
    """Validate types/resources and return the real/bool result type.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    symbols : Mapping[str, Kind] | None, optional
        Known real/boolean names for structural validation. None performs
        context-free checks. Default is None.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.

    Returns
    -------
    Kind
        Validated real or boolean result type.
    """
    return inspect_expression(expression, symbols, limits=limits).kind


def temporal_references(
    expression: Expression,
    *,
    variables: set[str] | None = None,
    limits: ExpressionLimits | None = None,
) -> Mapping[str, frozenset[int]]:
    """Collect exact reference offsets, expanding windows within checked budgets.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    variables : set[str] | None, optional
        Declared variable roles or selected variable names for structural
        analysis. Default is None.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.

    Returns
    -------
    Mapping[str, frozenset[int]]
        Reference-to-offset mapping, with complete windows expanded within the
        budgets.
    """
    limits = limits or ExpressionLimits()
    validate_expression(expression, limits=limits)
    output: dict[str, set[int]] = {}
    tasks = [(expression, 0)]
    while tasks:
        node, shift = tasks.pop()
        if isinstance(node, Reference):
            if variables is None or node.name in variables:
                output.setdefault(node.name, set()).add(shift)
        elif isinstance(node, Offset):
            tasks.append((node.operand, shift + node.steps))
        elif isinstance(node, PolynomialLag):
            tasks.extend((node.operand, shift - j) for j in range(node.basis.length))
            if variables is None:
                for name in node.basis.coefficients:
                    output.setdefault(name, set()).add(0)
        elif isinstance(node, Call) and node.name in _WINDOWS:
            a, b = window_bounds(node)
            tasks.extend((node.arguments[0], shift + j) for j in range(a, b + 1))
        else:
            tasks.extend((c, shift) for c in children(node))
    return MappingProxyType(
        {name: frozenset(offsets) for name, offsets in sorted(output.items())}
    )


def is_affine(expression: Expression, estimated: set[str]) -> bool:
    """Check structural affinity in selected parameters without building a design.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    estimated : set[str]
        Names treated as estimated coefficients when checking affine structure.

    Returns
    -------
    bool
        Whether the expression is structurally affine in the selected
        coefficients.
    """
    degrees: dict[int, int] = {}
    for node in postorder(expression, ExpressionLimits()):
        parts = children(node)
        ds = [degrees[id(c)] for c in parts]
        if isinstance(node, Constant):
            degree = 0
        elif isinstance(node, Reference):
            degree = int(node.name in estimated)
        elif isinstance(node, Binary):
            a, b = ds
            if node.operator in {"+", "-"}:
                degree = max(a, b)
            elif node.operator == "*":
                degree = a + b
            elif node.operator == "/":
                degree = a if b == 0 else 2
            elif (
                node.operator == "**"
                and isinstance(node.right, Constant)
                and node.right.value in (0.0, 1.0)
            ):
                degree = a if node.right.value == 1.0 else 0
            else:
                degree = 0 if a == b == 0 else 2
        elif isinstance(node, (Unary, Offset)):
            degree = ds[0]
        elif isinstance(node, PolynomialLag):
            degree = ds[0] + int(bool(estimated.intersection(node.basis.coefficients)))
        elif isinstance(node, Call):
            degree = ds[0] if node.name in _WINDOWS else 0 if not any(ds) else 2
        else:
            raise ModelValidationError("unrecognized expression")
        degrees[id(node)] = min(degree, 2)
    return degrees[id(expression)] <= 1
