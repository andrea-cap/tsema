"""Parse mathematical expressions and temporal operators.

The bounded grammar produces typed expression objects for evaluation and model
analysis. Input text is parsed as data, never executed as Python code."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ModelSyntaxError, ModelValidationError, ResourceLimitError
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    ExpressionLimits,
    LagBasis,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    literal_integer,
    validate_expression,
)

_TOKEN = re.compile(
    r"(?P<number>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)|(?P<name>[A-Za-z][A-Za-z0-9_]*)|(?P<op>\*\*|==|!=|<=|>=|[+*/(),<>-])"
)
_PRECEDENCE = {
    "or": 1,
    "and": 2,
    "==": 3,
    "!=": 3,
    "<": 3,
    "<=": 3,
    ">": 3,
    ">=": 3,
    "+": 4,
    "-": 4,
    "*": 5,
    "/": 5,
    "**": 7,
}


@dataclass(frozen=True, slots=True)
class _Token:
    value: str
    kind: str
    position: int


class _Parser:
    """Precedence parser with explicit input, AST and recursion budgets."""

    def __init__(self, text: str, limits: ExpressionLimits, source: str) -> None:
        self.text, self.limits, self.source = text, limits, source
        if len(text.encode("utf-8")) > limits.expression_bytes:
            raise ResourceLimitError(f"{source}: expression byte limit exceeded")
        self.tokens = []
        position = 0
        while position < len(text):
            if text[position].isspace():
                position += 1
                continue
            match = _TOKEN.match(text, position)
            if match is None:
                self.fail("unexpected character", position)
            assert match is not None
            token = _Token(match.group(), str(match.lastgroup), position)
            if (
                token.kind == "number"
                and sum(c.isdigit() for c in token.value) > limits.literal_digits
            ):
                raise ResourceLimitError(
                    f"{source}: number literal digit limit exceeded"
                )
            self.tokens.append(token)
            position = match.end()
        self.tokens.append(_Token("<end>", "end", len(text)))
        self.position = 0

    def fail(self, message: str, position: int | None = None) -> None:
        """Report a source location without exposing executable input."""
        i = position if position is not None else self.tokens[self.position].position
        line = self.text.count("\n", 0, i) + 1
        column = i - self.text.rfind("\n", 0, i)
        raise ModelSyntaxError(f"{self.source}:{line}:{column}: {message}")

    @property
    def current(self) -> str:
        return self.tokens[self.position].value

    def consume(self, expected: str) -> None:
        """Consume punctuation with a location-aware error on mismatch."""
        if self.current != expected:
            self.fail(f"expected {expected!r}, found {self.current!r}")
        self.position += 1

    def expression(self, minimum: int = 0, depth: int = 1) -> Expression:
        """Parse operators while keeping power right-associative."""
        if depth > self.limits.nesting:
            raise ResourceLimitError(f"{self.source}: nesting limit exceeded")
        token = self.tokens[self.position]
        self.position += 1
        if token.value in {"+", "-", "not"}:
            left: Expression = Unary(
                token.value,
                self.expression(3 if token.value == "not" else 6, depth + 1),
            )
        elif token.value == "(":
            left = self.expression(0, depth + 1)
            self.consume(")")
        elif token.kind == "number":
            try:
                left = Constant(float(token.value))
            except (ValueError, OverflowError) as exc:
                self.fail(str(exc), token.position)
        elif token.value in {"true", "false"}:
            left = Constant(token.value == "true")
        elif token.kind == "name":
            if self.current == "(":
                self.position += 1
                arguments = []
                if self.current != ")":
                    while True:
                        arguments.append(self.expression(0, depth + 1))
                        if self.current != ",":
                            break
                        self.position += 1
                self.consume(")")
                try:
                    left = _call(token.value, tuple(arguments))
                except ModelValidationError as exc:
                    self.fail(str(exc), token.position)
            else:
                left = Reference(token.value)
        else:
            self.fail(f"expected an expression, found {token.value!r}", token.position)
        compared = False
        while self.current in _PRECEDENCE and _PRECEDENCE[self.current] >= minimum:
            operator = self.current
            precedence = _PRECEDENCE[operator]
            if precedence == 3 and compared:
                self.fail("chained comparisons are not supported")
            self.position += 1
            right = self.expression(
                precedence if operator == "**" else precedence + 1, depth + 1
            )
            left = Binary(operator, left, right)
            compared |= precedence == 3
        return left


def _call(name: str, arguments: tuple[Expression, ...]) -> Expression:
    """Normalize temporal syntax into parser-independent domain nodes."""
    if name in {"lag", "lead", "difference"}:
        if len(arguments) != 2:
            raise ModelValidationError(
                f"{name} needs an expression and an explicit integer period count"
            )
        k = literal_integer(arguments[1])
        if k < (1 if name == "difference" else 0):
            raise ModelValidationError(f"invalid {name} period count")
        shifted = Offset(arguments[0], k if name == "lead" else -k)
        return Binary("-", arguments[0], shifted) if name == "difference" else shifted
    if name == "poly_lag":
        if len(arguments) < 3 or not all(
            isinstance(a, Reference) for a in arguments[2:]
        ):
            raise ModelValidationError(
                "poly_lag requires operand, length and parameter references"
            )
        names = tuple(a.name for a in arguments[2:] if isinstance(a, Reference))
        return PolynomialLag(
            arguments[0], LagBasis(names, literal_integer(arguments[1]))
        )
    return Call(name, arguments)


def parse_expression(
    text: str, *, limits: ExpressionLimits | None = None, source: str = "<expression>"
) -> Expression:
    """Parse the safe expression language into immutable domain nodes.

    Parameters
    ----------
    text : str
        One expression following the documented grammar.
    limits : ExpressionLimits, optional
        Finite parsing and temporal-expansion budgets.
    source : str
        Diagnostic identifier, such as a document path and field name.

    Returns
    -------
    Expression
        A typed, size-checked expression; undeclared names are checked by a model.

    Raises
    ------
    ModelSyntaxError
        If the text is outside the supported expression grammar.
    ResourceLimitError
        If parsing or structural expansion exceeds the configured limits.

    Notes
    -----
    lag(expression, periods) and lead(expression, periods) evaluate the entire
    expression at an earlier or later calendar period. The period count is an
    explicit nonnegative integer literal. For example, lag(x - z, 2) reads both
    x and z two periods earlier; scalar parameters remain constant.
    """
    if not isinstance(text, str):
        raise ModelSyntaxError(f"{source}: expression must be text")
    limits = limits or ExpressionLimits()
    parser = _Parser(text, limits, source)
    expression = parser.expression()
    if parser.current != "<end>":
        parser.fail(f"unexpected token {parser.current!r}")
    validate_expression(expression, limits=limits)
    return expression
