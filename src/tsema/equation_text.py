"""Read equation assignments and format econometric expressions.

Text equations use output = expression statements. The expression parser and
typed expression objects are shared with inline model equations, so both forms
have the same operators and temporal semantics."""

from __future__ import annotations

import re

from .errors import ModelSyntaxError, ResourceLimitError
from .expression_parser import _PRECEDENCE, parse_expression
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
    postorder,
    validate_expression,
)
from .model import Equation

_ASSIGNMENT = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)", re.DOTALL)


def parse_equations(
    text: str, *, limits: ExpressionLimits | None = None, source: str = "<equations>"
) -> tuple[Equation, ...]:
    """Parse output=expression statements with # comments and balanced multiline
    RHS.

    Parameters
    ----------
    text : str
        One or more output = expression statements, with # comments and
        balanced multiline right-hand sides.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.
    source : str, optional
        Source label included in syntax and validation diagnostics. Default is
        '<equations>'.

    Returns
    -------
    tuple[Equation, ...]
        Equation declarations in source order.

    Notes
    -----
    Expressions are delegated unchanged to parse_expression. Declarations,
    branches and observation transformations remain structured model fields.
    """
    limits = limits or ExpressionLimits()
    if not isinstance(text, str):
        raise ModelSyntaxError(f"{source}: equations must be text")
    if len(text.encode("utf-8")) > limits.document_bytes:
        raise ResourceLimitError(f"{source}: equation file byte limit exceeded")
    result = []
    pending: list[str] = []
    depth = 0
    first = 1
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not pending:
            first = number
        pending.append(line)
        depth += line.count("(") - line.count(")")
        if depth > limits.nesting:
            raise ResourceLimitError(f"{source}:{number}: nesting limit exceeded")
        if depth > 0:
            continue
        statement = "\n".join(pending)
        match = _ASSIGNMENT.fullmatch(statement)
        if match is None:
            raise ModelSyntaxError(f"{source}:{first}: expected output = expression")
        result.append(
            Equation(
                match[1],
                parse_expression(
                    match[2], limits=limits, source=f"{source}:{first}:{match[1]}"
                ),
            )
        )
        pending = []
        depth = 0
    if pending:
        raise ModelSyntaxError(f"{source}:{first}: unclosed equation parentheses")
    return tuple(result)


def format_expression(
    expression: Expression, *, limits: ExpressionLimits | None = None
) -> str:
    """Print an expression in the supported grammar, preserving grouping.

    Parameters
    ----------
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.

    Returns
    -------
    str
        Expression text preserving the operation grouping of the supplied tree.
    """
    limits = limits or ExpressionLimits()
    validate_expression(expression, limits=limits)
    rendered: dict[int, tuple[str, int]] = {}
    for node in postorder(expression, limits):
        if isinstance(node, Constant):
            text = (
                str(node.value).lower()
                if type(node.value) is bool
                else repr(node.value)
            )
            precedence = 6 if text.startswith("-") else 8
        elif isinstance(node, Reference):
            text, precedence = node.name, 8
        elif isinstance(node, Binary):
            precedence = _PRECEDENCE[node.operator]
            left, lp = rendered[id(node.left)]
            right, rp = rendered[id(node.right)]
            if lp < precedence or (
                lp == precedence and (node.operator == "**" or precedence == 3)
            ):
                left = f"({left})"
            threshold = 6 if node.operator == "**" else precedence
            if rp < threshold or (rp == precedence and node.operator != "**"):
                right = f"({right})"
            text = f"{left} {node.operator} {right}"
        elif isinstance(node, Unary):
            precedence = 3 if node.operator == "not" else 6
            operand, op = rendered[id(node.operand)]
            if op < precedence:
                operand = f"({operand})"
            text = node.operator + (" " if node.operator == "not" else "") + operand
        elif isinstance(node, Offset):
            operand = rendered[id(node.operand)][0]
            text = (
                f"{'lag' if node.steps <= 0 else 'lead'}({operand}, {abs(node.steps)})"
            )
            precedence = 8
        elif isinstance(node, PolynomialLag):
            operand = rendered[id(node.operand)][0]
            text = f"poly_lag({operand}, {node.basis.length}, {', '.join(node.basis.coefficients)})"
            precedence = 8
        elif isinstance(node, Call):
            text = (
                f"{node.name}({', '.join(rendered[id(a)][0] for a in node.arguments)})"
            )
            precedence = 8
        else:
            raise TypeError("unknown expression node")
        if len(text.encode("utf-8")) > limits.expression_bytes:
            raise ResourceLimitError("serialized expression exceeds byte limit")
        rendered[id(node)] = text, precedence
    result = rendered[id(expression)][0]
    # A directly built AST can fit node/depth limits while its text requires
    # more syntactic nesting. Refuse unrepresentable output before publication.
    parse_expression(result, limits=limits, source="<serialized expression>")
    return result
