"""Build mathematical declarations from validated TOML model records.

This adapter uses the existing equation trees and domain validators. File I/O,
optional observations and solver configuration belong to the document reader.
"""

from __future__ import annotations

from typing import Any

from ..errors import ModelSyntaxError, ModelValidationError, ResourceLimitError
from ..evaluation import evaluate
from ..expression_parser import parse_expression
from ..expressions import (
    Binary,
    Call,
    Expression,
    ExpressionLimits,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    temporal_references,
    validate_expression,
    window_bounds,
)
from ..model import (
    Branch,
    Equation,
    ErrorSpec,
    LinearRestriction,
    ModelSpec,
    Parameter,
    PathConstraint,
    RegressionSpec,
    Variable,
    _complete_parameters,
    _selected_names,
)
from ..transforms import ObservationTransform
from ._documents import require_array, require_table
from ._model_codec import regression_parameter_names


def _affine(expression: Expression) -> tuple[float, dict[str, float]]:
    """Extract an affine parameter row from a checked arithmetic expression."""
    if not temporal_references(expression):
        return float(evaluate(expression, {})), {}
    if isinstance(expression, Reference):
        return 0.0, {expression.name: 1.0}
    if isinstance(expression, Offset):
        return _affine(expression.operand)
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        constant, row = _affine(expression.operand)
        sign = -1 if expression.operator == "-" else 1
        return sign * constant, {n: sign * v for n, v in row.items()}
    if isinstance(expression, Call) and expression.name in {
        "window_sum",
        "window_mean",
    }:
        constant, row = _affine(expression.arguments[0])
        first, last = window_bounds(expression)
        factor = last - first + 1 if expression.name == "window_sum" else 1
        return constant * factor, {n: v * factor for n, v in row.items()}
    if isinstance(expression, PolynomialLag):
        constant, row = _affine(expression.operand)
        if row:
            raise ModelValidationError("nonlinear parameter restriction")
        q = expression.basis.length
        return 0.0, {
            name: constant * sum((j / (q - 1) if q > 1 else 0.0) ** r for j in range(q))
            for r, name in enumerate(expression.basis.coefficients)
        }
    if isinstance(expression, Binary):
        a, left = _affine(expression.left)
        b, right = _affine(expression.right)
        if expression.operator in {"+", "-"}:
            sign = -1 if expression.operator == "-" else 1
            row = dict(left)
            for name, value in right.items():
                row[name] = row.get(name, 0.0) + sign * value
            return a + sign * b, row
        if expression.operator == "*" and (not left or not right):
            return a * b, {
                n: v * (b if left else a) for n, v in (left or right).items()
            }
        if expression.operator == "/" and not right and b != 0:
            return a / b, {n: v / b for n, v in left.items()}
        if expression.operator == "**" and not right and b in {0, 1}:
            return (a, left) if b == 1 else (1.0, {})
    raise ModelValidationError("restriction must be affine in declared parameters")


def model_spec_from_mapping(
    doc: dict[str, Any],
    *,
    limits: ExpressionLimits,
    source: str = "<model>",
    extra_equations: tuple[Equation, ...] = (),
    equation_order: tuple[str, ...] | None = None,
) -> ModelSpec:
    """Build the domain from a checked frontend mapping using one schema parser."""
    try:
        require_table(
            doc,
            {"name", "equations"},
            {
                "variables",
                "parameters",
                "restrictions",
                "regressions",
                "estimate",
                "path_constraints",
            },
        )
        parameters = []
        for i, item in enumerate(require_array(doc.get("parameters", []))):
            try:
                item = require_table(item, {"name"}, {"value", "bounds"})
                parameters.append(Parameter(**item))
            except (ValueError, TypeError) as exc:
                raise ModelValidationError(f"parameters[{i}]: {exc}") from exc

        def expression(value: object, field: str) -> Expression:
            if not isinstance(value, str):
                raise ModelSyntaxError(f"{source}:{field}: expression must be text")
            return parse_expression(value, limits=limits, source=f"{source}:{field}")

        equations = []
        for i, item in enumerate(require_array(doc["equations"])):
            item = require_table(
                item, {"output"}, {"expression", "branches", "transform", "fallback"}
            )
            branches = []
            for j, branch in enumerate(require_array(item.get("branches", []))):
                branch = require_table(branch, {"when", "expression"})
                branches.append(
                    Branch(
                        expression(
                            branch["when"], f"equations[{i}].branches[{j}].when"
                        ),
                        expression(
                            branch["expression"],
                            f"equations[{i}].branches[{j}].expression",
                        ),
                    )
                )
            transform = item.get("transform", "identity")
            if isinstance(transform, dict):
                transform = require_table(transform, {"kind"}, {"periods"})
                transform = ObservationTransform(
                    transform["kind"], transform.get("periods", 1)
                )
            equations.append(
                Equation(
                    item["output"],
                    expression(item["expression"], f"equations[{i}].expression")
                    if "expression" in item
                    else None,
                    tuple(branches),
                    transform,
                    item.get("fallback", "error"),
                )
            )
        equations.extend(extra_equations)
        if equation_order is not None:
            by_output = {eq.output: eq for eq in equations}
            if (
                len(by_output) != len(equations)
                or len(set(equation_order)) != len(equation_order)
                or set(equation_order) != set(by_output)
            ):
                raise ModelValidationError(
                    "equation_order must name every writer exactly once"
                )
            equations = [by_output[name] for name in equation_order]
        # Outputs determine endogenous roles; never infer inputs from RHS names
        # or observations, which would turn misspellings into valid variables.
        outputs = {eq.output for eq in equations}
        variables = []
        declared = set()
        for i, item in enumerate(require_array(doc.get("variables", []))):
            item = require_table(item, {"name"}, {"role", "unit", "scale", "domain"})
            name = item["name"]
            if not isinstance(name, str):
                raise ModelValidationError(f"variables[{i}].name must be text")
            role = item.get("role", "endo" if name in outputs else None)
            if role is None:
                raise ModelValidationError(
                    f"variables[{i}] ({name!r}): a variable without an equation "
                    "requires an explicit role='exo'"
                )
            if name in outputs and role == "exo":
                raise ModelValidationError(
                    f"variables[{i}] ({name!r}): equation output cannot have role exo"
                )
            variables.append(Variable(**{**item, "role": role}))
            declared.add(name)
        for eq in equations:
            if eq.output not in declared:
                variables.append(Variable(eq.output, "endo"))
                declared.add(eq.output)
        regressions = []
        for i, item in enumerate(require_array(doc.get("regressions", []))):
            item = require_table(
                item,
                {"equation", "estimate", "method"},
                {
                    "instruments",
                    "restrictions",
                    "sample_start",
                    "sample_end",
                    "error_order",
                    "error",
                    "conditional_sample",
                },
            )
            if "error" in item and "error_order" in item:
                raise ModelValidationError("use error or error_order, not both")
            error = (
                ErrorSpec(
                    **require_table(
                        item["error"],
                        set(),
                        {
                            "order",
                            "max_iterations",
                            "atol",
                            "rtol",
                            "stationarity_margin",
                            "instrument_policy",
                            "convergence",
                            "ar_atol",
                            "ar_rtol",
                        },
                    )
                )
                if "error" in item
                else ErrorSpec(order=item.get("error_order", 0))
            )
            regressions.append(
                RegressionSpec(
                    equation=item["equation"],
                    estimate=tuple(require_array(item["estimate"])),
                    method=item["method"],
                    instruments=tuple(
                        expression(x, f"regressions[{i}].instruments")
                        for x in require_array(item.get("instruments", []))
                    ),
                    restrictions=tuple(require_array(item.get("restrictions", []))),
                    sample_start=item.get("sample_start"),
                    sample_end=item.get("sample_end"),
                    error=error,
                    conditional_sample=expression(
                        item["conditional_sample"],
                        f"regressions[{i}].conditional_sample",
                    )
                    if "conditional_sample" in item
                    else None,
                )
            )
        defaults: dict[str, tuple[str, ...]] = {}
        if "estimate" in doc:
            table = doc["estimate"]
            if not isinstance(table, dict) or not table:
                raise ModelValidationError(
                    "estimate requires a nonempty equation table"
                )
            defaults = {k: tuple(require_array(v)) for k, v in table.items()}
        inferred = regression_parameter_names(equations, regressions, limits)
        completed = _complete_parameters(tuple(parameters), inferred)
        restrictions = []
        symbols = {p.name: "real" for p in completed}
        symbols.update(dict.fromkeys(_selected_names(defaults), "real"))
        for i, item in enumerate(require_array(doc.get("restrictions", []))):
            item = require_table(
                item, {"name", "equals"}, {"expression", "coefficients"}
            )
            if ("expression" in item) == ("coefficients" in item):
                raise ModelValidationError(
                    "restriction requires expression or coefficients"
                )
            if "coefficients" in item:
                if not isinstance(item["coefficients"], dict):
                    raise ModelValidationError(
                        "restriction coefficients must be a table"
                    )
                restrictions.append(
                    LinearRestriction(
                        item["name"], item["coefficients"], item["equals"]
                    )
                )
                continue
            expr = expression(item["expression"], f"restrictions[{i}].expression")
            if validate_expression(expr, symbols, limits=limits) != "real":  # type: ignore[arg-type]
                raise ModelValidationError("restriction must be real-valued")
            constant, row = _affine(expr)
            target = item["equals"]
            if type(target) not in (int, float):
                raise ModelValidationError("restriction target must be real")
            restrictions.append(LinearRestriction(item["name"], row, target - constant))
        constraints = []
        for i, item in enumerate(require_array(doc.get("path_constraints", []))):
            item = require_table(
                item,
                {"name", "expression", "relation", "scale", "aggregation"},
                {"scope"},
            )
            constraints.append(
                PathConstraint(
                    item["name"],
                    expression(item["expression"], f"path_constraints[{i}].expression"),
                    item["relation"],
                    item["scale"],
                    item["aggregation"],
                    item.get("scope", "trajectory"),
                )
            )
        return ModelSpec(
            tuple(variables),
            tuple(equations),
            completed,
            tuple(restrictions),
            tuple(regressions),
            tuple(constraints),
            doc["name"],
            limits,
            default_estimate=tuple(defaults.items()),
        )
    except (ResourceLimitError, ModelSyntaxError):
        raise
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ModelValidationError(f"{source}: {exc}") from exc
