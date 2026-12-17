"""Normalize explicit coefficient selections into canonical estimation declarations."""

from collections.abc import Mapping
from dataclasses import replace

from .errors import ModelValidationError
from .expressions import temporal_references, validate_name
from .model import ModelSpec, RegressionSpec


def parameter_names(value: tuple[str, ...], *, label: str) -> tuple[str, ...]:
    """Require an ordered nonempty tuple without interpreting strings as sequences."""
    if (
        not isinstance(value, tuple)
        or not value
        or any(not isinstance(n, str) for n in value)
    ):
        raise ModelValidationError(
            f"{label} must be a nonempty tuple of parameter names"
        )
    if len(set(value)) != len(value):
        raise ModelValidationError(f"{label} contains duplicate parameter names")
    for name in value:
        validate_name(name)
    return value


def equation_parameters(
    model: ModelSpec,
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Resolve tuple shorthand only for a single equation; maps select equations explicitly."""
    if isinstance(estimate, tuple):
        if len(model.equations) != 1:
            raise ModelValidationError(
                "estimate requires an equation-to-parameters mapping for a multi-equation model"
            )
        estimate = {model.equations[0].output: estimate}
    if not isinstance(estimate, Mapping) or not estimate:
        raise ModelValidationError(
            "estimate must be a nonempty tuple or equation-to-parameters mapping"
        )
    declared = {p.name for p in model.parameters}
    result = {}
    for output, names in estimate.items():
        if not isinstance(output, str) or output not in model.endogenous:
            raise ModelValidationError(f"unknown estimation equation: {output!r}")
        names = parameter_names(names, label=f"estimate[{output!r}]")
        if set(names) - declared:
            raise ModelValidationError(
                f"estimate[{output!r}] contains undeclared parameters"
            )
        result[output] = names
    return result


def check_joint_selection(
    model: ModelSpec, groups: Mapping[str, tuple[str, ...]]
) -> None:
    """Keep shared coefficients explicit in every selected equation that references them."""
    selected = {name for names in groups.values() for name in names}
    for output, names in groups.items():
        equation = model.equation(output)
        expressions = (
            (equation.expression,)
            if equation.expression is not None
            else tuple(branch.expression for branch in equation.branches)
        )
        referenced = set().union(*(set(temporal_references(e)) for e in expressions))
        if (referenced & selected) - set(names):
            raise ModelValidationError(
                "each selected equation must list every estimated parameter it uses"
            )


def fit_model(
    model: ModelSpec,
    *,
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None,
    regressions: tuple[RegressionSpec, ...] | None,
    joint: bool = False,
) -> ModelSpec:
    """Apply one explicit selection route, preserving stored settings unless overridden."""
    if estimate is not None:
        if regressions is not None:
            raise ModelValidationError(
                "estimate and regressions are mutually exclusive"
            )
        if model.regressions:
            raise ModelValidationError(
                "estimate cannot replace stored regression settings; use regressions explicitly"
            )
        if model.restrictions and not joint:
            raise ModelValidationError(
                "models with coefficient restrictions require explicit regressions"
            )
        groups = equation_parameters(model, estimate)
        regressions = tuple(
            RegressionSpec(output, names) for output, names in groups.items()
        )
    return (
        model if regressions is None else replace(model, regressions=tuple(regressions))
    )
