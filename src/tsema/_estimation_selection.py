"""Normalize explicit coefficient selections into canonical estimation declarations."""

from collections.abc import Mapping
from dataclasses import replace

from .errors import ModelValidationError
from .model import (
    Equation,
    ModelSpec,
    RegressionSpec,
    _coefficient_references,
    _selection_groups,
)


def selection_items(
    equations: tuple[Equation, ...],
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Resolve tuple shorthand only for a single equation; maps select equations explicitly."""
    if isinstance(estimate, tuple):
        if len(equations) != 1:
            raise ModelValidationError(
                "estimate requires an equation-to-parameters mapping for a multi-equation model"
            )
        estimate = {equations[0].output: estimate}
    if not isinstance(estimate, Mapping) or not estimate:
        raise ModelValidationError(
            "estimate must be a nonempty tuple or equation-to-parameters mapping"
        )
    return tuple(estimate.items())


def equation_parameters(
    model: ModelSpec,
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None,
) -> dict[str, tuple[str, ...]]:
    if estimate is None:
        return dict(model.default_estimate)
    result = _selection_groups(
        model.equations, selection_items(model.equations, estimate)
    )
    declared = {p.name for p in model.parameters}
    for output, names in result.items():
        if set(names) - declared:
            raise ModelValidationError(
                f"estimate[{output!r}] contains undeclared parameters"
            )
    return result


def check_joint_selection(
    model: ModelSpec, groups: Mapping[str, tuple[str, ...]]
) -> None:
    """Keep shared coefficients explicit in every selected equation that references them."""
    selected = {name for names in groups.values() for name in names}
    equations = {eq.output: eq for eq in model.equations}
    for output, names in groups.items():
        equation = equations[output]
        referenced = _coefficient_references(equation, model.limits)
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
    if estimate is not None or (regressions is None and model.default_estimate):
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
        model
        if regressions is None
        else replace(model, regressions=tuple(regressions), default_estimate=())
    )
