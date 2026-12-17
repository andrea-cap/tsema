"""Inspect whether model inputs cover a declared simulation horizon.

Structural checks identify unavailable observations, parameters and adjustments,
including possible conditional branches. Coverage does not certify numerical
identification, expression domains or solver convergence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .analysis import analyze_model
from .errors import ModelValidationError, ResourceLimitError
from .evaluation import Value
from .model import ModelSpec
from .series import Series
from .time import Period, PeriodIndex

if TYPE_CHECKING:
    from .simulation import ErrorState


@dataclass(frozen=True, slots=True)
class InputIssue:
    """Missing/invalid input with source context; conditional marks possible use.

    Attributes
    ----------
    name : str
        Unique case-sensitive identifier.
    period : Period | None
        Explicit calendar period to read or evaluate.
    source : str
        Source label included in syntax and validation diagnostics.
    reason : str
        Explanation of the missing or invalid input requirement.
    conditional : bool
        Whether the requirement depends on an equation branch or fallback.
    """

    name: str
    period: Period | None
    source: str
    reason: str
    conditional: bool = False


@dataclass(frozen=True, slots=True)
class InputCheck:
    """Observation coverage report, not proof of solvability or expression
    validity.

    Attributes
    ----------
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    mode : str
        Simulation information mode: "dynamic", "static" or "forecast".
    checked : int
        Number of structural input requirements inspected.
    issues : tuple[InputIssue, ...]
        Labelled structural coverage issues found before numerical evaluation.

    Notes
    -----
    ready excludes unconditional issues; complete also excludes potential branch
    requirements. All branches are inspected without evaluating/pruning a regime.
    Supplied AR histories are checked before the horizon. Nonlinear expression
    domains and observed-error recursion remain checked by prepare/solve. The report never fills data or stops a solve implicitly.
    """

    index: PeriodIndex
    mode: str
    checked: int
    issues: tuple[InputIssue, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "issues", tuple(self.issues))

    @property
    def ready(self) -> bool:
        """Whether unconditional structural coverage has no reported issue."""
        return not any(not issue.conditional for issue in self.issues)

    @property
    def complete(self) -> bool:
        """Whether all structural requirements, including branches, are covered."""
        return not self.issues


def check_inputs(
    model: ModelSpec,
    data: Mapping[str, Value],
    *,
    index: PeriodIndex,
    mode: str = "dynamic",
    parameters: Mapping[str, float] | None = None,
    adjustments: Mapping[str, Value] | None = None,
    exogenized: Mapping[str, Series] | None = None,
    error_state: Mapping[str, ErrorState] | None = None,
    innovations: Mapping[str, Value] | None = None,
    max_checks: int = 100_000,
) -> InputCheck:
    """Inspect labelled data/adjustment coverage without evaluating a candidate.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    mode : str, optional
        Simulation information mode: "dynamic", "static" or "forecast". Default
        is 'dynamic'.
    parameters : Mapping[str, float] | None, optional
        Scalar parameter values keyed by declared name. Values override calibrated
        model values; other calibrated values are retained. Default is None.
    adjustments : Mapping[str, Value] | None, optional
        Additive deterministic terms in equation units, keyed by output.
        Omitted outputs have zero adjustment. Default is None.
    exogenized : Mapping[str, Series] | None, optional
        Imposed endogenous paths. Covered dates replace their equation: check the
        imposed value instead of that equation's observation dependencies.
        Other equations and uncovered dates remain active. Default is None.
    error_state : Mapping[str, ErrorState] | None, optional
        Propagated AR states keyed by equation; checks the required pre-horizon
        disturbances. Omitted states imply zero disturbances. Default is None.
    innovations : Mapping[str, Value] | None, optional
        Explicit innovations checked on every horizon period. Default is None.
    max_checks : int, optional
        Maximum number of structural requirements to inspect. Default is
        100000.

    Returns
    -------
    InputCheck
        Structural coverage issues and separate unconditional/complete
        readiness flags.

    Notes
    -----
    Missing initial guesses are not missing observations. Branch/fallback
    requirements are labelled conditional; ready=True is not solver success.
    A missing adjustment is reported as adjustment, not as an observed variable.
    Unknown parameter/equation names, invalid supplied scalar representations and
    incompatible calendars raise the same structural errors as preparation,
    including mappings unused by an imposed equation. No solver is invoked.
    """
    if mode not in {"static", "dynamic", "forecast"} or not len(index):
        raise ModelValidationError("coverage requires a nonempty index and valid mode")
    if type(max_checks) is not int or max_checks < 1:
        raise ModelValidationError("max_checks must be positive")
    analysis = analyze_model(model)
    if mode == "static" and analysis.max_lead:
        raise ModelValidationError("static simulation does not accept leads")
    from .simulation import _validate_simulation_structure

    fixed = exogenized or {}
    calibrated = {p.name: p.value for p in model.parameters if p.value is not None}
    calibrated.update(parameters or {})
    _validate_simulation_structure(
        model,
        index,
        data=data,
        parameters=calibrated,
        adjustments=adjustments or {},
        exogenized=fixed,
        error_state=error_state or {},
        innovations=innovations or {},
    )

    def imposed(name: str, period: Period) -> bool:
        path = fixed.get(name)
        return (
            path is not None
            and 0 <= period.ordinal - path.index.first.ordinal < len(path)
        )

    def active_count(name: str) -> int:
        path = fixed.get(name)
        if path is None:
            return len(index)
        covered = max(
            0,
            min(index.first.ordinal + len(index), path.index.first.ordinal + len(path))
            - max(index.first.ordinal, path.index.first.ordinal),
        )
        return len(index) - covered

    possible = (
        len(model.parameters)
        + sum(
            active_count(e.output)
            * (
                sum(len(offsets) for offsets in analysis.temporal[e.output].values())
                + int(e.fallback == "observed")
            )
            + len(index)
            - active_count(e.output)
            for e in model.equations
        )
        + sum(active_count(name) for name in adjustments or {})
    )
    if possible > max_checks:
        raise ResourceLimitError("structural input coverage budget exceeded")
    issues = []
    checked = 0
    seen = set()

    def inspect(
        name: str,
        period: Period | None,
        source: str,
        mapping: Mapping[str, Value],
        conditional: bool = False,
    ) -> None:
        nonlocal checked
        key = (name, period, source, conditional)
        if key in seen:
            return
        seen.add(key)
        checked += 1
        if checked > max_checks:
            raise ResourceLimitError("input coverage check budget exceeded")
        reason = None
        if name not in mapping:
            reason = "undefined"
        else:
            value = mapping[name]
            if isinstance(value, Series):
                if period is None:
                    reason = "scalar_required"
                elif value.calendar != period.calendar:
                    reason = "calendar_mismatch"
                else:
                    position = period.ordinal - value.index.first.ordinal
                    if not 0 <= position < len(value):
                        reason = "outside_support"
                    elif math.isnan(float(value.values[position])):
                        reason = "missing"
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                reason = "invalid_scalar"
        if reason:
            issues.append(InputIssue(name, period, source, reason, conditional))

    for parameter in model.parameters:
        inspect(parameter.name, None, "parameters", calibrated)
    endogenous = set(model.endogenous)
    domains = {v.name: v.domain for v in model.variables}
    for equation in model.equations:
        conditional = bool(equation.branches)
        for period in index:
            if imposed(equation.output, period):
                inspect(equation.output, period, "exogenized", fixed)
                domain = domains[equation.output]
                value = fixed[equation.output].at(period)
                if (
                    domain is not None
                    and math.isfinite(value)
                    and not domain[0] <= value <= domain[1]
                ):
                    issues.append(
                        InputIssue(
                            equation.output, period, "exogenized", "outside_domain"
                        )
                    )
                continue
            for name, offsets in analysis.temporal[equation.output].items():
                for offset in offsets:
                    required = period.shift(offset)
                    internal = (
                        index.first.ordinal
                        <= required.ordinal
                        < index.first.ordinal + len(index)
                    )
                    if (
                        name in endogenous
                        and internal
                        and not (mode == "static" and offset < 0)
                    ):
                        continue
                    inspect(name, required, "data", data, conditional)
            if equation.fallback == "observed":
                inspect(equation.output, period, "data", data, True)
    for name in adjustments or {}:
        for period in index:
            if not imposed(name, period):
                inspect(name, period, "adjustments", adjustments or {})
    for name, state in (error_state or {}).items():
        for lag in range(1, len(state.coefficients) + 1):
            inspect(
                name, index.first.shift(-lag), "error_state", {name: state.disturbances}
            )
    for name in innovations or {}:
        for period in index:
            inspect(name, period, "innovations", innovations or {})
    return InputCheck(index, mode, checked, tuple(issues))
