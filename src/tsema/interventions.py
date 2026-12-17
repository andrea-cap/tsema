"""Identify and change controllable inputs at labelled periods.

Control and Output coordinates are used by sensitivity analysis, targeting
and policy search. Controls specify model inputs or equation adjustments;
IV-regression instruments belong to the separate estimation API."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .errors import DomainError, ModelValidationError
from .evaluation import Value, _read
from .numerics import FloatArray, finite_array
from .series import Series
from .simulation import PreparedProblem, SolveResult
from .time import Period


@dataclass(frozen=True, slots=True)
class Control:
    """A controllable exogenous value or equation adjustment at one period.

    Parameters
    ----------
    name : str
        Name of the controlled input or adjusted equation.
    period : Period
        Explicit calendar period to read or evaluate.
    role : str, optional
        Control role: "exo" or equation "adjustment". Default is
        'exo'.
    scale : float | None, optional
        Positive coordinate scale used in numerical acceptance or constraint
        checks. Default is None.

    Notes
    -----
    This is a policy/sensitivity control, not an IV regression instrument.
    role selects 'exo' or 'adjustment'; scale optionally declares a
    physical coordinate scale independently of output and equation units.
    """

    name: str
    period: Period
    role: str = "exo"
    scale: float | None = None

    def __post_init__(self) -> None:
        if self.scale is not None and (
            isinstance(self.scale, bool)
            or not math.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ModelValidationError("control scale must be finite and positive")
        if self.role not in {"exo", "adjustment"}:
            raise ModelValidationError("control role must be exo/adjustment")


@dataclass(frozen=True, slots=True)
class Output:
    """An endogenous variable at one selected period of the solution path.

    Parameters
    ----------
    name : str
        Name of the endogenous variable.
    period : Period
        Explicit calendar period to read or evaluate.
    """

    name: str
    period: Period


def control_values(problem: PreparedProblem, controls: Sequence[Control]) -> FloatArray:
    """Validate unique coordinates and read their initial absolute values."""
    import numpy as np

    if not controls or len({(i.name, i.period, i.role) for i in controls}) != len(
        controls
    ):
        raise ModelValidationError("control coordinates must be nonempty and unique")
    values = []
    for control in controls:
        problem.index.position(control.period)
        allowed = (
            set(problem.model.endogenous)
            if control.role == "adjustment"
            else {v.name for v in problem.model.variables if v.role == "exo"}
        )
        if control.name not in allowed:
            raise ModelValidationError("control name does not match its role")
        mapping = problem.adjustments if control.role == "adjustment" else problem.data
        values.append(
            float(_read(control.name, mapping, control.period))
            if control.name in mapping
            else 0.0
        )
    return np.asarray(values)


@dataclass(frozen=True, slots=True)
class _ControlUpdates:
    """An immutable source path and the coordinates replaced in each scenario."""

    role: str
    name: str
    source: Series
    positions: tuple[int, ...]
    slots: tuple[int, ...]
    domain: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class _InterventionPlan:
    """Reuse validated coordinates; keep values and new problem checks run-local."""

    problem: PreparedProblem
    size: int
    updates: tuple[_ControlUpdates, ...]

    @classmethod
    def bind(
        cls, problem: PreparedProblem, controls: Sequence[Control]
    ) -> _InterventionPlan:
        control_values(problem, controls)
        groups: dict[tuple[str, str], list[tuple[int, Period]]] = {}
        for j, control in enumerate(controls):
            groups.setdefault((control.role, control.name), []).append(
                (j, control.period)
            )
        updates = []
        for (role, name), coordinates in groups.items():
            mapping = problem.adjustments if role == "adjustment" else problem.data
            original = mapping.get(name, 0.0)
            if not isinstance(original, Series):
                original = Series(
                    np.full(problem.index.length, float(original)), index=problem.index
                )
            first = min(
                [original.index.first] + [period for _, period in coordinates],
                key=lambda p: p.ordinal,
            )
            assert original.index.last is not None
            last = max(
                [original.index.last] + [period for _, period in coordinates],
                key=lambda p: p.ordinal,
            )
            original = original.project(first, last)
            updates.append(
                _ControlUpdates(
                    role,
                    name,
                    original,
                    tuple(original.index.position(period) for _, period in coordinates),
                    tuple(j for j, _ in coordinates),
                    problem._variables[name].domain if role == "exo" else None,
                )
            )
        return cls(problem, len(controls), tuple(updates))

    def apply(self, values: FloatArray) -> PreparedProblem:
        values = finite_array(values, ndim=1)
        if len(values) != self.size:
            raise ModelValidationError("control value length mismatch")
        data: dict[str, Value] = dict(self.problem.data)
        adjustments: dict[str, Value] = dict(self.problem.adjustments)
        for update in self.updates:
            selected = [float(values[j]) for j in update.slots]
            if update.domain is not None and any(
                not update.domain[0] <= value <= update.domain[1] for value in selected
            ):
                raise DomainError("control value is outside its variable domain")
            mapping = adjustments if update.role == "adjustment" else data
            buffer = update.source.values.copy()
            buffer[list(update.positions)] = selected
            mapping[update.name] = Series(
                buffer, index=update.source.index, metadata=update.source.metadata
            )
        return replace(self.problem, data=data, adjustments=adjustments)


def intervene(
    problem: PreparedProblem, controls: Sequence[Control], values: FloatArray
) -> PreparedProblem:
    """Apply absolute control values on a new problem without changing boundaries."""
    return _InterventionPlan.bind(problem, controls).apply(values)


def extract(result: SolveResult, outputs: Sequence[Output]) -> FloatArray:
    """Extract labelled coordinates in caller-declared order."""
    import numpy as np

    if not outputs or len(set(outputs)) != len(outputs):
        raise ModelValidationError("output coordinates must be nonempty and unique")
    return np.asarray([result.trajectory[o.name].at(o.period) for o in outputs])


def control_scales(problem: PreparedProblem, controls: Sequence[Control]) -> FloatArray:
    """Explicit physical control scales, separate from target/equation units."""
    return np.asarray(
        [
            item.scale
            if item.scale is not None
            else problem._variables[item.name].scale
            if item.role == "exo"
            else 1.0
            for item in controls
        ]
    )
