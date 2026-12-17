"""Immutable tabular results independent of optional display and file adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING

from ._name_selection import select_names
from .dataset import Dataset
from .errors import ModelValidationError
from .time import Period

if TYPE_CHECKING:
    from .simulation import SolveResult


@dataclass(frozen=True, slots=True)
class ResultTable:
    """Labelled result rows for inspection and optional pandas export.

    Attributes
    ----------
    columns : tuple[str, ...]
        Unique ordered column names.
    rows : tuple[tuple[object, ...], ...]
        Records in column order. Period cells retain their calendar labels.
    metadata : Mapping[str, str | int | float]
        Interpretation, provenance and replication counts.

    Notes
    -----
    to_frame(table) uses the existing optional pandas adapter. Its DataFrame can
    be exported with frame.to_csv(path, index=False); this is a result report,
    distinct from the native observation format read by read_csv().
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    metadata: Mapping[str, str | int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        columns = tuple(self.columns)
        rows = tuple(tuple(row) for row in self.rows)
        if len(set(columns)) != len(columns) or any(
            not isinstance(c, str) or not c for c in columns
        ):
            raise ModelValidationError("result columns must be unique nonempty names")
        if any(len(row) != len(columns) for row in rows):
            raise ModelValidationError("result rows must match columns")
        if any(
            v is not None and not isinstance(v, (str, Real, Period))
            for row in rows
            for v in row
        ):
            raise ModelValidationError(
                "result cells must be immutable labels or scalar values"
            )
        if any(
            not isinstance(k, str) or not isinstance(v, (str, Real))
            for k, v in self.metadata.items()
        ):
            raise ModelValidationError(
                "result metadata requires string keys and scalar values"
            )
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


def compare_scenarios(
    baseline: SolveResult | Dataset,
    scenarios: Mapping[str, SolveResult | Dataset],
    *,
    variables: str | Sequence[str] | None = None,
) -> ResultTable:
    """Compare scenario paths on exactly the baseline's labelled periods.

    Parameters
    ----------
    baseline : SolveResult | Dataset
        Accepted baseline solution or dataset.
    scenarios : Mapping[str, SolveResult | Dataset]
        Named accepted scenario solutions or datasets, in display order.
    variables : str | Sequence[str] | None, optional
        A single baseline name or an ordered sequence. None selects all;
        duplicates and non-string elements are rejected.

    Returns
    -------
    ResultTable
        Columns period, variable, scenario, value, baseline and difference.

    Notes
    -----
    Compared series must have identical indices. Missing values remain missing;
    horizons are never silently intersected. Differences are in the series' units,
    not percentages or causal effects inferred from the scenario names.
    """
    from .simulation import SolveResult

    def path(value: SolveResult | Dataset) -> Dataset:
        if isinstance(value, SolveResult):
            if not value.success:
                raise ModelValidationError(
                    "scenario comparisons require accepted solutions"
                )
            return value.trajectory
        if not isinstance(value, Dataset):
            raise ModelValidationError(
                "scenario paths must be datasets or solve results"
            )
        return value

    base = path(baseline)
    names = (
        tuple(base) if variables is None else select_names(variables, label="variables")
    )
    if set(names) - set(base):
        raise ModelValidationError("unknown comparison variables")
    rows = []
    for scenario, value in scenarios.items():
        if not isinstance(scenario, str) or not scenario:
            raise ModelValidationError("scenario names must be nonempty strings")
        candidate = path(value)
        for name in names:
            if name not in candidate or candidate[name].index != base[name].index:
                raise ModelValidationError(
                    f"scenario {scenario}: {name} must match baseline periods"
                )
            for period, observed, reference in zip(
                base[name].index, candidate[name].values, base[name].values, strict=True
            ):
                rows.append(
                    (
                        period,
                        name,
                        scenario,
                        float(observed),
                        float(reference),
                        float(observed - reference),
                    )
                )
    return ResultTable(
        ("period", "variable", "scenario", "value", "baseline", "difference"),
        tuple(rows),
        {"difference": "scenario minus baseline; original variable units"},
    )
