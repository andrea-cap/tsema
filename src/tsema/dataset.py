"""Organize named time series and apply data scenarios.

Dataset preserves each series calendar, support and metadata. Operations return
new collections; scenarios describe observation changes without mutating the
original dataset."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from ._name_selection import select_names
from .errors import CalendarMismatch
from .series import Scalar, Series, _support, metadata_copy, real_array
from .time import Calendar


def _restore_dataset(
    data: dict[str, Series], metadata: Mapping[str, Scalar]
) -> Dataset:
    """Restore a trusted Python snapshot through the canonical constructor."""
    return Dataset(data, metadata=metadata)


@dataclass(frozen=True, slots=True, init=False)
class Update:
    """One explicit range replacement or addition, frozen on construction.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    start : object
        Inclusive first period label.
    end : object
        Inclusive final period label.
    values : array_like
        Observed values in period order; numeric series use float64 and NaN for
        missing observations.
    action : str, optional
        Update operation: "replace" or "add". Default is 'replace'.
    """

    name: str
    start: object
    end: object
    values: float | tuple[float, ...]
    action: str

    def __init__(
        self,
        name: str,
        start: object,
        end: object,
        *,
        values: ArrayLike,
        action: str = "replace",
    ) -> None:
        if action not in {"replace", "add"}:
            raise ValueError("scenario action must be replace or add")
        array = real_array(values)
        if array.ndim > 1 or np.any(np.isinf(array)):
            raise ValueError("scenario values must be real and at most one-dimensional")
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self, "start", tuple(start) if isinstance(start, list) else start
        )
        object.__setattr__(self, "end", tuple(end) if isinstance(end, list) else end)
        object.__setattr__(
            self,
            "values",
            float(array) if array.ndim == 0 else tuple(map(float, array)),
        )
        object.__setattr__(self, "action", action)


@dataclass(frozen=True, slots=True)
class Scenario:
    """An ordered tuple of data updates, applied atomically to a Dataset.

    Parameters
    ----------
    updates : tuple[Update, ...]
        Ordered data updates to apply atomically.
    """

    updates: tuple[Update, ...]

    def __post_init__(self) -> None:
        updates = tuple(self.updates)
        if any(not isinstance(update, Update) for update in updates):
            raise TypeError("scenario requires Update objects")
        object.__setattr__(self, "updates", updates)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Dataset(Mapping[str, Series]):
    """A frozen mapping of unique series names; mixed calendars are explicit.

    Parameters
    ----------
    data : Mapping[str, Series]
        Mapping from unique series names to immutable Series objects.
    metadata : Mapping[str, Scalar] | None, optional
        Descriptive scalar metadata, copied into an immutable mapping. Default
        is None.

    Examples
    --------
    >>> from tsema import Series
    >>> data = Dataset({"income": Series([10, 12], start=(2024, 1), freq="Q")})
    >>> data["income"].at((2024, 2))
    12.0
    """

    _data: Mapping[str, Series]
    metadata: Mapping[str, Scalar]

    def __init__(
        self,
        data: Mapping[str, Series],
        *,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> None:
        if not isinstance(data, Mapping):
            raise TypeError("dataset input must be a mapping with unique names")
        items = dict(data)
        if any(
            not isinstance(k, str) or not k or not isinstance(v, Series)
            for k, v in items.items()
        ):
            raise TypeError("dataset requires nonempty string names and Series values")
        object.__setattr__(self, "_data", MappingProxyType(items))
        object.__setattr__(self, "metadata", metadata_copy(metadata))

    def __getitem__(self, key: str) -> Series:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Serialize named series and metadata without serializing mapping proxies."""
        return _restore_dataset, (dict(self), dict(self.metadata))

    def select(self, names: str | Sequence[str]) -> Dataset:
        """Select unique names in the requested order.

        Parameters
        ----------
        names : str | Sequence[str]
            One series name or an ordered sequence; duplicates are rejected.

        Returns
        -------
        Dataset
            New dataset in the requested name order.
        """
        names = select_names(names, label="selected series")
        return Dataset({name: self[name] for name in names}, metadata=self.metadata)

    def rename(self, mapping: Mapping[str, str]) -> Dataset:
        """Rename existing keys, rejecting collisions or nonexistent sources.

        Parameters
        ----------
        mapping : Mapping[str, str]
            Explicit replacement names or series, keyed by existing or added name.

        Returns
        -------
        Dataset
            New dataset preserving series order under the explicit name mapping.
        """
        if set(mapping) - set(self):
            raise KeyError("rename refers to unknown series")
        names = [mapping.get(name, name) for name in self]
        if len(set(names)) != len(names):
            raise ValueError("renaming creates duplicate names")
        return Dataset(
            dict(zip(names, self.values(), strict=True)), metadata=self.metadata
        )

    def with_series(self, mapping: Mapping[str, Series]) -> Dataset:
        """Return a new dataset with explicit additions/replacements.

        Parameters
        ----------
        mapping : Mapping[str, Series]
            Explicit replacement names or series, keyed by existing or added name.

        Returns
        -------
        Dataset
            New dataset containing the explicit additions and replacements.
        """
        return Dataset({**self._data, **mapping}, metadata=self.metadata)

    def combine(
        self,
        names: str | Sequence[str],
        *,
        reduction: str,
        join: str = "outer",
        missing: str = "propagate",
        weights: Sequence[float] | None = None,
    ) -> Series:
        """Combine selected series without changing the dataset.

        Parameters
        ----------
        names : str | Sequence[str]
            One series name or an ordered sequence; duplicates are rejected.
        reduction : str
            Pointwise "sum", "mean", "min" or "max" of the selected named series.
        join : str, optional
            Common support: "inner", "outer", "left" or "right". Default is
            'outer'.
        missing : str, optional
            Missing-value policy: "propagate" or "skip"; an all-missing reduction
            remains missing. Default is 'propagate'.
        weights : Sequence[float] | None, optional
            One weight per input series: nonnegative for means, signed for sums. Weights
            are not accepted for min/max. Default is None.

        Returns
        -------
        Series
            Combined series on the selected common support.
        """
        from .operations import combine_series

        return combine_series(
            tuple(self.select(names).values()),
            reduction=reduction,
            join=join,
            missing=missing,
            weights=weights,
        )

    def coalesce(self, names: str | Sequence[str], *, join: str = "outer") -> Series:
        """Select the first available observation in the named priority order.

        Parameters
        ----------
        names : str | Sequence[str]
            One series name or an ordered sequence; duplicates are rejected.
        join : str, optional
            Common support: "inner", "outer", "left" or "right". Default is
            'outer'.

        Returns
        -------
        Series
            First finite observation at each period, following the declared series
            priority.
        """
        from .operations import coalesce_series

        return coalesce_series(tuple(self.select(names).values()), join=join)

    def align(
        self, *, join: str = "outer", calendar: Calendar | None = None
    ) -> Dataset:
        """Align all same-calendar series; no implicit frequency conversion.

        Parameters
        ----------
        join : str, optional
            Common support: "inner", "outer", "left" or "right". Default is
            'outer'.
        calendar : Calendar | None, optional
            Calendar that validates labels and defines period succession. No
            frequency conversion is inferred. Default is None.

        Returns
        -------
        Dataset
            Inputs projected onto the requested common support, without frequency
            conversion.
        """
        if join not in {"inner", "outer", "left", "right"}:
            raise ValueError("invalid alignment join")
        if not len(self):
            return self
        series = list(self.values())
        expected = calendar or series[0].calendar
        if any(s.calendar != expected for s in series):
            raise CalendarMismatch(
                "convert calendars explicitly before dataset alignment"
            )
        index = series[0].index
        for item in series[1:]:
            index = _support(index, item.index, join)
        return Dataset(
            {name: s._onto(index) for name, s in self.items()}, metadata=self.metadata
        )

    def apply_scenario(self, scenario: Scenario) -> Dataset:
        """Validate every original selection before applying ordered updates.

        Parameters
        ----------
        scenario : Scenario
            Ordered immutable set of explicit data updates.

        Returns
        -------
        Dataset
            New dataset after all original selections have been validated and
            updates applied.
        """
        for update in scenario.updates:
            original = self[update.name]
            original.index.position(update.start)
            original.index.position(update.end)
            original.replace_periods(update.start, update.end, values=update.values)
        result = dict(self._data)
        for update in scenario.updates:
            source = result[update.name]
            values = update.values
            if update.action == "add":
                selected = source.between(update.start, update.end)
                values = selected.values + np.asarray(values)
            result[update.name] = source.replace_periods(
                update.start, update.end, values=values
            )
        return Dataset(result, metadata=self.metadata)
