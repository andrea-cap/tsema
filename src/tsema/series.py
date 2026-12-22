"""Store and transform immutable time series with labelled periods.

Series combines read-only NumPy values, a regular calendar index and descriptive
metadata. Arithmetic, temporal operations and windows preserve explicit
support and missing-observation policies."""

from __future__ import annotations

import math
import operator
from calendar import monthrange
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from types import MappingProxyType
from typing import Any, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .errors import CalendarMismatch, DomainError, InvalidIndex, MissingObservation
from .time import Calendar, Label, Period, PeriodIndex, integer

Scalar = str | int | float | bool | None
FloatArray = NDArray[np.float64]


def _format_value(value: float) -> str:
    return "NaN" if math.isnan(value) else format(value, ".8g")


def _restore_series(
    values: FloatArray, index: PeriodIndex, metadata: Mapping[str, Scalar]
) -> Series:
    """Reconstruct trusted Python snapshots through the validating constructor."""
    return Series(values, index=index, metadata=metadata)


def real_array(values: ArrayLike) -> FloatArray:
    """Convert real data without silently discarding imaginary components."""
    if np.iscomplexobj(values):
        raise DomainError("complex observations are not supported")
    return np.asarray(values, dtype=np.float64)


def metadata_copy(value: Mapping[str, Scalar] | None) -> Mapping[str, Scalar]:
    """Copy scalar-only metadata so no mutable input can alter an object."""
    out = dict(value or {})
    for key, item in out.items():
        if not isinstance(key, str) or type(item) not in (
            str,
            int,
            float,
            bool,
            type(None),
        ):
            raise TypeError(
                "metadata requires string keys and scalar values (text, real numbers, booleans or None)"
            )
        if isinstance(item, float) and not np.isfinite(item):
            raise DomainError("metadata numbers must be finite")
    return MappingProxyType(out)


def _support(left: PeriodIndex, right: PeriodIndex, join: str) -> PeriodIndex:
    """Compute a calendar-qualified join, handling empty supports explicitly."""
    if left.calendar != right.calendar:
        raise CalendarMismatch("alignment requires matching calendars")
    if join == "left":
        return left
    if join == "right":
        return right
    if join not in {"inner", "outer"}:
        raise ValueError("join must be inner, outer, left or right")
    if join == "outer" and (not len(left) or not len(right)):
        return left if len(left) else right
    a, b = left.first.ordinal, right.first.ordinal
    if join == "inner":
        start, stop = max(a, b), min(a + len(left), b + len(right))
        if not len(left) or not len(right):
            stop = start
    else:
        start, stop = min(a, b), max(a + len(left), b + len(right))
    return PeriodIndex(
        left.calendar, left.calendar.from_ordinal(start), max(0, stop - start)
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Series:
    """A float64 series with an immutable index, values and scalar metadata.

    Parameters
    ----------
    values : array-like
        One-dimensional real observations. NaN represents missing data.
    start : tuple of int, optional
        First observation's (year, period), with one-based periods. Required
        with freq; the number of observations determines the support length.
    freq : int or str, optional
        Positive annual period count or Y/S/Q/M/W/D code. Daily/weekly use
        366/53 slots; 24/36 use civil half-month/ten-day partitions.
    index : PeriodIndex, optional
        Advanced explicit calendar, origin and matching length. Mutually
        exclusive with start and freq, including for Gregorian/ISO calendars.
    metadata : mapping, optional
        Descriptive scalar fields, without implicit scaling.

    Notes
    -----
    Observations are stored on immutable bytes, rather than a writable array
    whose write flag could be re-enabled. Empty series are supported.
    """

    index: PeriodIndex
    _values: FloatArray
    metadata: Mapping[str, Scalar]

    def __init__(
        self,
        values: ArrayLike,
        *,
        start: tuple[int, int] | None = None,
        freq: int | str | None = None,
        index: PeriodIndex | None = None,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> None:
        array = real_array(values)
        if array.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if index is not None:
            if start is not None or freq is not None:
                raise ValueError("index is mutually exclusive with start and freq")
            if not isinstance(index, PeriodIndex):
                raise TypeError("index must be a PeriodIndex")
        else:
            if start is None or freq is None:
                raise ValueError("provide index or both start and freq")
            index = PeriodIndex(Calendar.from_frequency(freq), start, len(array))
        if len(array) != len(index):
            raise ValueError("values must be one-dimensional and match index length")
        if np.any(np.isinf(array)):
            raise DomainError("infinite observations are not valid stored data")
        object.__setattr__(self, "index", index)
        object.__setattr__(
            self, "_values", np.frombuffer(array.tobytes(), dtype=np.float64)
        )
        object.__setattr__(self, "metadata", metadata_copy(metadata))

    @classmethod
    def empty(cls, *, calendar: Calendar, origin: object) -> Series:
        """Construct empty support with an explicit valid origin.

        Parameters
        ----------
        calendar : Calendar
            Calendar that validates labels and defines period succession. No
            frequency conversion is inferred.
        origin : object
            Valid first period retained by an empty support.

        Returns
        -------
        Series
            Empty series retaining the explicit calendar and origin.
        """
        return cls([], index=PeriodIndex(calendar, origin, 0))

    @property
    def values(self) -> FloatArray:
        """Return observations backed by an immutable buffer."""
        return self._values

    @property
    def calendar(self) -> Calendar:
        """Return the index calendar."""
        return self.index.calendar

    @property
    def start(self) -> Label:
        """Return the first label, retaining the origin for an empty series."""
        return self.index.first.label

    @property
    def end(self) -> Label | None:
        """Return the last label, or None when the series is empty."""
        last = self.index.last
        return last.label if last is not None else None

    @property
    def freq(self) -> int | None:
        """Return periods per year, or None for actual Gregorian/ISO calendars.

        The calendar retains the full time semantics; equal counts alone do
        not establish compatible calendars.
        """
        return self.calendar.periods_per_year

    def __len__(self) -> int:
        return len(self.index)

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Serialize Python state while restoring immutable storage on loading."""
        return _restore_series, (self.values, self.index, dict(self.metadata))

    def __bool__(self) -> bool:
        raise TypeError("a Series has no implicit truth value")

    def period_at(self, position: int) -> Period:
        """Return the period at a Python position.

        Parameters
        ----------
        position : int
            Zero-based array position.

        Returns
        -------
        Period
            Calendar-qualified period at the requested zero-based position.
        """
        return self.index.at(position)

    def at(self, period: object) -> float:
        """Read one explicit calendar period.

        Parameters
        ----------
        period : object
            Explicit calendar period to read or evaluate.

        Returns
        -------
        float
            Value at the exact requested calendar period.
        """
        return float(self.values[self.index.position(period)])

    @overload
    def __getitem__(self, key: int) -> float: ...

    @overload
    def __getitem__(self, key: slice) -> Series: ...

    @overload
    def __getitem__(self, key: list[Any] | str | date) -> float | Series: ...

    def __getitem__(self, key: int | slice | list[Any] | str | date) -> float | Series:
        """Select Python positions, year/period lists, or ISO date intervals.

        ``s[[year, period]]`` and ``s[[[year, period]]]`` select a scalar;
        ``s[[[year, period], [year, period]]]`` selects an inclusive interval.
        Date/year/month strings and slash-delimited open/closed date ranges
        are supported in calendars with the corresponding civil meaning.
        """
        if isinstance(key, list):
            if len(key) == 2 and all(
                isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))
                for x in key
            ):
                return self.at(self._year_period(key))
            if len(key) == 1:
                return self.at(self._year_period(key[0]))
            if len(key) == 2:
                return self.between(
                    self._year_period(key[0]), self._year_period(key[1])
                )
            raise InvalidIndex("use [year, period], [[year, period]], or [start, end]")
        if isinstance(key, date):
            return self.at(self.calendar.containing(key))
        if isinstance(key, str):
            if "/" not in key and ("-P" in key or "-W" in key or key.startswith("(")):
                return self.at(self.calendar.period(key))
            if "/" not in key and len(key) == 10:
                return self.at(self._date_endpoint(key, False))
            if key.count("/") > 1:
                raise InvalidIndex("date ranges use one slash between endpoints")
            parts = key.split("/")
            if len(parts) == 1:
                return self.between(
                    self._date_endpoint(key, False), self._date_endpoint(key, True)
                )
            range_start = (
                self._date_endpoint(parts[0], False) if parts[0] else self.index.first
            )
            range_end = (
                self._date_endpoint(parts[1], True) if parts[1] else self.index.last
            )
            return (
                self.between(range_start, range_end)
                if range_end is not None
                else self[:0]
            )
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                raise InvalidIndex("only unit-step slices preserve this regular index")
            count = max(0, stop - start)
            origin = self.index.first.shift(start) if count else self.index.first
            return Series(
                self.values[start:stop],
                index=PeriodIndex(self.calendar, origin, count),
                metadata=self.metadata,
            )
        return float(self.values[self.index.position(self.index.at(key))])

    def _year_period(self, pair: object) -> Period:
        """Interpret positive integer year/period coordinates in this calendar."""
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise InvalidIndex("year/period coordinates need exactly two integers")
        year, part = (integer(x, "year/period component") for x in pair)
        if year < 1 or part < 1:
            raise InvalidIndex("year and period must be positive")
        if self.calendar.kind != "gregorian-day":
            return self.calendar.period((year, part))
        try:
            day = date(year, 1, 1) + timedelta(days=part - 1)
        except (ValueError, OverflowError) as exc:
            raise InvalidIndex("invalid year/day-of-year coordinate") from exc
        if day.year != year:
            raise InvalidIndex("day-of-year does not exist in this civil year")
        return self.calendar.period(day)

    def _date_endpoint(self, text: str, end: bool) -> Period:
        """Resolve a year, month or exact ISO date to a range boundary."""
        try:
            if len(text) == 4 and text.isdigit():
                year = int(text)
                if self.calendar.kind in {
                    "fixed",
                    "month-partition",
                    "year-day",
                    "year-week",
                }:
                    return self.calendar.period(
                        (year, int(self.calendar.periods_per_year or 0) if end else 1)
                    )
                if self.calendar.kind == "iso-week":
                    week = date(year, 12, 28).isocalendar().week if end else 1
                    return self.calendar.period((year, week))
                return self.calendar.period(
                    date(year, 12, 31) if end else date(year, 1, 1)
                )
            if len(text) == 7 and text[4] == "-":
                year, month = int(text[:4]), int(text[5:])
                if (
                    end
                    and month == 12
                    and self.calendar.kind in {"year-day", "year-week"}
                ):
                    return self.calendar.period(
                        (year, int(self.calendar.periods_per_year or 0))
                    )
                day = date(year, month, monthrange(year, month)[1] if end else 1)
            elif len(text) == 10:
                day = date.fromisoformat(text)
            else:
                raise InvalidIndex("use YYYY, YYYY-MM, YYYY-MM-DD or start/end")
            return self.calendar.containing(day)
        except (ValueError, OverflowError) as exc:
            if isinstance(exc, InvalidIndex):
                raise
            raise InvalidIndex(f"invalid date selector {text!r}") from exc

    def _onto(self, index: PeriodIndex) -> Series:
        """Reindex on a same-calendar support, filling absent periods with NaN."""
        if index.calendar != self.calendar:
            raise CalendarMismatch("projection requires matching calendars")
        output = np.full(len(index), np.nan)
        shift = self.index.first.ordinal - index.first.ordinal
        target = max(0, shift)
        source = max(0, -shift)
        count = min(len(self) - source, len(index) - target)
        if count > 0:
            output[target : target + count] = self.values[source : source + count]
        return Series(output, index=index, metadata=self.metadata)

    def between(self, start: object, end: object) -> Series:
        """Select the intersection with an inclusive period range.

        Parameters
        ----------
        start : object
            Inclusive first period label.
        end : object
            Inclusive final period label.

        Returns
        -------
        Series
            Series restricted to the intersection with the inclusive requested
            interval.
        """
        a, b = self.calendar.period(start), self.calendar.period(end)
        if b.ordinal < a.ordinal:
            raise InvalidIndex("end precedes start")
        requested = PeriodIndex(self.calendar, a, b.ordinal - a.ordinal + 1)
        return self._onto(_support(self.index, requested, "inner"))

    def project(self, start: object, end: object) -> Series:
        """Project to an exact inclusive range, filling outside support with NaN.

        Parameters
        ----------
        start : object
            Inclusive first period label.
        end : object
            Inclusive final period label.

        Returns
        -------
        Series
            Series on the exact requested interval, with NaN outside the original
            support.
        """
        a, b = self.calendar.period(start), self.calendar.period(end)
        if b.ordinal < a.ordinal:
            raise InvalidIndex("end precedes start")
        return self._onto(PeriodIndex(self.calendar, a, b.ordinal - a.ordinal + 1))

    def replace_periods(
        self,
        start: object,
        end: object,
        *,
        values: ArrayLike,
        extend: bool = False,
    ) -> Series:
        """Replace an inclusive range atomically, with explicit extension opt-in.

        Parameters
        ----------
        start : object
            Inclusive first period label.
        end : object
            Inclusive final period label.
        values : array_like
            Observed values in period order; numeric series use float64 and NaN for
            missing observations.
        extend : bool, optional
            Allow the replacement range to enlarge the series support. Default is
            False.

        Returns
        -------
        Series
            New series with the requested inclusive period range replaced.
        """
        a, b = self.calendar.period(start), self.calendar.period(end)
        if b.ordinal < a.ordinal:
            raise InvalidIndex("end precedes start")
        selection = PeriodIndex(self.calendar, a, b.ordinal - a.ordinal + 1)
        support = _support(self.index, selection, "outer") if extend else self.index
        first = a.ordinal - support.first.ordinal
        last = first + len(selection)
        if first < 0 or last > len(support):
            raise InvalidIndex("replacement is outside support; use extend=True")
        replacement = real_array(values)
        if replacement.ndim > 1 or (
            replacement.ndim == 1 and len(replacement) != len(selection)
        ):
            raise ValueError(
                "replacement must be scalar or exactly match selected length"
            )
        data = self._onto(support).values.copy()
        data[first:last] = replacement
        return Series(data, index=support, metadata=self.metadata)

    def replace_positions(self, indices: Sequence[int], values: ArrayLike) -> Series:
        """Replace unique validated Python positions without changing support.

        Parameters
        ----------
        indices : Sequence[int]
            Zero-based positions to replace; repeated positions are invalid.
        values : array_like
            Observed values in period order; numeric series use float64 and NaN for
            missing observations.

        Returns
        -------
        Series
            New series with the requested array positions replaced.
        """
        positions = [self.index.position(self.index.at(i)) for i in indices]
        if len(set(positions)) != len(positions):
            raise InvalidIndex("replacement positions must be unique")
        replacement = real_array(values)
        if replacement.ndim > 1 or (
            replacement.ndim == 1 and len(replacement) != len(positions)
        ):
            raise ValueError("replacement length differs from position count")
        data = self.values.copy()
        data[positions] = replacement
        return Series(data, index=self.index, metadata=self.metadata)

    def shift_values(self, periods: int) -> Series:
        """Delay values for positive shifts, changing support rather than data.

        Parameters
        ----------
        periods : int
            Integer delay. Positive values move observations to later period
            labels.

        Returns
        -------
        Series
            Series with shifted period labels and unchanged observation values.
        """
        origin = self.index.first.shift(integer(periods, "periods"))
        return Series(
            self.values,
            index=PeriodIndex(self.calendar, origin, len(self)),
            metadata=self.metadata,
        )

    def difference(self, periods: int = 1, order: int = 1) -> Series:
        """Compute repeated lag differences on the complete shared support.

        Parameters
        ----------
        periods : int, optional
            Positive lag between the observations being differenced. Default is 1.
        order : int, optional
            Positive number of successive differences to apply. Default is 1.

        Returns
        -------
        Series
            Repeated differences on the support with all required lags available.
        """
        periods, order = integer(periods, "periods"), integer(order, "order")
        if min(periods, order) < 1:
            raise ValueError("periods and order must be positive")
        result = self
        for _ in range(order):
            result = result - result.shift_values(periods)
        return result

    def growth(
        self, periods: int = 1, kind: str = "percent", annualize: bool = False
    ) -> Series:
        """Compute log or percent growth with explicit real-domain checks.

        Parameters
        ----------
        periods : int, optional
            Positive integer lag between observations. Default is one.
        kind : str, optional
            Growth definition: "percent" or "log". Default is 'percent'.
        annualize : bool, optional
            Express percent growth at an annual rate using the series frequency.
            Default is False.

        Returns
        -------
        Series
            Log or percent changes on the support with all required lags available.

        Raises
        ------
        DomainError
            If observed values violate the selected real growth-rate domain.
        """
        periods = integer(periods, "periods")
        if periods < 1 or kind not in {"percent", "log"}:
            raise ValueError("positive periods and percent/log kind are required")
        current, previous = align(self, self.shift_values(periods))
        if kind == "log":
            if annualize:
                raise ValueError("annualize applies to percent growth only")
            return current.log() - previous.log()
        ratio = current / previous
        if annualize:
            if self.calendar.kind not in {
                "fixed",
                "month-partition",
                "year-day",
                "year-week",
            }:
                raise ValueError(
                    "annualization requires a fixed periods-per-year calendar"
                )
            ratio = ratio ** (int(self.calendar.periods_per_year or 0) / periods)
            if np.any(
                (
                    current.values
                    / np.where(previous.values == 0, np.nan, previous.values)
                )
                <= 0
            ):
                raise DomainError("annualized growth requires a positive ratio")
        return (ratio - 1) * 100

    def _unary(
        self,
        function: Callable[[FloatArray], Any],
        domain: NDArray[np.bool_] | None = None,
    ) -> Series:
        """Evaluate a domain-checked transform and discard derived metadata."""
        if domain is not None and np.any(domain):
            i = int(np.flatnonzero(domain)[0])
            raise DomainError(f"invalid mathematical input at {self.period_at(i)}")
        with np.errstate(all="ignore"):
            result = function(self.values)
        invalid = ~np.isnan(self.values) & ~np.isfinite(result)
        if np.any(invalid):
            raise DomainError("transform produced a non-finite real observation")
        return Series(result, index=self.index)

    def log(self) -> Series:
        """Take the real logarithm of positive observations; preserve missing.

        Returns
        -------
        Series
            Natural logarithms with NaN observations preserved.

        Raises
        ------
        DomainError
            If a nonmissing observation is not positive.
        """
        return self._unary(np.log, self.values <= 0)

    def exp(self) -> Series:
        """Exponentiate observations, rejecting overflow.

        Returns
        -------
        Series
            Exponentiated observations with NaN observations preserved.
        """
        return self._unary(np.exp)

    def sqrt(self) -> Series:
        """Take square roots on nonnegative observations.

        Returns
        -------
        Series
            Square roots with NaN observations preserved.

        Raises
        ------
        DomainError
            If a nonmissing observation is negative.
        """
        return self._unary(np.sqrt, self.values < 0)

    def __abs__(self) -> Series:
        return self._unary(np.abs)

    def __neg__(self) -> Series:
        return self._unary(np.negative)

    def __pos__(self) -> Series:
        return self._unary(np.positive)

    def _binary(
        self, other: object, function: Callable[..., Any], reverse: bool = False
    ) -> Series:
        """Align numeric operands and reject newly introduced non-finite values."""
        a: Any
        b: Any
        if isinstance(other, Series):
            left, right = align(self, other)
            a, b, index = left.values, right.values, left.index
        elif isinstance(other, (int, float, np.number)) and not isinstance(
            other, (bool, complex, np.complexfloating)
        ):
            if not np.isfinite(other):
                raise DomainError("scalar operands must be finite")
            a, b, index = self.values, other, self.index
        else:
            return NotImplemented
        if reverse:
            a, b = b, a
        with np.errstate(all="ignore"):
            result = function(a, b)
        valid = ~np.isnan(a) & ~np.isnan(b)
        if np.any(valid & ~np.isfinite(result)):
            raise DomainError("arithmetic is outside the finite real domain")
        return Series(result, index=index)

    def __add__(self, other: object) -> Series:
        return self._binary(other, np.add)

    __radd__ = __add__

    def __sub__(self, other: object) -> Series:
        return self._binary(other, np.subtract)

    def __rsub__(self, other: object) -> Series:
        return self._binary(other, np.subtract, True)

    def __mul__(self, other: object) -> Series:
        return self._binary(other, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Series:
        return self._binary(other, np.divide)

    def __rtruediv__(self, other: object) -> Series:
        return self._binary(other, np.divide, True)

    def __pow__(self, other: object) -> Series:
        return self._binary(other, np.power)

    def __rpow__(self, other: object) -> Series:
        return self._binary(other, np.power, True)

    def _compare(self, other: object, function: Callable[..., Any]) -> BooleanSeries:
        """Compare on common support, preserving unknown observations."""
        if isinstance(other, Series):
            a, right = align(self, other)
            b: Any = right.values
        elif isinstance(other, (int, float)) and np.isfinite(other):
            a, b = self, other
        else:
            raise TypeError("comparisons require a finite scalar or Series")
        missing = np.isnan(a.values) | np.isnan(b)
        result = function(a.values, b)
        return BooleanSeries(
            [None if m else bool(v) for m, v in zip(missing, result, strict=True)],
            index=a.index,
        )

    def __eq__(self, other: object) -> BooleanSeries:  # type: ignore[override]
        return self._compare(other, operator.eq)

    def __ne__(self, other: object) -> BooleanSeries:  # type: ignore[override]
        return self._compare(other, operator.ne)

    def __lt__(self, other: object) -> BooleanSeries:
        return self._compare(other, operator.lt)

    def __le__(self, other: object) -> BooleanSeries:
        return self._compare(other, operator.le)

    def __gt__(self, other: object) -> BooleanSeries:
        return self._compare(other, operator.gt)

    def __ge__(self, other: object) -> BooleanSeries:
        return self._compare(other, operator.ge)

    def rolling(
        self,
        offsets: Sequence[int] | None = None,
        *,
        window: int | None = None,
        reduction: str,
        missing: str = "propagate",
        cancellation_rtol: float = 1e-12,
        method: str = "auto",
    ) -> Series:
        """Calculate a moving sum or mean over a trailing or custom window.

        Parameters
        ----------
        offsets : Sequence[int] | None, optional
            Nonempty sequence of distinct integer offsets relative to the result
            period. Use offsets for centered, forward or nonconsecutive windows,
            such as (-8, -4, 0) for the same quarter over three years. Default is None.
        window : int | None, optional
            Positive number of consecutive periods ending at the current period.
            For example, window=3 is equivalent to offsets=(-2, -1, 0).
            Default is None. Supply exactly one of window and offsets.
        reduction : str
            Window reduction: "sum" or "mean".
        missing : str, optional
            Missing-value policy: "propagate" or "skip"; an all-missing reduction
            remains missing. Default is 'propagate'.
        cancellation_rtol : float, optional
            Relative roundoff threshold used to recompute uncertain rolling sums.
            Default is 1e-12.
        method : str, optional
            Rolling algorithm: "auto", "direct" or "prefix". All preserve complete-
            window support and missing-value policy. Default is 'auto'.

        Returns
        -------
        Series
            Window-reduced series on complete-window support.

        Notes
        -----
        Insufficient support returns an empty series. Missing observations do
        not extend the support; skip still leaves an all-missing window missing.
        method selects auto, direct convolution or screened prefix sums for
        consecutive periods. Auto uses prefix for widths >=1024. Nonconsecutive
        offsets require auto. cancellation_rtol controls accurate re-summation
        of windows affected by floating-point cancellation.
        """
        if (
            isinstance(cancellation_rtol, bool)
            or not math.isfinite(cancellation_rtol)
            or cancellation_rtol < 0
        ):
            raise ValueError("cancellation tolerance must be finite and nonnegative")
        if (window is None) == (offsets is None):
            raise ValueError("supply exactly one of window and offsets")
        if window is not None:
            width = integer(window, "window")
            if width < 1:
                raise ValueError("window must be positive")
            first, last = 1 - width, 0
            consecutive = True
        else:
            assert offsets is not None
            offsets = [integer(x, "offset") for x in offsets]
            width = len(offsets)
            if not width or len(set(offsets)) != width:
                raise ValueError("window offsets must be nonempty and unique")
            first, last = min(offsets), max(offsets)
            consecutive = last - first + 1 == width
        if method not in {"auto", "direct", "prefix"} or (
            method != "auto" and not consecutive
        ):
            raise ValueError("rolling method requires contiguous sum/mean offsets")
        reduce = _reducer(reduction, missing)
        lo, hi = max(0, -first), min(len(self), len(self) - last)
        if hi <= lo:
            return Series.empty(calendar=self.calendar, origin=self.index.first)
        if consecutive:
            from .numerics import window_sums

            source = self.values[lo + first : hi + last]
            total, count = window_sums(
                source,
                width,
                method=("prefix" if width >= 1024 else "direct")
                if method == "auto"
                else method,
                cancellation_rtol=cancellation_rtol,
                require_complete=missing == "propagate",
            )
            values = (
                total
                if reduction == "sum"
                else np.divide(
                    total, count, out=np.full_like(total, np.nan), where=count > 0
                )
            )
            values[
                (count == 0) | ((count != width) if missing == "propagate" else False)
            ] = np.nan
        else:
            positions = np.asarray(offsets)
            values = [reduce(self.values[i + positions]) for i in range(lo, hi)]
        return Series(
            values, index=PeriodIndex(self.calendar, self.period_at(lo), len(values))
        )

    def cumulative(
        self, *, reduction: str, reset: str | None = None, missing: str = "propagate"
    ) -> Series:
        """Accumulate, optionally resetting at civil or fixed calendar boundaries.

        Parameters
        ----------
        reduction : str
            Cumulative reduction: "sum" or "product".
        reset : str | None, optional
            Reset at "year" or "month" boundaries where supported, or None for one
            recurrence over the support. Default is None.
        missing : str, optional
            Missing-value policy: "propagate" or "skip"; an all-missing reduction
            remains missing. Default is 'propagate'.

        Returns
        -------
        Series
            Cumulative values on the original support under the requested
            reset/missing policy.
        """
        _reducer(reduction, missing, product=True)
        if reduction not in {"sum", "product"} or reset not in {None, "year", "month"}:
            raise ValueError("invalid cumulative reduction or reset")
        out = []
        group: object = object()
        aggregate = 0.0 if reduction == "sum" else 1.0
        seen, poisoned = False, False
        for i, value in enumerate(self.values):
            period = self.period_at(i)
            if reset == "month":
                if self.calendar.kind not in {
                    "gregorian-day",
                    "year-day",
                    "month-partition",
                } and self.calendar != Calendar.fixed(12):
                    raise ValueError(
                        "monthly reset requires daily or monthly observations"
                    )
                if (
                    self.calendar.kind == "year-day"
                    and isinstance(period.label, tuple)
                    and period.label[1] == 366
                ):
                    key: object = (period.label[0], 12)
                else:
                    day = self.calendar.bounds(period)[0]
                    key = (day.year, day.month)
            elif reset == "year":
                key = (
                    period.label.year
                    if isinstance(period.label, date)
                    else period.label[0]
                )
            else:
                key = None
            if key != group:
                aggregate = 0.0 if reduction == "sum" else 1.0
                seen, poisoned, group = False, False, key
            if np.isnan(value):
                poisoned |= missing == "propagate"
            else:
                aggregate = (
                    aggregate + float(value)
                    if reduction == "sum"
                    else aggregate * float(value)
                )
                seen = True
            out.append(aggregate if seen and not poisoned else np.nan)
        return Series(out, index=self.index)

    def trim(self) -> Series:
        """Remove only leading/trailing missing observations.

        Returns
        -------
        Series
            Series without leading or trailing missing observations.
        """
        positions = np.flatnonzero(~np.isnan(self.values))
        return (
            self[int(positions[0]) : int(positions[-1]) + 1]
            if len(positions)
            else self[:0]
        )

    def rebase(
        self, start: object, end: object, *, statistic: str = "mean", level: float = 100
    ) -> Series:
        """Rebase to a complete finite mean or one declared base observation.

        Parameters
        ----------
        start : object
            Inclusive first period label.
        end : object
            Inclusive final period label.
        statistic : str, optional
            Base statistic: "mean" over the interval or "single" for one base
            observation. Default is "mean".
        level : float, optional
            Value assigned to the base interval, normally 100. Default is 100.

        Returns
        -------
        Series
            Series in base-index units on the original support.
        """
        self.index.position(start)
        self.index.position(end)
        base = self.between(start, end)
        if np.any(np.isnan(base.values)):
            raise MissingObservation("base interval contains missing observations")
        if statistic == "mean":
            denominator = float(np.mean(base.values))
        elif statistic == "single" and len(base) == 1:
            denominator = float(base.values[0])
        else:
            raise ValueError("statistic must be mean, or single over one observation")
        return self / denominator * level

    def inspect(self) -> dict[str, object]:
        """Report support and finite-data magnitude without display side effects.

        Returns
        -------
        dict[str, object]
            Support, metadata and finite-value magnitude information without
            printing.
        """
        finite = self.values[~np.isnan(self.values)]
        peak = float(np.max(np.abs(finite))) if len(finite) else None
        return {
            "calendar": self.calendar.id,
            "start": self.index.first,
            "end": self.index.last,
            "count": len(self),
            "missing": len(self) - len(finite),
            "magnitude": None
            if peak is None
            else int(np.floor(np.log10(peak)))
            if peak
            else 0,
        }

    def __repr__(self) -> str:
        return f"Series({self.values.tolist()!r}, index={self.index!r}, metadata={dict(self.metadata)!r})"

    def __str__(self) -> str:
        rows = [
            f"Series [{self.calendar._frequency_label()}] ({len(self)} observations)"
        ]
        rows.extend(
            f"{p}: {_format_value(float(v))}"
            for p, v in zip(self.index, self.values, strict=True)
        )
        return "\n".join(rows)


def _reducer(
    reduction: str, missing: str, product: bool = False
) -> Callable[[FloatArray], float]:
    """Validate a reduction policy and preserve all-missing results."""
    allowed = {"sum", "mean", "product"} if product else {"sum", "mean"}
    if reduction not in allowed or missing not in {"propagate", "skip"}:
        raise ValueError("invalid reduction or missing policy")

    def reduce(values: FloatArray) -> float:
        valid = values[~np.isnan(values)]
        if not len(valid) or (missing == "propagate" and len(valid) != len(values)):
            return float("nan")
        if reduction == "sum":
            return float(np.sum(valid))
        if reduction == "mean":
            return float(np.mean(valid))
        return float(np.prod(valid))

    return reduce


def align(left: Series, right: Series, *, join: str = "inner") -> tuple[Series, Series]:
    """Align two series on an explicitly selected compatible support.

    Parameters
    ----------
    left : Series
        First operand; its role and support follow the selected operation.
    right : Series
        Second operand; its role and support follow the selected operation.
    join : str, optional
        Common support: "inner", "outer", "left" or "right". Default is
        'inner'.

    Returns
    -------
    tuple[Series, Series]
        Inputs projected onto the requested common support, without frequency
        conversion.
    """
    index = _support(left.index, right.index, join)
    return left._onto(index), right._onto(index)


@dataclass(frozen=True, slots=True, init=False)
class BooleanSeries:
    """Immutable indexed booleans with explicit unknown values.

    Parameters
    ----------
    values : Sequence[bool | None]
        Boolean observations; None denotes an unknown value.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    """

    values: tuple[bool | None, ...]
    index: PeriodIndex

    def __init__(self, values: Sequence[bool | None], *, index: PeriodIndex) -> None:
        if not isinstance(index, PeriodIndex):
            raise TypeError("index must be a PeriodIndex")
        if len(values) != len(index) or any(
            type(x) not in (bool, type(None)) for x in values
        ):
            raise ValueError("boolean values must be bool/None and match index length")
        object.__setattr__(self, "values", tuple(values))
        object.__setattr__(self, "index", index)

    def __bool__(self) -> bool:
        if len(self.values) != 1 or self.values[0] is None:
            raise TypeError("multiple or unknown boolean values are ambiguous")
        return bool(self.values[0])

    def __len__(self) -> int:
        return len(self.index)

    def __invert__(self) -> BooleanSeries:
        return BooleanSeries(
            [None if v is None else not v for v in self.values], index=self.index
        )

    def _logical(self, other: BooleanSeries, conjunction: bool) -> BooleanSeries:
        if not isinstance(other, BooleanSeries):
            raise TypeError("logical operations require another BooleanSeries")
        index = _support(self.index, other.index, "inner")
        out = []
        for p in index:
            a = self.values[self.index.position(p)]
            b = other.values[other.index.position(p)]
            deciding = False if conjunction else True
            out.append(
                deciding
                if a is deciding or b is deciding
                else None
                if a is None or b is None
                else not deciding
            )
        return BooleanSeries(out, index=index)

    def __and__(self, other: BooleanSeries) -> BooleanSeries:
        return self._logical(other, True)

    def __or__(self, other: BooleanSeries) -> BooleanSeries:
        return self._logical(other, False)
