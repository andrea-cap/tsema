"""Combine, extend and resample labelled time series.

Support joins, overlap precedence, missing-value treatment and stock/flow
aggregation are explicit choices. Transformations return new series rather
than modifying source observations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, timedelta
from fractions import Fraction

import numpy as np

from .errors import CalendarMismatch, DomainError, MissingObservation
from .series import Series, _support, align, real_array
from .time import Calendar, Period, PeriodIndex, integer


def merge(
    left: Series, right: Series, *, overlap: str | Callable[[float, float], float]
) -> Series:
    """Merge supports using left/right precedence or an explicit combiner.

    Parameters
    ----------
    left : Series
        First source series, whose observations win overlaps when overlap is left.
    right : Series
        Second source series, whose observations win overlaps when overlap is right.
    overlap : str | Callable[[float, float], float]
        Overlap policy: "left", "right" or a callable combining two
        observations.

    Returns
    -------
    Series
        Merged series using the explicit overlap policy.

    Notes
    -----
    Precedence applies to observations including missing ones; it is not an
    implicit coalesce. A callable is applied only where both supports exist.
    """
    if not callable(overlap) and overlap not in {"left", "right"}:
        raise ValueError("overlap must be left, right, or a callable")
    a, b = align(left, right, join="outer")
    values = np.full(len(a), np.nan)
    for i, period in enumerate(a.index):
        ordinal = period.ordinal
        in_left = (
            left.index.first.ordinal <= ordinal < left.index.first.ordinal + len(left)
        )
        in_right = (
            right.index.first.ordinal
            <= ordinal
            < right.index.first.ordinal + len(right)
        )
        if in_left and in_right:
            values[i] = (
                overlap(float(a.values[i]), float(b.values[i]))
                if callable(overlap)
                else a.values[i]
                if overlap == "left"
                else b.values[i]
            )
        elif in_left:
            values[i] = a.values[i]
        elif in_right:
            values[i] = b.values[i]
    return Series(values, index=a.index)


def splice(left: Series, right: Series, *, anchor: object, method: str) -> Series:
    """Use the left path through the anchor, then a continuity-adjusted right
    path.

    Parameters
    ----------
    left : Series
        Series supplying observations through the anchor, including the anchor.
    right : Series
        Series supplying observations after the anchor, adjusted for continuity
        there.
    anchor : object
        Period at which the two series are matched before splicing.
    method : str
        Continuity adjustment: "additive" or "multiplicative".

    Returns
    -------
    Series
        Series following the left path through the anchor and the adjusted
        right path afterward.
    """
    if left.calendar != right.calendar:
        raise CalendarMismatch("splicing requires matching calendars")
    x, y = left.at(anchor), right.at(anchor)
    if np.isnan(x) or np.isnan(y):
        raise MissingObservation("splice anchor must be observed in both series")
    if method == "additive":
        adjusted = right + (x - y)
    elif method == "multiplicative":
        if y == 0:
            raise DomainError("multiplicative splice requires nonzero right anchor")
        adjusted = right * (x / y)
    else:
        raise ValueError("method must be additive or multiplicative")
    p = left.calendar.period(anchor)
    a = left.between(left.index.first, p)
    b = adjusted.between(p, adjusted.index.last)
    return merge(a, b, overlap="left")


def extend(
    series: Series,
    start: object,
    end: object,
    *,
    method: str,
    window: int | None = None,
    degree: int | None = None,
    rate: float | None = None,
    value: float | None = None,
) -> Series:
    """Extend support without changing any existing observation.

    Parameters
    ----------
    series : Series
        Input series with explicit calendar and support.
    start : object
        Inclusive first period label.
    end : object
        Inclusive final period label.
    method : str
        Extrapolation: "missing", "constant", "value", "growth", "linear" or
        "polynomial".
    window : int | None, optional
        Number of finite endpoint observations used for linear or polynomial
        extrapolation. Default is None.
    degree : int | None, optional
        Polynomial extrapolation degree; requires a sufficiently large full-
        rank endpoint window. Default is None.
    rate : float | None, optional
        Per-period fractional growth; 0.05 means five percent and values must
        exceed -1. Default is None.
    value : float | None, optional
        Finite scalar value; None denotes an uncalibrated parameter where
        supported. Default is None.

    Returns
    -------
    Series
        Series covering the requested support with existing observations
        preserved.

    Notes
    -----
    Linear/polynomial extrapolation fits an explicitly sized finite endpoint
    window with NumPy least squares. Missing endpoints are not silently removed.
    """
    if method not in {"missing", "constant", "value", "growth", "linear", "polynomial"}:
        raise ValueError("unknown extrapolation method")
    a, b = series.calendar.period(start), series.calendar.period(end)
    if a.ordinal > series.index.first.ordinal or (
        series.index.last is not None and b.ordinal < series.index.last.ordinal
    ):
        raise ValueError("extend cannot discard existing support")
    result = series.project(a, b)
    if method == "missing":
        return result
    if method == "value":
        if value is None or not np.isfinite(value):
            raise ValueError("value extrapolation needs a finite value")
    elif not len(series):
        raise MissingObservation("extrapolation requires source observations")
    if method == "growth" and (rate is None or not np.isfinite(rate) or rate <= -1):
        raise DomainError("growth extrapolation requires a finite rate greater than -1")
    if method in {"linear", "polynomial"}:
        deg = 1 if method == "linear" else integer(degree, "degree")
        count = integer(window, "window")
        if deg < 0 or count <= deg or count > len(series):
            raise ValueError("window must fit the source and exceed polynomial degree")
    else:
        deg, count = 0, 0
    output = result.values.copy()
    origin = series.index.first.ordinal
    for before in (True, False):
        positions = np.flatnonzero(
            np.asarray(
                [
                    p.ordinal < origin if before else p.ordinal >= origin + len(series)
                    for p in result.index
                ]
            )
        )
        if not len(positions):
            continue
        if method == "value":
            output[positions] = float(value)  # type: ignore[arg-type]
            continue
        edge = 0 if before else len(series) - 1
        endpoint = float(series.values[edge])
        if method in {"constant", "growth"}:
            if np.isnan(endpoint):
                raise MissingObservation("endpoint observation is missing")
            steps = np.asarray(
                [result.period_at(int(i)).ordinal - origin - edge for i in positions]
            )
            with np.errstate(all="ignore"):
                if method == "constant":
                    output[positions] = endpoint
                else:
                    assert rate is not None
                    output[positions] = endpoint * (1.0 + rate) ** steps
        else:
            selection = (
                np.arange(count)
                if before
                else np.arange(len(series) - count, len(series))
            )
            sample = series.values[selection]
            if np.any(np.isnan(sample)):
                raise MissingObservation(
                    "extrapolation window must be completely finite"
                )
            # Coordinates are centered at the relevant endpoint to limit scaling.
            coordinate = (selection - edge).astype(float)
            design = np.polynomial.polynomial.polyvander(coordinate, deg)
            coefficients, _, rank, _ = np.linalg.lstsq(design, sample, rcond=None)
            if rank != deg + 1:
                raise DomainError("polynomial extrapolation design is rank deficient")
            x = np.asarray(
                [result.period_at(int(i)).ordinal - origin - edge for i in positions]
            )
            output[positions] = np.polynomial.polynomial.polyval(x, coefficients)
    return Series(output, index=result.index, metadata=series.metadata)


def _interval(period: Period, abstract: bool | str) -> tuple[Fraction, Fraction]:
    """Use exact common coordinates for period overlap and completeness."""
    if abstract == "annual":
        c = period.calendar
        if c.kind == "year-day" or (c.kind == "fixed" and c.periods_per_year == 366):
            return Fraction(period.ordinal), Fraction(period.ordinal + 1)
        if c.kind == "year-week":
            assert isinstance(period.label, tuple)
            year, part = period.label
            return Fraction((year - 1) * 366 + (part - 1) * 7), Fraction(
                (year - 1) * 366 + min(part * 7, 366)
            )
        first, last = c.bounds(period)
        start = Calendar.daily().containing(first).ordinal
        end = (
            last.year * 366
            if (last.month, last.day) == (12, 31)
            else Calendar.daily().containing(last).ordinal + 1
        )
        return Fraction(start), Fraction(end)
    if abstract:
        if period.calendar.kind != "fixed" or not isinstance(period.label, tuple):
            raise CalendarMismatch(
                "abstract partitions can only convert to fixed calendars"
            )
        year, part = period.label
        count = int(period.calendar.periods_per_year or 0)
        return Fraction(year - 1) + Fraction(part - 1, count), Fraction(
            year - 1
        ) + Fraction(part, count)
    first, last = period.calendar.bounds(period)
    return Fraction(first.toordinal() - 1), Fraction(last.toordinal())


def _covering(calendar: Calendar, coordinate: Fraction, abstract: bool | str) -> Period:
    """Find the target period containing an exact overlap coordinate."""
    if abstract == "annual":
        if calendar.kind == "year-day" or (
            calendar.kind == "fixed" and calendar.periods_per_year == 366
        ):
            return calendar.from_ordinal(int(coordinate))
        year, slot = divmod(int(coordinate), 366)
        if calendar.kind == "year-week":
            return calendar.period((year + 1, slot // 7 + 1))
        from calendar import isleap

        return calendar.containing(
            date(year + 1, 1, 1) + timedelta(days=min(slot, 364 + isleap(year + 1)))
        )
    if abstract:
        count = int(calendar.periods_per_year or 0)
        return calendar.from_ordinal(int(coordinate * count))
    return calendar.containing(date.fromordinal(int(coordinate) + 1))


def resample(
    series: Series,
    *,
    calendar: Calendar,
    reduction: str | None = None,
    interpolation: str | None = None,
    completeness: str = "require",
    missing: str = "propagate",
    flow_allocation: str | None = None,
    extrapolation: str = "missing",
    coordinates: str = "auto",
    evaluation: str | None = None,
    observed_at: Sequence[date] | None = None,
    stock_policy: str = "endpoint",
) -> Series:
    """Resample using explicit overlap, reduction or interpolation policies.

    Parameters
    ----------
    series : Series
        Input series with explicit calendar and support.
    calendar : Calendar
        Target calendar. The reduction or interpolation policy explicitly defines
        the frequency conversion.
    reduction : str | None, optional
        Aggregation: "sum", "mean", "duration_mean", "first", "last" or
        "stock"; mutually exclusive with interpolation. Default is None.
    interpolation : str | None, optional
        Disaggregation: "repeat", "linear_begin", "linear_midpoint" or
        "linear_end"; mutually exclusive with reduction. Default is None.
    completeness : str, optional
        Incomplete-period policy: "require", "missing" or "partial". Default is
        'require'.
    missing : str, optional
        Missing-value policy: "propagate" or "skip"; an all-missing reduction
        remains missing. Default is 'propagate'.
    flow_allocation : str | None, optional
        Repeat allocation: "level" copies values; "duration" allocates flow by
        target duration. Default is None.
    extrapolation : str, optional
        Interpolation outside known anchors: "missing" or explicit endpoint
        extension. Default is 'missing'.
    coordinates : str, optional
        Resampling coordinates: "auto", "civil", "period" or "annual". Default
        is 'auto'.
    evaluation : str | None, optional
        Target interpolation position: "begin", "midpoint" or "end". None uses
        the interpolation convention. Default is None.
    observed_at : Sequence[date] | None, optional
        Actual civil stock observation dates, one within each corresponding
        source period. Default is None.
    stock_policy : str, optional
        Select "endpoint" stock values or the "last_observed" finite value in
        each target period. Default is 'endpoint'.

    Returns
    -------
    Series
        Series on the target calendar under the explicit aggregation or
        interpolation policy.

    Notes
    -----
    Reductions: sum, mean, duration_mean, first, last. Interpolation: repeat,
    linear_begin, linear_midpoint, linear_end. Repeat requires an explicit level
    or duration flow-allocation choice. Partial source flow cells require
    duration allocation. Completeness is require, missing or partial.
    Stock reductions use endpoint or last_observed selection independently of
    the window-reduction missing policy; no observation is synthesized at an
    unobserved endpoint.
    Coordinates are civil-day (civil), uniform fixed-year (period), annual
    padded year/period (annual), or auto-selected. Annual daily/weekly clocks
    use annual or auto coordinates. Evaluation
    chooses the target begin/midpoint/end independently of source anchors.
    observed_at supplies actual stock observation dates for civil linear
    interpolation; dates must lie in their corresponding source cells.
    """
    if stock_policy not in {"endpoint", "last_observed"} or (
        reduction != "stock" and stock_policy != "endpoint"
    ):
        raise ValueError("stock policy applies only to stock reductions")
    if (reduction is None) == (interpolation is None):
        raise ValueError("choose exactly one reduction or interpolation")
    if completeness not in {"require", "missing", "partial"} or missing not in {
        "propagate",
        "skip",
    }:
        raise ValueError("invalid completeness or missing policy")
    if extrapolation not in {"missing", "endpoint"}:
        raise ValueError("extrapolation must be missing or endpoint")
    if reduction is not None and reduction not in {
        "sum",
        "mean",
        "duration_mean",
        "stock",
        "first",
        "last",
    }:
        raise ValueError("unknown reduction")
    if interpolation is not None and interpolation not in {
        "repeat",
        "linear_begin",
        "linear_midpoint",
        "linear_end",
    }:
        raise ValueError("unknown interpolation")
    if flow_allocation not in {None, "level", "duration"}:
        raise ValueError("flow_allocation must be level or duration")
    if interpolation == "repeat" and flow_allocation is None:
        raise ValueError("repeat requires explicit level or duration allocation")
    if coordinates not in {"auto", "civil", "period", "annual"}:
        raise ValueError("coordinates must be auto, civil or period")
    annual = any(
        c.kind in {"year-day", "year-week"} for c in (series.calendar, calendar)
    )
    if annual and coordinates not in {"auto", "annual"}:
        raise ValueError("annual daily/weekly slots require coordinates=annual or auto")
    abstract: bool | str = coordinates == "period" or (
        coordinates == "auto"
        and any(
            c.kind == "fixed" and 12 % int(c.periods_per_year or 1)
            for c in (series.calendar, calendar)
        )
    )
    if annual:
        abstract = False
    if abstract and (series.calendar.kind != "fixed" or calendar.kind != "fixed"):
        raise CalendarMismatch(
            "abstract partitions can only convert to fixed calendars"
        )
    if evaluation not in {None, "begin", "midpoint", "end"}:
        raise ValueError("evaluation must be begin, midpoint or end")
    if (evaluation is not None or observed_at is not None) and (
        interpolation is None or not interpolation.startswith("linear_")
    ):
        raise ValueError(
            "observation/evaluation positions require linear interpolation"
        )
    if annual or coordinates == "annual":
        abstract = "annual"
    if observed_at is not None:
        if (
            abstract is True
            or len(observed_at) != len(series)
            or any(type(d) is not date for d in observed_at)
        ):
            raise ValueError(
                "explicit observation dates require civil coordinates and one date per observation"
            )
        if any(a >= b for a, b in zip(observed_at, observed_at[1:])):
            raise ValueError("observation dates must be strictly increasing")
        for period, day in zip(series.index, observed_at, strict=True):
            first, last = series.calendar.bounds(period)
            if not first <= day <= last:
                raise ValueError("observation date is outside its labelled period")
    first_interval = _interval(series.index.first, abstract)
    origin = _covering(calendar, first_interval[0], abstract)
    if not len(series):
        return Series.empty(calendar=calendar, origin=origin)
    intervals = [_interval(p, abstract) for p in series.index]
    support_start, support_end = intervals[0][0], intervals[-1][1]
    # Find the last intersecting target without a floating-point boundary guess.
    end_period = _covering(calendar, intervals[-1][0], abstract)
    while _interval(end_period, abstract)[1] < support_end:
        end_period = end_period.shift(1)
    index = PeriodIndex(calendar, origin, end_period.ordinal - origin.ordinal + 1)
    output = np.full(len(index), np.nan)
    pointer = 0
    for j, target in enumerate(index):
        begin, end = _interval(target, abstract)
        complete = begin >= support_start and end <= support_end
        if not complete and completeness == "require":
            raise MissingObservation(f"incomplete target period {target}")
        if not complete and completeness == "missing":
            continue
        while pointer < len(intervals) and intervals[pointer][1] <= begin:
            pointer += 1
        k = pointer
        overlaps: list[tuple[int, Fraction]] = []
        while k < len(intervals) and intervals[k][0] < end:
            lo, hi = max(begin, intervals[k][0]), min(end, intervals[k][1])
            if hi > lo:
                overlaps.append((k, hi - lo))
            k += 1
        if interpolation is not None and interpolation != "repeat":
            continue
        if interpolation == "repeat":
            if len(overlaps) != 1:
                raise ValueError("repeat target must lie in one source period")
            k, width = overlaps[0]
            weight = (
                float(width / (intervals[k][1] - intervals[k][0]))
                if flow_allocation == "duration"
                else 1.0
            )
            output[j] = series.values[k] * weight
            continue
        if reduction == "stock":
            if stock_policy == "endpoint":
                k = overlaps[-1][0] if overlaps else -1
                if k >= 0 and intervals[k][1] == end:
                    output[j] = series.values[k]
            else:
                for k, _ in reversed(overlaps):
                    if intervals[k][1] <= end and not np.isnan(series.values[k]):
                        output[j] = series.values[k]
                        break
            continue
        observations = np.asarray([series.values[k] for k, _ in overlaps])
        valid = ~np.isnan(observations)
        if not np.any(valid) or (missing == "propagate" and not np.all(valid)):
            continue
        selected = observations[valid]
        if reduction == "first":
            output[j] = selected[0]
        elif reduction == "last":
            output[j] = selected[-1]
        elif reduction == "mean":
            output[j] = np.mean(selected)
        elif reduction == "duration_mean":
            weights = np.asarray([float(width) for _, width in overlaps])[valid]
            output[j] = np.average(selected, weights=weights)
        else:
            weights_list = []
            for k, width in overlaps:
                full = intervals[k][1] - intervals[k][0]
                if width != full and flow_allocation != "duration":
                    raise ValueError("split source flows require duration allocation")
                weights_list.append(float(width / full))
            output[j] = np.dot(selected, np.asarray(weights_list)[valid])
    if interpolation is not None and interpolation.startswith("linear_"):
        fraction = {
            "linear_begin": Fraction(0),
            "linear_midpoint": Fraction(1, 2),
            "linear_end": Fraction(1),
        }[interpolation]
        anchors = (
            np.asarray(
                [
                    float(
                        Calendar.daily().containing(d).ordinal
                        if abstract == "annual"
                        else d.toordinal() - 1
                    )
                    for d in observed_at
                ]
            )
            if observed_at is not None
            else np.asarray([float(a + fraction * (b - a)) for a, b in intervals])
        )
        output_fraction = (
            fraction
            if evaluation is None
            else {"begin": Fraction(0), "midpoint": Fraction(1, 2), "end": Fraction(1)}[
                evaluation
            ]
        )
        targets = np.asarray(
            [
                float(a + output_fraction * (b - a))
                for a, b in (_interval(p, abstract) for p in index)
            ]
        )
        # Missing anchors are bridged only under an explicit skip policy.
        valid = (
            ~np.isnan(series.values)
            if missing == "skip"
            else np.ones(len(series), dtype=bool)
        )
        samples = series.values[valid]
        endpoint_left = (
            samples[0] if extrapolation == "endpoint" and len(samples) else np.nan
        )
        endpoint_right = (
            samples[-1] if extrapolation == "endpoint" and len(samples) else np.nan
        )
        output = (
            np.interp(
                targets,
                anchors[valid],
                samples,
                left=endpoint_left,
                right=endpoint_right,
            )
            if len(samples)
            else np.full(len(index), np.nan)
        )
        if completeness == "missing":
            for i, p in enumerate(index):
                a, b = _interval(p, abstract)
                if a < support_start or b > support_end:
                    output[i] = np.nan
    return Series(output, index=index, metadata=series.metadata)


def _combined_index(
    series: Sequence[Series], join: str
) -> tuple[tuple[Series, ...], PeriodIndex]:
    """Resolve a common support once for all n-ary series operations."""
    items = tuple(series)
    if not items or any(not isinstance(item, Series) for item in items):
        raise ValueError("provide at least one Series")
    if join not in {"inner", "outer", "left", "right"}:
        raise ValueError("join must be inner, outer, left or right")
    index = items[0].index
    for item in items[1:]:
        index = _support(index, item.index, join)
    return items, index


def combine_series(
    series: Sequence[Series],
    *,
    reduction: str,
    join: str = "outer",
    missing: str = "propagate",
    weights: Sequence[float] | None = None,
) -> Series:
    """Combine n series with sum/mean/min/max on an explicit common support.

    Parameters
    ----------
    series : Sequence[Series]
        Input series with explicit calendar and support.
    reduction : str
        Pointwise "sum", "mean", "min" or "max".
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
        Combined observations on the requested common support.

    Notes
    -----
    Weighted means divide by the weights of available observations when
    missing='skip'; an all-missing point remains missing. Mean weights must be
    nonnegative, sum weights may be signed. Zero weights are inactive. Weights
    are rejected for min/max. Derived metadata is not propagated. A compensated
    running sum uses O(periods) workspace rather than a stacked data matrix.
    """
    if reduction not in {"sum", "mean", "min", "max"} or missing not in {
        "propagate",
        "skip",
    }:
        raise ValueError("invalid reduction or missing policy")
    items, index = _combined_index(series, join)
    if weights is not None and reduction not in {"sum", "mean"}:
        raise ValueError("weights require sum or mean")
    if weights is not None and np.asarray(weights).dtype.kind == "b":
        raise ValueError("weights must be finite real numbers, not booleans")
    w = np.ones(len(items)) if weights is None else real_array(weights)
    if w.shape != (len(items),) or not np.all(np.isfinite(w)) or not np.any(w != 0):
        raise ValueError(
            "weights must match series and include an active finite weight"
        )
    if reduction == "mean" and np.any(w < 0):
        raise ValueError("mean weights must be nonnegative")
    count = np.zeros(len(index), dtype=int)
    bad = np.zeros(len(index), dtype=bool)
    total = np.full(
        len(index),
        np.inf if reduction == "min" else -np.inf if reduction == "max" else 0.0,
    )
    correction = np.zeros(len(index))
    denominator = np.zeros(len(index))
    for item, weight in zip(items, w, strict=True):
        if weight == 0:
            continue
        values = item._onto(index).values
        valid = ~np.isnan(values)
        bad |= ~valid
        count += valid
        if reduction in {"sum", "mean"}:
            with np.errstate(over="ignore", invalid="ignore"):
                contribution = np.where(valid, values * weight, 0.0)
                updated = total + contribution
                correction += np.where(
                    abs(total) >= abs(contribution),
                    (total - updated) + contribution,
                    (contribution - updated) + total,
                )
                total = updated
            denominator += np.where(valid, weight, 0.0)
        elif reduction == "min":
            total = np.minimum(total, np.where(valid, values, np.inf))
        else:
            total = np.maximum(total, np.where(valid, values, -np.inf))
    if reduction in {"sum", "mean"}:
        with np.errstate(over="ignore", invalid="ignore"):
            total += correction
    if reduction == "mean":
        total = np.divide(
            total, denominator, out=np.full(len(index), np.nan), where=denominator > 0
        )
    absent = (count == 0) | (bad if missing == "propagate" else False)
    total[absent] = np.nan
    if np.any(np.isinf(total)) or np.any(np.isnan(total) & ~absent):
        raise DomainError("series combination overflowed its real domain")
    return Series(total, index=index)


def coalesce_series(series: Sequence[Series], *, join: str = "outer") -> Series:
    """Take the first available observation in declared series order.

    Parameters
    ----------
    series : Sequence[Series]
        Input series with explicit calendar and support.
    join : str, optional
        Common support: "inner", "outer", "left" or "right". Default is
        'outer'.

    Returns
    -------
    Series
        First finite observation at each period in the declared input order.

    Notes
    -----
    This differs from merge precedence, which preserves a selected missing
    value. An all-missing point remains missing; metadata is not inherited.
    """
    items, index = _combined_index(series, join)
    result = np.full(len(index), np.nan)
    for item in items:
        values = item._onto(index).values
        take = np.isnan(result) & ~np.isnan(values)
        result[take] = values[take]
    return Series(result, index=index)
