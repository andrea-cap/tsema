"""Exchange labelled observations with pandas DataFrames.

Conversion preserves supported calendar, support and metadata information.
pandas is optional and is loaded only when these adapter functions are used."""

from __future__ import annotations

from typing import Any

import numpy as np

from .dataset import Dataset
from .persistence._dataset_codec import dataset_from_record, dataset_record
from .series import Series, real_array
from .tables import ResultTable
from .time import Calendar, Period, PeriodIndex


def _pandas() -> Any:
    """Import the adapter dependency only when requested."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("install tsema[pandas] to use tabular adapters") from exc
    return pd


def to_frame(
    data: Dataset | ResultTable,
    *,
    index: str = "period",
    boundary: str = "end",
    include_calendar: bool = False,
) -> Any:
    """Convert time-series datasets or tabular results to pandas DataFrames.

    Parameters
    ----------
    data : Dataset | ResultTable
        Dataset aligned on the union of its series' periods, or a structured
        result table. Table Period cells become year/period or civil-date labels;
        metadata is copied to attrs['tsema_result']. Per-row calendar identifiers
        are retained separately in attrs['tsema_result_calendars'].
    index : str, optional
        Dataset index: "period", "datetime" or "label". ResultTable retains its
        explicit columns and requires the default. Default is 'period'.
    boundary : str, optional
        Dataset civil-date boundary: "begin" or "end". ResultTable requires the
        default. Default is 'end'.
    include_calendar : bool, optional
        For ResultTable, append a '<column>_calendar' column for each Period
        column, so CSV reports distinguish annual, quarterly and other labels.
        Default is False, preserving the original table columns. Dataset uses its
        structural metadata instead and requires False.

    Returns
    -------
    Any
        Dataset observations with lossless support metadata in attrs['tsema'],
        or result rows with interpretation and calendar metadata in attrs.

    Notes
    -----
    index='period' uses pandas periods when unambiguous, otherwise named labels.
    index='datetime' requires civil boundaries; index='label' always uses labels.
    These index options apply only to Dataset. For report CSV export use
    to_frame(table, include_calendar=True).to_csv(path, index=False); DataFrame
    attrs alone do not survive CSV. Report CSV is not native observation CSV.
    """
    pd = _pandas()
    if index not in {"period", "datetime", "label"} or boundary not in {"begin", "end"}:
        raise ValueError("invalid index kind or date boundary")
    if type(include_calendar) is not bool:
        raise ValueError("include_calendar must be boolean")
    if isinstance(data, ResultTable):
        if index != "period" or boundary != "end":
            raise ValueError(
                "result tables retain explicit columns; index/boundary options apply to datasets"
            )
        frame = pd.DataFrame.from_records(
            [
                tuple(v.label if isinstance(v, Period) else v for v in row)
                for row in data.rows
            ],
            columns=list(data.columns),
        )
        calendars = {
            name: tuple(
                cell.calendar.id if isinstance(cell, Period) else None
                for cell in (row[j] for row in data.rows)
            )
            for j, name in enumerate(data.columns)
            if any(isinstance(row[j], Period) for row in data.rows)
        }
        if include_calendar:
            for name, ids in calendars.items():
                calendar_column = f"{name}_calendar"
                if calendar_column in frame.columns:
                    raise ValueError(
                        f"calendar column already exists: {calendar_column}"
                    )
                frame[calendar_column] = ids
        frame.attrs["tsema_result"] = dict(data.metadata)
        frame.attrs["tsema_result_calendars"] = calendars
        return frame
    if include_calendar:
        raise ValueError("include_calendar applies only to ResultTable")
    aligned = data.align(join="outer")
    if not len(aligned):
        frame = pd.DataFrame()
    else:
        first = next(iter(aligned.values()))
        periods = list(first.index)
        c = first.calendar
        if index == "datetime":
            labels = pd.DatetimeIndex(
                [c.bounds(p)[0 if boundary == "begin" else 1] for p in periods],
                name="period",
            )
        elif (
            index == "period" and c.kind == "fixed" and c.periods_per_year in {1, 4, 12}
        ):
            frequency = {1: "Y-DEC", 4: "Q-DEC", 12: "M"}[int(c.periods_per_year)]
            if periods:
                start = c.bounds(periods[0])[0]
                labels = pd.period_range(
                    start=start, periods=len(periods), freq=frequency, name="period"
                )
            else:
                labels = pd.PeriodIndex([], freq=frequency, name="period")
        else:
            labels = pd.Index([p._encoded_label() for p in periods], name="period")
        frame = pd.DataFrame(
            {name: s.values.copy() for name, s in aligned.items()}, index=labels
        )
    # Only structural metadata is needed; avoid duplicating all observations.
    document = dataset_record(data, include_values=False)
    frame.attrs["tsema"] = document
    return frame


def from_frame(
    frame: Any, *, calendar: Calendar, missing: str = "preserve", boundary: str = "end"
) -> Dataset:
    """Import a regular table with explicit calendar and boundary semantics.

    Parameters
    ----------
    frame : Any
        Pandas DataFrame with unique named columns and a regular supported
        index.
    calendar : Calendar
        Calendar that validates labels and defines period succession. No
        frequency conversion is inferred.
    missing : str, optional
        Missing-value policy for this operation; see Notes for supported
        alternatives. Default is 'preserve'.
    boundary : str, optional
        Civil-date boundary: "begin" or "end". Default is 'end'.

    Returns
    -------
    Dataset
        Dataset restored using the explicit calendar and supported frame
        metadata.
    """
    pd = _pandas()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if missing != "preserve" or boundary not in {"begin", "end"}:
        raise ValueError("missing must be preserve and boundary begin/end")
    if (
        not frame.index.is_unique
        or not frame.columns.is_unique
        or any(not isinstance(n, str) or not n for n in frame.columns)
    ):
        raise ValueError("index and named columns must be unique")
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        raise ValueError("calendar periods do not accept timezone-aware timestamps")
    periods = []
    for item in frame.index:
        if isinstance(item, pd.Period):
            p = calendar.containing(item.start_time.date())
            begin, end = calendar.bounds(p)
            if begin != item.start_time.date() or end != item.end_time.date():
                raise ValueError("pandas period does not match the supplied calendar")
        elif isinstance(item, pd.Timestamp):
            p = calendar.containing(item.date())
            if item != pd.Timestamp(
                calendar.bounds(p)[0 if boundary == "begin" else 1]
            ):
                raise ValueError("timestamp is not the declared period boundary")
        else:
            p = calendar.period(item)
        periods.append(p)
    if any(b.ordinal != a.ordinal + 1 for a, b in zip(periods, periods[1:])):
        raise ValueError("frame periods must be increasing and contiguous")
    descriptor = frame.attrs.get("tsema")
    if descriptor is not None:
        if list(frame.columns) != [r["name"] for r in descriptor["series"]]:
            raise ValueError("frame columns conflict with support metadata")
        records = []
        for record in descriptor["series"]:
            if record["calendar"] != calendar.id:
                raise ValueError("frame calendar conflicts with metadata")
            count = record["length"]
            if type(count) is not int or count < 0:
                raise ValueError("invalid support metadata")
            offset = (
                calendar.ordinal(record["start"]) - periods[0].ordinal if periods else 0
            )
            if count and (offset < 0 or offset + count > len(periods)):
                raise ValueError("declared support outside frame")
            values = real_array(frame[record["name"]])
            outside = np.ones(len(values), dtype=bool)
            if count:
                outside[offset : offset + count] = False
            if np.any(~np.isnan(values[outside])):
                raise ValueError("frame contains observations outside declared support")
            records.append(
                {
                    **{k: v for k, v in record.items() if k != "length"},
                    "values": [
                        None if np.isnan(v) else float(v)
                        for v in values[offset : offset + count]
                    ]
                    if count
                    else [],
                }
            )
        return dataset_from_record({**descriptor, "series": records})
    if len(frame.columns) and not periods:
        raise ValueError("empty table needs origin metadata")
    return Dataset(
        {
            name: Series(
                real_array(frame[name]),
                index=PeriodIndex(calendar, periods[0], len(periods)),
            )
            for name in frame.columns
        }
    )
