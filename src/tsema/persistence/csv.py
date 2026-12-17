"""Self-contained CSV exchange using one year/frequency/value triplet per series."""

from __future__ import annotations

import csv
import io
import math
from calendar import isleap
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ..dataset import Dataset
from ..errors import ModelValidationError, ResourceLimitError
from ..series import Series
from ..time import Calendar, Period, PeriodIndex
from ._documents import read_bytes


def _frequency_header(calendar: Calendar) -> str:
    """Use ordinary frequency codes unless the calendar needs qualification."""
    codes = {1: "Y", 2: "S", 4: "Q", 12: "M", 53: "W", 366: "D"}
    count = calendar.periods_per_year
    if count is not None and Calendar.from_frequency(count) == calendar:
        return codes.get(count, str(count))
    return calendar.id


def _header_calendar(token: str) -> Calendar:
    token = token.strip()
    if token in {"gregorian-day", "iso-week"}:
        return Calendar(token)
    if ":" in token:
        kind, count = token.split(":", 1)
        return Calendar(kind, int(count))
    return Calendar.from_frequency(int(token) if token.isdecimal() else token)


def _year_period(calendar: Calendar, year: str, number: str) -> Period:
    year_number, part = int(year), int(number)
    if calendar.kind == "gregorian-day":
        first = date(year_number, 1, 1)
        if not 1 <= part <= 365 + isleap(year_number):
            raise ValueError("invalid Gregorian day number")
        return calendar.period(first + timedelta(days=part - 1))
    return calendar.period((year_number, part))


def _validate_csv_options(
    *,
    delimiter: str = ",",
    decimal_separator: str = ".",
    missing_values: Sequence[str] = ("", "NA"),
    gaps: str = "error",
    max_periods: int = 1_000_000,
) -> None:
    """Validate file options independently of observational resources."""
    if (
        not isinstance(delimiter, str)
        or len(delimiter) != 1
        or delimiter in '\r\n\0"'
        or decimal_separator not in {".", ","}
        or delimiter == decimal_separator
    ):
        raise ValueError("invalid CSV delimiter or decimal separator")
    if gaps not in {"error", "fill"}:
        raise ValueError("gaps must be error or fill")
    if isinstance(missing_values, str) or any(
        not isinstance(v, str) or v == "EMPTY" for v in missing_values
    ):
        raise ValueError("missing_values must contain strings other than EMPTY")
    if type(max_periods) is not int or max_periods < 1:
        raise ValueError("max_periods must be a positive integer")


def csv_from_text(
    text: str,
    *,
    columns: Mapping[str, str] | None = None,
    delimiter: str = ",",
    decimal_separator: str = ".",
    missing_values: Sequence[str] = ("", "NA"),
    gaps: str = "error",
    max_periods: int = 1_000_000,
    source: str = "<csv>",
) -> Dataset:
    """Decode independent triplets under a total expanded observation budget."""
    missing_values = (
        tuple(missing_values) if not isinstance(missing_values, str) else missing_values
    )
    _validate_csv_options(
        delimiter=delimiter,
        decimal_separator=decimal_separator,
        missing_values=missing_values,
        gaps=gaps,
        max_periods=max_periods,
    )
    try:
        rows = list(
            csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        )
        if not rows:
            raise ValueError("CSV is empty")
        header = rows[0]
        if len(header) % 3:
            raise ValueError("expected year/frequency/series triplets")
        names = header[2::3]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("series names must be nonempty and unique")
        calendars = {}
        for j, name in enumerate(names):
            if header[3 * j] != "year":
                raise ValueError(f"column {3 * j + 1}: expected year")
            try:
                calendars[name] = _header_calendar(header[3 * j + 1])
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"column {3 * j + 2}: invalid frequency {header[3 * j + 1]!r}: {exc}"
                ) from exc
        selected = (
            dict(columns) if columns is not None else {name: name for name in names}
        )
        if any(
            not isinstance(k, str) or not k or v not in calendars
            for k, v in selected.items()
        ):
            raise ValueError("invalid CSV column mapping")
        if any(len(row) != len(header) for row in rows[1:]):
            raise ValueError("ragged CSV rows")
        if not names and len(rows) > 1:
            raise ValueError("CSV without series cannot contain observations")
        result = {}
        cells = 0
        for name, column in selected.items():
            j = 3 * names.index(column)
            calendar = calendars[column]
            periods: list[Period] = []
            observations = []
            empty_origin = None
            padded = False
            for number, row in enumerate(rows[1:], 2):
                year, part, token = row[j : j + 3]
                try:
                    if not year and not part and not token:
                        padded = True
                        continue
                    if padded:
                        raise ValueError(
                            "blank triplets are allowed only as trailing padding"
                        )
                    period = _year_period(calendar, year, part)
                    if empty_origin is not None:
                        raise ValueError(
                            "EMPTY must be the only record of an empty series"
                        )
                    if token == "EMPTY":
                        if periods:
                            raise ValueError("EMPTY cannot follow observations")
                        empty_origin = period
                        continue
                    if periods and period.ordinal <= periods[-1].ordinal:
                        raise ValueError("periods must be unique and increasing")
                    if (
                        periods
                        and gaps == "error"
                        and period.ordinal != periods[-1].ordinal + 1
                    ):
                        raise ValueError(
                            "periods must be contiguous; use gaps=fill explicitly"
                        )
                    value = (
                        np.nan
                        if token in missing_values
                        else float(token.replace(decimal_separator, "."))
                    )
                    if token not in missing_values and not math.isfinite(value):
                        raise ValueError("nonmissing observations must be finite")
                    periods.append(period)
                    observations.append(value)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"row {number}, series {column}: {exc}") from exc
            if not periods and empty_origin is None:
                raise ValueError(
                    f"series {column}: missing origin; use year,period,EMPTY for an empty series"
                )
            length = periods[-1].ordinal - periods[0].ordinal + 1 if periods else 0
            cells += length
            if cells > max_periods:
                raise ResourceLimitError("CSV expanded cell budget exceeded")
            values = np.full(length, np.nan)
            if periods:
                values[[p.ordinal - periods[0].ordinal for p in periods]] = observations
            result[name] = Series(
                values,
                index=PeriodIndex(
                    calendar, periods[0] if periods else empty_origin, length
                ),
            )
        return Dataset(result)
    except (ValueError, TypeError, OverflowError, csv.Error) as exc:
        error = (
            ResourceLimitError
            if isinstance(exc, ResourceLimitError)
            else ModelValidationError
        )
        raise error(f"{source}: {exc}") from exc


def read_csv(
    path: str | Path,
    *,
    columns: Mapping[str, str] | None = None,
    delimiter: str = ",",
    decimal_separator: str = ".",
    missing_values: Sequence[str] = ("", "NA"),
    gaps: str = "error",
    max_bytes: int = 64 * 1024 * 1024,
    max_periods: int = 1_000_000,
) -> Dataset:
    """Read a self-contained CSV dataset with independent series frequencies.

    Parameters
    ----------
    path : str | Path
        UTF-8 input file. A UTF-8 byte-order mark is accepted.
    columns : Mapping[str, str] | None, optional
        Output names mapped to source series names. None selects all series.
    delimiter : str, optional
        Field separator. Default is ','.
    decimal_separator : str, optional
        Decimal mark, '.' or ','. Default is '.'.
    missing_values : Sequence[str], optional
        Missing observation tokens. Default is ('', 'NA').
    gaps : str, optional
        'error' rejects missing periods; 'fill' inserts missing observations.
        Default is 'error'.
    max_bytes : int, optional
        Maximum input size in bytes. Default is 64 MiB.
    max_periods : int, optional
        Maximum total number of expanded observation cells. Default is 1000000.

    Returns
    -------
    Dataset
        Series with their own calendars, origins, values and missing observations.

    Raises
    ------
    ModelValidationError
        If the header, observations or period sequence is invalid.
    ResourceLimitError
        If a byte or expanded observation budget is exceeded.

    Notes
    -----
    Each series occupies three columns: year, frequency, series name. For example,
    ``year,Q,gdp,year,M,prices`` declares quarterly GDP and monthly prices. The
    frequency header accepts the same codes and counts as Series; explicit
    calendar identifiers distinguish Gregorian days, ISO weeks and custom fixed
    calendars. Rows are independent across triplets. Blank trailing triplets pad
    shorter series. ``year,period,EMPTY`` retains the origin of an empty series.
    Arbitrary metadata is not serialized; model TOML stores descriptive metadata.
    """
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    path = Path(path)
    raw = read_bytes(path, max_bytes, description="CSV byte limit")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ModelValidationError(f"{path}: CSV must be UTF-8") from exc
    return csv_from_text(
        text,
        columns=columns,
        delimiter=delimiter,
        decimal_separator=decimal_separator,
        missing_values=missing_values,
        gaps=gaps,
        max_periods=max_periods,
        source=str(path),
    )


def csv_text(
    data: Dataset,
    *,
    delimiter: str = ",",
    decimal_separator: str = ".",
    missing: str = "",
) -> str:
    """Encode supports independently without aligning or filling observations."""
    _validate_csv_options(delimiter=delimiter, decimal_separator=decimal_separator)
    if not isinstance(data, Dataset):
        raise TypeError("data must be a Dataset")
    if not isinstance(missing, str) or missing == "EMPTY":
        raise ValueError("missing must be text other than EMPTY")
    try:
        float(missing.replace(decimal_separator, "."))
    except ValueError:
        pass
    else:
        raise ValueError("missing token must not be numeric")
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=delimiter, lineterminator="\n")
    writer.writerow(
        [
            cell
            for name, s in data.items()
            for cell in ("year", _frequency_header(s.calendar), name)
        ]
    )
    for i in range(max((max(1, len(s)) for s in data.values()), default=0)):
        row: list[str | int] = []
        for series in data.values():
            if i >= max(1, len(series)):
                row.extend(["", "", ""])
                continue
            period = series.index.at(i) if len(series) else series.index.first
            label = period.label
            year, part = (
                (label.year, label.timetuple().tm_yday)
                if isinstance(label, date)
                else label
            )
            value = (
                "EMPTY"
                if not len(series)
                else missing
                if np.isnan(series.values[i])
                else format(float(series.values[i]), ".17g").replace(
                    ".", decimal_separator
                )
            )
            row.extend([year, part, value])
        writer.writerow(row)
    return output.getvalue()


def write_csv(
    data: Dataset,
    path: str | Path,
    *,
    overwrite: bool = False,
    delimiter: str = ",",
    decimal_separator: str = ".",
    missing: str = "",
) -> Path:
    """Write a self-contained CSV dataset without metadata sidecars.

    Parameters
    ----------
    data : Dataset
        Named series; calendars, origins and lengths may differ.
    path : str | Path
        Destination file.
    overwrite : bool, optional
        Allow replacement of an existing file. Default is False.
    delimiter : str, optional
        Field separator. Default is ','.
    decimal_separator : str, optional
        Decimal mark, '.' or ','. Default is '.'.
    missing : str, optional
        Nonnumeric token written for missing observations. Default is ''.
        Supply the same token through read_csv(missing_values=...) when reading.

    Returns
    -------
    Path
        Written file path.

    Notes
    -----
    Each series has a year/frequency/value triplet. Shorter series receive blank
    trailing triplets; no dates or observations are added to their support.
    Empty series retain their origin through an EMPTY record. Metadata remains
    in memory or in a model's TOML document, rather than in a separate data file.
    """
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be boolean")
    text = csv_text(
        data, delimiter=delimiter, decimal_separator=decimal_separator, missing=missing
    )
    path = Path(path)
    with path.open("w" if overwrite else "x", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return path
