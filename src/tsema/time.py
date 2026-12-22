"""Represent calendars, labelled periods and regular temporal supports.

Annual daily and weekly indices use 366 and 53 slots respectively. Gregorian
dates and ISO weeks are separate calendar choices. Period arithmetic validates
calendar membership and temporal boundaries."""

from __future__ import annotations

import re
from calendar import isleap, monthrange
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from numbers import Integral

from .errors import BoundaryError, CalendarMismatch, InvalidIndex

Label = tuple[int, int] | date
_FREQUENCIES = {"Y": 1, "S": 2, "Q": 4, "M": 12, "W": 53, "D": 366}


def integer(value: object, name: str) -> int:
    """Accept integral values, excluding booleans and implicit truncation."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InvalidIndex(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True, slots=True)
class Calendar:
    """An explicit annual-slot, civil-date or ISO-week calendar.

    Parameters
    ----------
    kind : str
        Calendar kind set by a named constructor; use fixed, daily, weekly,
        Gregorian or ISO constructors.
    periods_per_year : int | None, optional
        Positive fixed annual count, or None for a calendar with a variable
        annual count. Default is None.

    Notes
    -----
    daily() and weekly() use (year, period) labels with 366 and 53 slots per
    year. gregorian_day() and iso_week() instead use actual civil/ISO periods.
    A non-leap annual slot 366 has no civil date, but remains a valid label.
    Fixed partitions dividing twelve have civil month boundaries; other fixed
    partitions are abstract. All calendars use years 1 through 9999.
    """

    kind: str
    periods_per_year: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "fixed",
            "month-partition",
            "gregorian-day",
            "iso-week",
            "year-day",
            "year-week",
        }:
            raise InvalidIndex(f"unknown calendar kind: {self.kind}")
        if self.kind in {"fixed", "month-partition", "year-day", "year-week"}:
            count = integer(self.periods_per_year, "periods_per_year")
            if (
                self.kind in {"year-day", "year-week"}
                and count != {"year-day": 366, "year-week": 53}[self.kind]
            ):
                raise InvalidIndex("annual daily/weekly calendars require 366/53 slots")
            if count < 1:
                raise InvalidIndex("periods_per_year must be positive")
            if self.kind == "month-partition" and count not in {24, 36}:
                raise InvalidIndex("month partitions require 24 or 36 periods per year")
            object.__setattr__(self, "periods_per_year", count)
        elif self.periods_per_year is not None:
            raise InvalidIndex("civil calendars have no constant periods_per_year")

    @classmethod
    def fixed(cls, periods_per_year: int) -> Calendar:
        """Partition each year into a positive fixed number of periods.

        Parameters
        ----------
        periods_per_year : int
            Positive integer number of periods in every year.

        Returns
        -------
        Calendar
            Fixed annual-partition calendar with the requested period count.
        """
        return cls("fixed", periods_per_year)

    @classmethod
    def from_frequency(cls, freq: int | str) -> Calendar:
        """Resolve annual frequency counts or Y/S/Q/M/W/D codes.

        Parameters
        ----------
        freq : int | str
            Positive annual frequency count or case-insensitive Y/S/Q/M/W/D code.
            Annual daily/weekly counts are 366/53.

        Returns
        -------
        Calendar
            Calendar corresponding to the explicit annual frequency count or code.

        Notes
        -----
        Codes are case-insensitive. Daily and weekly frequencies use 366/53
        annual slots; 24/36 use civil half-month/ten-day partitions. Other
        positive integer counts use fixed annual partitions. Actual Gregorian
        days and ISO weeks require their explicit calendar constructors.
        """
        if isinstance(freq, str):
            try:
                freq = _FREQUENCIES[freq.strip().upper()]
            except KeyError as exc:
                raise InvalidIndex(
                    "freq must be a positive integer or Y/S/Q/M/W/D"
                ) from exc
        count = integer(freq, "freq")
        if count == 366:
            return cls.daily()
        if count == 53:
            return cls.weekly()
        if count in {24, 36}:
            return cls.month_partition(count // 12)
        return cls.fixed(count)

    @classmethod
    def month_partition(cls, parts_per_month: int) -> Calendar:
        """Use 1-15/rest or 1-10/11-20/rest civil-day partitions of each month.

        Parameters
        ----------
        parts_per_month : int
            Civil month partition count: two half-months or three ten-day groups.

        Returns
        -------
        Calendar
            Civil month calendar with the requested within-month partitions.
        """
        parts = integer(parts_per_month, "parts_per_month")
        if parts not in {2, 3}:
            raise InvalidIndex("parts_per_month must be two or three")
        return cls("month-partition", 12 * parts)

    @classmethod
    def daily(cls) -> Calendar:
        """Use explicit (year, period) labels and exactly 366 slots each year.

        Returns
        -------
        Calendar
            Annual day calendar with exactly 366 slots in every year.
        """
        return cls("year-day", 366)

    @classmethod
    def weekly(cls) -> Calendar:
        """Use 53 annual seven-day slots, with the last civil span truncated.

        Returns
        -------
        Calendar
            Annual week calendar with 53 slots in every year.
        """
        return cls("year-week", 53)

    @classmethod
    def gregorian_day(cls) -> Calendar:
        """Use consecutive actual civil dates without leap-year padding.

        Returns
        -------
        Calendar
            Calendar using actual consecutive Gregorian dates.
        """
        return cls("gregorian-day")

    @classmethod
    def iso_week(cls) -> Calendar:
        """Use Monday-based ISO weeks with their actual ISO year labels.

        Returns
        -------
        Calendar
            Calendar using actual ISO year/week pairs.
        """
        return cls("iso-week")

    @property
    def id(self) -> str:
        """Return the stable calendar identifier used in interchange."""
        return (
            f"{self.kind}:{self.periods_per_year}"
            if self.kind in {"fixed", "month-partition", "year-day", "year-week"}
            else self.kind
        )

    def _frequency_label(self) -> str:
        """Use a short code or count only when it identifies this calendar."""
        count = self.periods_per_year
        if count is None or Calendar.from_frequency(count) != self:
            return self.id
        return next(
            (code for code, n in _FREQUENCIES.items() if n == count), str(count)
        )

    def period(self, label: object) -> Period:
        """Validate a label or matching Period and construct a typed value.

        Parameters
        ----------
        label : object
            Calendar-qualified year/period label or supported civil label.
            Annual partitions accept both displayed text such as "(2026, 1)"
            and encoded text such as "2026-P01".

        Returns
        -------
        Period
            Validated period associated with this calendar.
        """
        if isinstance(label, Period):
            if label.calendar != self:
                raise CalendarMismatch(f"{label.calendar.id} differs from {self.id}")
            return label
        if isinstance(label, str):
            try:
                if self.kind == "gregorian-day":
                    label = date.fromisoformat(label)
                elif self.periods_per_year is not None and label.startswith("("):
                    match = re.fullmatch(r"\(([0-9]{1,4}), ([0-9]+)\)", label)
                    if match is None:
                        raise ValueError("expected (year, period)")
                    label = (int(match[1]), int(match[2]))
                elif self.kind in {"year-day", "year-week"} and "-P" not in label:
                    label = date.fromisoformat(label)
                else:
                    marker = "-W" if self.kind == "iso-week" else "-P"
                    year_text, part_text = label.split(marker)
                    label = (int(year_text), int(part_text))
            except (ValueError, TypeError) as exc:
                raise InvalidIndex(f"invalid {self.id} label {label!r}") from exc
        if self.kind in {"year-day", "year-week"} and type(label) is date:
            return self.containing(label)
        if self.kind == "gregorian-day":
            if type(label) is not date:
                raise InvalidIndex("daily labels must be dates or ISO date strings")
        else:
            if not isinstance(label, tuple) or len(label) != 2:
                raise InvalidIndex("period labels must be (year, period) tuples")
            year, part = (integer(x, "period component") for x in label)
            if not 1 <= year <= 9999:
                raise BoundaryError("year must be between 1 and 9999")
            if self.kind in {"fixed", "month-partition", "year-day", "year-week"}:
                if not 1 <= part <= int(self.periods_per_year or 0):
                    raise InvalidIndex("period is outside its calendar year")
            else:
                try:
                    date.fromisocalendar(year, part, 1)
                except ValueError as exc:
                    raise InvalidIndex("invalid ISO year/week") from exc
            label = (year, part)
        return Period(self, label)  # type: ignore[arg-type]

    def ordinal(self, label: object) -> int:
        """Map a valid period to a zero-based calendar-specific coordinate.

        Parameters
        ----------
        label : object
            Calendar-qualified year/period label or supported civil label.

        Returns
        -------
        int
            Zero-based coordinate within this calendar.
        """
        value = self.period(label).label
        if isinstance(value, date):
            return value.toordinal() - 1
        year, part = value
        if self.kind in {"fixed", "month-partition", "year-day", "year-week"}:
            return (year - 1) * int(self.periods_per_year or 0) + part - 1
        return (date.fromisocalendar(year, part, 1).toordinal() - 1) // 7

    def from_ordinal(self, ordinal: int) -> Period:
        """Invert an ordinal, rejecting excursions beyond the calendar domain.

        Parameters
        ----------
        ordinal : int
            Calendar-specific integer coordinate; ordinals are not interchangeable
            across calendars.

        Returns
        -------
        Period
            Period corresponding to the requested calendar-specific ordinal.
        """
        ordinal = integer(ordinal, "ordinal")
        if ordinal < 0:
            raise BoundaryError("period is before the calendar origin")
        try:
            if self.kind in {"fixed", "month-partition", "year-day", "year-week"}:
                year, part = divmod(ordinal, int(self.periods_per_year or 0))
                return self.period((year + 1, part + 1))
            day = date.fromordinal(ordinal * (7 if self.kind == "iso-week" else 1) + 1)
            return self.period(
                day if self.kind == "gregorian-day" else day.isocalendar()[:2]
            )
        except (ValueError, OverflowError) as exc:
            raise BoundaryError("period is after the calendar end") from exc

    def containing(self, day: date) -> Period:
        """Return the civil period containing a date, when boundaries exist.

        Parameters
        ----------
        day : date
            Civil date to locate in the calendar.

        Returns
        -------
        Period
            Civil period containing the supplied date.
        """
        if self.kind == "gregorian-day":
            return self.period(day)
        if self.kind == "iso-week":
            return self.period(day.isocalendar()[:2])
        count = int(self.periods_per_year or 0)
        if self.kind in {"year-day", "year-week"}:
            day_number = day.timetuple().tm_yday
            return self.period(
                (
                    day.year,
                    day_number
                    if self.kind == "year-day"
                    else (day_number - 1) // 7 + 1,
                )
            )
        if self.kind == "month-partition":
            parts = count // 12
            within = min((day.day - 1) // (30 // parts), parts - 1)
            return self.period((day.year, (day.month - 1) * parts + within + 1))
        if 12 % count:
            raise InvalidIndex("abstract fixed periods have no civil date mapping")
        return self.period((day.year, (day.month - 1) // (12 // count) + 1))

    def bounds(self, label: object) -> tuple[date, date]:
        """Return inclusive civil boundaries, without approximating abstracts.

        Parameters
        ----------
        label : object
            Calendar-qualified year/period label or supported civil label.

        Returns
        -------
        tuple[date, date]
            Inclusive first and last civil dates of the requested period.
        """
        p = self.period(label)
        if isinstance(p.label, date):
            return p.label, p.label
        year, part = p.label
        if self.kind in {"year-day", "year-week"}:
            offset = part - 1 if self.kind == "year-day" else (part - 1) * 7
            if offset >= 365 + isleap(year):
                raise InvalidIndex("annual slot has no civil date in this year")
            first = date(year, 1, 1) + timedelta(days=offset)
            daily_end = (
                first
                if self.kind == "year-day"
                else date(year, 1, 1)
                + timedelta(days=min(offset + 6, 364 + isleap(year)))
            )
            return first, daily_end
        if self.kind == "iso-week":
            start = date.fromisocalendar(year, part, 1)
            try:
                return start, start + timedelta(days=6)
            except OverflowError as exc:
                raise BoundaryError("week end is beyond year 9999") from exc
        count = int(self.periods_per_year or 0)
        if self.kind == "month-partition":
            parts = count // 12
            month, within = divmod(part - 1, parts)
            width = 30 // parts
            first = date(year, month + 1, within * width + 1)
            last = (
                monthrange(year, month + 1)[1]
                if within == parts - 1
                else (within + 1) * width
            )
            return first, date(year, month + 1, last)
        if 12 % count:
            raise InvalidIndex("abstract fixed periods have no civil boundaries")
        start = date(year, (part - 1) * (12 // count) + 1, 1)
        if part == count:
            end = date(year, 12, 31)
        else:
            end = date(year, part * (12 // count) + 1, 1) - timedelta(days=1)
        return start, end


@dataclass(frozen=True, slots=True)
class Period:
    """An immutable calendar-qualified period label.

    Parameters
    ----------
    calendar : Calendar
        Calendar that validates labels and defines period succession. No
        frequency conversion is inferred.
    label : Label
        Calendar-qualified year/period label or supported civil label.
    """

    calendar: Calendar
    label: Label

    def __post_init__(self) -> None:
        # Validate direct construction without recursively calling period().
        if not isinstance(self.calendar, Calendar):
            raise InvalidIndex("calendar must be a Calendar")
        value = self.label
        if self.calendar.kind == "gregorian-day":
            if type(value) is not date:
                raise InvalidIndex("daily labels require a date")
        else:
            if not isinstance(value, tuple) or len(value) != 2:
                raise InvalidIndex("period requires a two-integer tuple")
            year, part = (integer(x, "period component") for x in value)
            if not 1 <= year <= 9999:
                raise BoundaryError("year must be between 1 and 9999")
            if self.calendar.kind in {
                "fixed",
                "month-partition",
                "year-day",
                "year-week",
            }:
                if not 1 <= part <= int(self.calendar.periods_per_year or 0):
                    raise InvalidIndex("invalid fixed period")
            else:
                try:
                    date.fromisocalendar(year, part, 1)
                except ValueError as exc:
                    raise InvalidIndex("invalid ISO week") from exc
            object.__setattr__(self, "label", (year, part))

    @property
    def ordinal(self) -> int:
        """Return this period's coordinate within its own calendar."""
        return self.calendar.ordinal(self)

    def shift(self, steps: int) -> Period:
        """Move by actual calendar periods, including across civil-year ends.

        Parameters
        ----------
        steps : int
            Integer number of calendar periods to move; negative values move backward.

        Returns
        -------
        Period
            Period displaced by the requested number of actual calendar periods.
        """
        steps = integer(steps, "steps")
        return self if steps == 0 else self.calendar.from_ordinal(self.ordinal + steps)

    def __str__(self) -> str:
        if self.calendar.kind in {"gregorian-day", "iso-week"}:
            return self._encoded_label()
        return str(self.label)

    def _encoded_label(self) -> str:
        """Return the text label accepted by Calendar.period for data exchange."""
        if isinstance(self.label, date):
            return self.label.isoformat()
        marker = "W" if self.calendar.kind == "iso-week" else "P"
        year, part = self.label
        return f"{year:04}-{marker}{part:02}"

    def __lt__(self, other: Period) -> bool:
        if not isinstance(other, Period):
            return NotImplemented
        if self.calendar != other.calendar:
            raise CalendarMismatch("period ordering requires the same calendar")
        return self.ordinal < other.ordinal


@dataclass(frozen=True, slots=True)
class PeriodIndex:
    """A contiguous regular index; empty indices retain their valid origin.

    Parameters
    ----------
    calendar : Calendar
        Calendar that validates labels and defines period succession. No
        frequency conversion is inferred.
    start : object
        Inclusive first period label.
    length : int
        Number of observations or lag positions; an index may have length zero.
    """

    calendar: Calendar
    start: object
    length: int

    def __post_init__(self) -> None:
        if not isinstance(self.calendar, Calendar):
            raise InvalidIndex("calendar must be a Calendar")
        object.__setattr__(self, "start", self.calendar.period(self.start))
        n = integer(self.length, "length")
        if n < 0:
            raise InvalidIndex("length must be nonnegative")
        object.__setattr__(self, "length", n)
        if n:
            self.calendar.from_ordinal(self.first.ordinal + n - 1)

    @property
    def first(self) -> Period:
        """Return the origin, even for an empty index."""
        assert isinstance(self.start, Period)
        return self.start

    @property
    def last(self) -> Period | None:
        """Return the last period, or None for an empty support."""
        return self.first.shift(self.length - 1) if self.length else None

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[Period]:
        return (self.first.shift(i) for i in range(self.length))

    def at(self, position: int) -> Period:
        """Resolve a Python position, including a negative position.

        Parameters
        ----------
        position : int
            Zero-based array position.

        Returns
        -------
        Period
            Value at the exact requested calendar period.
        """
        i = integer(position, "position")
        i = i + self.length if i < 0 else i
        if not 0 <= i < self.length:
            raise InvalidIndex("position is outside the index")
        return self.first.shift(i)

    def position(self, period: object) -> int:
        """Resolve a calendar-qualified label within the current support.

        Parameters
        ----------
        period : object
            Explicit calendar period to read or evaluate.

        Returns
        -------
        int
            Zero-based position of the requested period within the current support.
        """
        i = self.calendar.ordinal(period) - self.first.ordinal
        if not 0 <= i < self.length:
            raise InvalidIndex(f"period {period!r} is outside the index")
        return i
