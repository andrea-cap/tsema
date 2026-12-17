"""Map calendar declarations to domain objects without guessing time semantics."""

from typing import Any

from ..time import Calendar
from ._documents import require_table


def calendar_record(calendar: Calendar) -> dict[str, Any]:
    """Encode a calendar kind and its fixed annual frequency when applicable."""
    return {
        "kind": calendar.kind,
        **(
            {"freq": calendar.periods_per_year}
            if calendar.periods_per_year is not None
            else {}
        ),
    }


def calendar_from_record(value: object) -> Calendar:
    """Read explicit kind/freq; civil calendars have no fixed annual frequency."""
    record = require_table(value, {"kind"}, {"freq"})
    count = (
        Calendar.from_frequency(record["freq"]).periods_per_year
        if "freq" in record
        else None
    )
    return Calendar(record["kind"], count)
