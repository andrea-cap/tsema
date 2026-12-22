"""Encode dataset structure and metadata for in-memory pandas exchange."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..dataset import Dataset
from ..series import Series
from ..time import PeriodIndex
from ._calendar_codec import calendar_from_record, calendar_record


def dataset_record(data: Dataset, *, include_values: bool = True) -> dict[str, Any]:
    """Encode values or support descriptors, including empty and mixed calendars."""
    calendars = {s.calendar.id: s.calendar for s in data.values()}
    return {
        "calendars": [{"id": c.id, **calendar_record(c)} for c in calendars.values()],
        "metadata": dict(data.metadata),
        "series": [
            {
                "name": name,
                "calendar": s.calendar.id,
                "start": s.index.first._encoded_label(),
                **(
                    {"values": [None if np.isnan(v) else float(v) for v in s.values]}
                    if include_values
                    else {"length": len(s)}
                ),
                "metadata": dict(s.metadata),
            }
            for name, s in data.items()
        ],
    }


def dataset_from_record(document: dict[str, Any]) -> Dataset:
    """Validate schema, calendars, names, metadata and typed observations."""
    if set(document) != {"calendars", "metadata", "series"}:
        raise ValueError("dataset requires exactly calendars, metadata and series")
    if (
        not isinstance(document["calendars"], list)
        or not isinstance(document["series"], list)
        or not isinstance(document["metadata"], dict)
    ):
        raise ValueError("invalid calendar/series registries or dataset metadata")
    calendars = {}
    for record in document["calendars"]:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError("invalid calendar record")
        calendar = calendar_from_record({k: v for k, v in record.items() if k != "id"})
        if record["id"] != calendar.id or calendar.id in calendars:
            raise ValueError("invalid or duplicate calendar id")
        calendars[calendar.id] = calendar
    items = {}
    for record in document["series"]:
        if not isinstance(record, dict) or set(record) != {
            "name",
            "calendar",
            "start",
            "values",
            "metadata",
        }:
            raise ValueError("invalid series record")
        if not isinstance(record["metadata"], dict):
            raise ValueError("series metadata must be an object")
        name = record["name"]
        if not isinstance(name, str) or not name or name in items:
            raise ValueError("duplicate or invalid series name")
        values = record["values"]
        if not isinstance(values, list) or any(
            v is not None and type(v) not in (int, float) for v in values
        ):
            raise ValueError("observations must be real numbers or None")
        calendar = calendars[record["calendar"]]
        items[name] = Series(
            [np.nan if v is None else v for v in values],
            index=PeriodIndex(calendar, record["start"], len(values)),
            metadata=record["metadata"],
        )
    return Dataset(items, metadata=document["metadata"])
