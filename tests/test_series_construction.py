"""Original cases for explicit frequency construction and temporal properties."""

from datetime import date

import numpy as np
import pytest

from tsema import (
    BoundaryError,
    Calendar,
    Dataset,
    InvalidIndex,
    PeriodIndex,
    Series,
    read_csv,
    write_csv,
)

pytestmark = pytest.mark.requirement("PM-001", "PM-002", "PM-003", "PM-014")


@pytest.mark.parametrize(
    "freq,calendar",
    [
        ("Y", Calendar.fixed(1)),
        ("S", Calendar.fixed(2)),
        ("Q", Calendar.fixed(4)),
        ("M", Calendar.fixed(12)),
        ("W", Calendar.weekly()),
        ("D", Calendar.daily()),
        (" q ", Calendar.fixed(4)),
        (1, Calendar.fixed(1)),
        (2, Calendar.fixed(2)),
        (3, Calendar.fixed(3)),
        (4, Calendar.fixed(4)),
        (12, Calendar.fixed(12)),
        (24, Calendar.month_partition(2)),
        (36, Calendar.month_partition(3)),
        (53, Calendar.weekly()),
        (366, Calendar.daily()),
        (7, Calendar.fixed(7)),
        (np.int64(4), Calendar.fixed(4)),
    ],
)
def test_frequency_constructor_matches_explicit_index(freq, calendar):
    values = np.array([3.0, np.nan, 7.0])
    start = (2023, int(calendar.periods_per_year))
    series = Series(values, start=start, freq=freq, metadata={"unit": "index"})
    explicit = Series(values, index=PeriodIndex(calendar, start, 3))
    assert series.index == explicit.index
    assert series.start == start
    assert series.end == ((2025, 1) if series.freq == 1 else (2024, 2))
    assert series.freq == calendar.periods_per_year
    np.testing.assert_equal(series.values, explicit.values)
    values[0] = 99
    assert series[0] == 3
    with pytest.raises(ValueError):
        series.values.setflags(write=True)
    assert series.metadata["unit"] == "index"


@pytest.mark.parametrize(
    "freq", [0, -1, True, np.bool_(True), 4.0, "A", "4", "", "ISO-W", object()]
)
def test_frequency_rejects_invalid_or_ambiguous_values(freq):
    with pytest.raises(InvalidIndex):
        Series([1], start=(2023, 1), freq=freq)


@pytest.mark.parametrize("options", [{}, {"start": (2023, 1)}, {"freq": "Q"}])
def test_constructor_requires_complete_time_information(options):
    with pytest.raises(ValueError, match="both start and freq"):
        Series([1], **options)


@pytest.mark.parametrize(
    "options", [{"start": (2023, 1)}, {"freq": "Q"}, {"start": (2023, 1), "freq": "Q"}]
)
def test_constructor_rejects_mixed_index_and_frequency_options(options):
    with pytest.raises(ValueError, match="mutually exclusive"):
        Series([1], index=PeriodIndex(Calendar.fixed(4), (2023, 1), 1), **options)


def test_invalid_labels_shapes_and_index_lengths_remain_errors():
    with pytest.raises(InvalidIndex):
        Series([1], start=(2023, 5), freq="Q")
    with pytest.raises(ValueError, match="one-dimensional"):
        Series([[1, 2]], start=(2023, 1), freq="Q")
    with pytest.raises(ValueError, match="match index length"):
        Series([1], index=PeriodIndex(Calendar.fixed(4), (2023, 1), 2))
    with pytest.raises(TypeError, match="PeriodIndex"):
        Series([1], index="invalid")
    with pytest.raises(BoundaryError):
        Series([1, 2], start=(9999, 4), freq="Q")


def test_public_labels_follow_immutable_transformations():
    original = Series([3, 5, 7, 11], start=(2023, 3), freq="Q")
    assert original[[2023, 4]] == 5
    assert original[1:3].start == (2023, 4)
    assert original[1:3].end == (2024, 1)
    assert original.shift_values(1).end == (2024, 3)
    changed = original.replace_periods((2023, 4), (2023, 4), values=19)
    assert (changed.start, changed.end, changed.freq) == (
        original.start,
        original.end,
        original.freq,
    )
    assert original.values.tolist() == [3, 5, 7, 11]
    for field in ("start", "end", "freq"):
        with pytest.raises((AttributeError, TypeError)):
            setattr(original, field, None)


def test_empty_series_exposes_origin_and_no_end():
    series = Series([], start=(2023, 4), freq="Q")
    assert series.start == (2023, 4)
    assert series.end is None and series.freq == 4


@pytest.mark.parametrize(
    "calendar,start,end",
    [
        (Calendar.gregorian_day(), date(2024, 2, 28), date(2024, 2, 29)),
        (Calendar.iso_week(), (2020, 53), (2021, 1)),
    ],
)
def test_explicit_civil_indices_keep_full_calendar_semantics(calendar, start, end):
    series = Series([3, 5], index=PeriodIndex(calendar, start, 2))
    assert series.calendar == calendar
    assert series.start == start and series.end == end
    assert series.freq is None


@pytest.mark.parametrize(
    "freq,start",
    [("D", (2023, 365)), ("W", (2023, 52)), (24, (2023, 23)), (36, (2023, 35))],
)
def test_frequency_round_trip_preserves_calendar_labels(tmp_path, freq, start):
    original = Series(
        [3, np.nan, 7], start=start, freq=freq, metadata={"title": "original"}
    )
    data = Dataset({"x": original}, metadata={"experiment": "synthetic"})
    path = write_csv(data, tmp_path / "data.csv")
    restored = read_csv(path)
    assert not restored.metadata
    actual = restored["x"]
    assert actual.index == original.index
    assert not actual.metadata
    assert (actual.start, actual.end, actual.freq) == (
        original.start,
        original.end,
        original.freq,
    )
    np.testing.assert_equal(actual.values, original.values)
    with pytest.raises(ValueError):
        actual.values.setflags(write=True)
