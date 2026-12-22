"""Civil month geometry and explicit observation times, from analytical calendars."""

from datetime import date

import numpy as np
import pytest

from tsema import (
    Calendar,
    Dataset,
    PeriodIndex,
    Series,
    read_csv,
    resample,
    write_csv,
)

pytestmark = pytest.mark.requirement("PM-002", "PM-011", "PM-013")


@pytest.mark.parametrize("parts,expected", [(2, [15, 16]), (3, [10, 10, 11])])
def test_month_partition_preserves_actual_january_day_counts(parts, expected, tmp_path):
    source = Series(
        np.ones(31), index=PeriodIndex(Calendar.gregorian_day(), date(2032, 1, 1), 31)
    )
    calendar = Calendar.month_partition(parts)
    result = resample(source, calendar=calendar, reduction="sum")
    np.testing.assert_allclose(result.values, expected)
    restored = resample(result, calendar=Calendar.fixed(12), reduction="sum")
    assert restored.values.tolist() == [31.0]
    for p in result.index:
        begin, end = calendar.bounds(p)
        assert calendar.containing(begin) == p and calendar.containing(end) == p
        assert calendar.from_ordinal(p.ordinal) == p
    target = write_csv(Dataset({"days": result}), tmp_path / "dataset.csv")
    assert read_csv(target)["days"].calendar == calendar
    assert str(result.index.first) == "(2032, 1)"


def test_month_partition_handles_leap_february_and_year_rollover():
    calendar = Calendar.month_partition(2)
    assert calendar.bounds((2032, 4)) == (date(2032, 2, 16), date(2032, 2, 29))
    assert calendar.period((2032, 24)).shift(1).label == (2033, 1)
    assert calendar.containing(date(2032, 2, 29)).label == (2032, 4)
    with pytest.raises(ValueError):
        Calendar.month_partition(4)


def test_explicit_observation_dates_interpolate_a_known_linear_clock():
    source = Series([0, 31, 60], index=PeriodIndex(Calendar.fixed(12), (2032, 1), 3))
    result = resample(
        source,
        calendar=Calendar.gregorian_day(),
        interpolation="linear_midpoint",
        evaluation="begin",
        observed_at=[date(2032, m, 15) for m in [1, 2, 3]],
    ).trim()
    assert result.index.first.label == date(2032, 1, 15)
    assert result.index.last.label == date(2032, 3, 15)
    np.testing.assert_allclose(result.values, np.arange(61))
    with pytest.raises(ValueError):
        resample(
            source,
            calendar=Calendar.gregorian_day(),
            interpolation="linear_midpoint",
            observed_at=[date(2031, 12, 1)] * 3,
        )


def test_period_coordinate_interpolation_has_declared_uniform_month_spacing():
    source = Series([0, 24, 72], index=PeriodIndex(Calendar.fixed(1), (2032, 1), 3))
    result = resample(
        source,
        calendar=Calendar.fixed(12),
        interpolation="linear_midpoint",
        coordinates="period",
        evaluation="begin",
    ).trim()
    assert result.index.first.label == (2032, 7) and result.index.last.label == (
        2034,
        7,
    )
    np.testing.assert_allclose(
        result.values, np.r_[np.arange(13) * 2, 24 + np.arange(1, 13) * 4], atol=1e-9
    )
