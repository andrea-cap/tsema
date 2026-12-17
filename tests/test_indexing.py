"""Original cases for user-requested year/period and date indexing contracts.

Inputs and expected values follow calendar arithmetic and the documented
selection contract, without external fixtures.
"""

from datetime import date

import numpy as np
import pytest

import tsema
from tsema import Calendar, InvalidIndex, PeriodIndex, Series

pytestmark = pytest.mark.requirement("PM-001", "PM-002", "PM-003", "PM-014")


def quarterly():
    return Series(
        [11, 13, 17, 19, 23, 29], index=PeriodIndex(Calendar.fixed(4), (2012, 2), 6)
    )


def test_series_display_uses_calendar_labels(capsys):
    quarterly = Series([3, np.nan], start=(2023, 4), freq="Q")
    daily = Series(
        [5], index=PeriodIndex(Calendar.gregorian_day(), date(2024, 2, 29), 1)
    )

    print(quarterly)
    print(daily)

    lines = capsys.readouterr().out.splitlines()
    assert lines[1:3] == ["(2023, 4): 3", "(2024, 1): missing"]
    assert lines[-1] == "2024-02-29: 5"


def test_year_period_points_and_inclusive_ranges():
    s = quarterly()
    assert s[[2012, 3]] == 13
    assert s[[[2012, 3]]] == 13
    assert s[[(2012, 3)]] == 13
    result = s[[[2012, 3], [2013, 2]]]
    np.testing.assert_equal(result.values, [13, 17, 19, 23])
    assert result.index.first.label == (2012, 3)
    assert result.index.last.label == (2013, 2)
    clipped = s[[[2010, 1], [2012, 3]]]
    np.testing.assert_equal(clipped.values, [11, 13])
    assert len(s[[[2020, 1], [2021, 1]]]) == 0
    assert s[0] == 11 and s[-1] == 29
    np.testing.assert_equal(s[1:3].values, [13, 17])
    np.testing.assert_equal(s.values, [11, 13, 17, 19, 23, 29])


def test_year_month_date_and_open_range_selectors():
    s = quarterly()
    np.testing.assert_equal(s["2012"].values, [11, 13, 17])
    np.testing.assert_equal(s["2013-01"].values, [19])
    assert s["2013-02-14"] == 19
    assert s[date(2013, 2, 14)] == 19
    assert s["2013-P01"] == 19
    np.testing.assert_equal(s["2012/2013-06"].values, [11, 13, 17, 19, 23])
    np.testing.assert_equal(s["/2012-12-31"].values, [11, 13, 17])
    np.testing.assert_equal(s["2013-04/"].values, [23, 29])
    np.testing.assert_equal(s["/"].values, s.values)


def test_daily_day_of_year_and_actual_iso_weeks():
    daily = Series(
        [2, 3, 5], index=PeriodIndex(Calendar.gregorian_day(), date(2024, 2, 28), 3)
    )
    assert daily[[2024, 60]] == 3
    assert daily["2024-02-29"] == 3
    np.testing.assert_equal(daily["2024-02"].values, [2, 3])
    np.testing.assert_equal(daily[[[2024, 59], [2024, 61]]].values, [2, 3, 5])
    nonleap = Series(
        [1], index=PeriodIndex(Calendar.gregorian_day(), date(2023, 12, 31), 1)
    )
    with pytest.raises(InvalidIndex):
        nonleap[[2023, 366]]
    weekly = Series([7, 11], index=PeriodIndex(Calendar.iso_week(), (2020, 53), 2))
    assert weekly[[2021, 1]] == 11
    assert weekly["2020-W53"] == 7
    np.testing.assert_equal(weekly["2020"].values, [7])


@pytest.mark.parametrize(
    "key",
    [
        [],
        [2012],
        [0, 1],
        [2012, 0],
        [2012, 5],
        [2012.0, 1],
        [True, 1],
        [[2012, 3], [2011, 1]],
        "2012-13",
        "2012-02-31",
        "2012/2013/2014",
        (2012, 2),
    ],
)
def test_invalid_selectors_are_explicit(key):
    with pytest.raises(InvalidIndex):
        quarterly()[key]


def test_indexed_updates_remain_immutable_and_public_names_are_python_style():
    s = quarterly()
    updated = s.replace_periods((2012, 3), (2013, 1), values=31)
    np.testing.assert_equal(updated[[[2012, 3], [2013, 1]]].values, [31, 31, 31])
    np.testing.assert_equal(s[[[2012, 3], [2013, 1]]].values, [13, 17, 19])
    with pytest.raises(TypeError):
        s[[2012, 3]] = 31
    assert not any(name.isupper() for name in tsema.__all__)
