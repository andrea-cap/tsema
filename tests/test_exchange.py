"""Original PM-013 interchange tests; all inputs are authored in this module."""

import subprocess
import sys
from datetime import date

import numpy as np
import pytest

from tsema import (
    Calendar,
    Dataset,
    PeriodIndex,
    Series,
    from_frame,
    to_frame,
)

pytestmark = pytest.mark.requirement("PM-012", "PM-013")


def original_dataset():
    """Use unequal supports, missing data and an empty series to test fidelity."""
    c = Calendar.fixed(4)
    return Dataset(
        {
            "output": Series(
                [3.25, np.nan, 6.125],
                index=PeriodIndex(c, (2017, 2), 3),
                metadata={"unit": "original-index", "scale": 1},
            ),
            "input": Series([1 / 3, -2.5], index=PeriodIndex(c, (2017, 3), 2)),
            "empty": Series.empty(calendar=c, origin=(2020, 1)),
        },
        metadata={"purpose": "round-trip", "flag": True},
    )


def assert_same(actual, expected):
    """Compare all semantic fields, not display strings or object identities."""
    assert list(actual) == list(expected)
    assert actual.metadata == expected.metadata
    for name in actual:
        assert actual[name].index == expected[name].index
        assert actual[name].metadata == expected[name].metadata
        np.testing.assert_equal(actual[name].values, expected[name].values)


@pytest.mark.parametrize("index", ["period", "datetime", "label"])
def test_optional_pandas_round_trip(index):
    pytest.importorskip("pandas")
    data = original_dataset()
    frame = to_frame(data, index=index)
    assert set(frame.attrs["tsema"]) == {"calendars", "series", "metadata"}
    assert_same(from_frame(frame, calendar=Calendar.fixed(4)), data)
    frame.iloc[0, 0] = 99
    assert data["output"].values[0] == 3.25


@pytest.mark.parametrize(
    "calendar,start",
    [
        (Calendar.fixed(24), (2020, 1)),
        (Calendar.gregorian_day(), date(2020, 2, 28)),
        (Calendar.iso_week(), (2020, 53)),
    ],
)
def test_optional_pandas_preserves_unusual_calendar_labels(calendar, start):
    pytest.importorskip("pandas")
    data = Dataset({"a": Series([1, 2], index=PeriodIndex(calendar, start, 2))})
    assert_same(from_frame(to_frame(data), calendar=calendar), data)


def test_optional_pandas_rejects_irregular_duplicate_and_ambiguous_indices():
    pd = pytest.importorskip("pandas")
    calendar = Calendar.fixed(4)
    for index in (
        pd.PeriodIndex(["2020Q1", "2020Q1"], freq="Q"),
        pd.PeriodIndex(["2020Q1", "2020Q3"], freq="Q"),
        pd.PeriodIndex(["2020Q2", "2020Q1"], freq="Q"),
    ):
        with pytest.raises(ValueError):
            from_frame(pd.DataFrame({"x": [1, 2]}, index=index), calendar=calendar)
    frame = pd.DataFrame({"x": [1]}, index=pd.DatetimeIndex(["2020-02-01"]))
    with pytest.raises(ValueError):
        from_frame(frame, calendar=calendar)
    valid = pd.DataFrame({"x": [1]}, index=pd.DatetimeIndex(["2020-01-01"]))
    assert from_frame(valid, calendar=calendar, boundary="begin")["x"].values[0] == 1


def test_import_does_not_load_optional_pandas():
    subprocess.run(
        [sys.executable, "-c", "import tsema,sys; assert 'pandas' not in sys.modules"],
        check=True,
    )


def test_adapter_rejects_complex_observations_and_explains_missing_dependency(
    monkeypatch,
):
    import builtins

    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {"x": [1 + 2j]}, index=pd.period_range("2017Q1", periods=1, freq="Q")
    )
    with pytest.raises(ValueError):
        from_frame(frame, calendar=Calendar.fixed(4))
    original = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "pandas":
            raise ImportError("optional dependency unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    with pytest.raises(ImportError, match=r"tsema\[pandas\]"):
        to_frame(original_dataset())
