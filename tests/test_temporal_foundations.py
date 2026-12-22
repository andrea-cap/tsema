"""Original PM-001–PM-012/014 cases derived from the approved mathematics.

Source: original analytical inputs and calendar/algebraic properties authored
from analytical calendar/algebraic properties; no external fixtures are used.
"""

from datetime import date
from itertools import product

import numpy as np
import pytest

from tsema import (
    BooleanSeries,
    BoundaryError,
    Calendar,
    CalendarMismatch,
    Dataset,
    DomainError,
    InvalidIndex,
    MissingObservation,
    Period,
    PeriodIndex,
    Scenario,
    Series,
    Update,
    align,
    extend,
    merge,
    resample,
    splice,
)

pytestmark = pytest.mark.requirement("PM-001:PM-012", "PM-014")


def make(values, start=(2012, 1), count=4):
    """Construct only original small arrays on explicitly selected calendars."""
    return Series(values, index=PeriodIndex(Calendar.fixed(count), start, len(values)))


@pytest.mark.parametrize("count", [1, 2, 3, 4, 12, 24, 36, 365])
def test_period_coordinate_bijection(count):
    calendar = Calendar.fixed(count)
    last = calendar.period((2018, count))
    assert last.shift(1).label == (2019, 1)
    for n in range(-4, 5):
        p = last.shift(n)
        assert calendar.from_ordinal(p.ordinal) == p
        assert p.shift(-n) == last
    assert calendar.period(str(last)) == last


def test_actual_days_and_iso_week_years():
    daily, weekly = Calendar.gregorian_day(), Calendar.iso_week()
    assert daily.period("2000-02-28").shift(1).label == date(2000, 2, 29)
    assert daily.period("2100-02-28").shift(1).label == date(2100, 3, 1)
    assert weekly.period((2020, 53)).shift(1).label == (2021, 1)
    assert weekly.bounds((2020, 53)) == (date(2020, 12, 28), date(2021, 1, 3))
    assert Calendar.fixed(4).bounds((2024, 1)) == (date(2024, 1, 1), date(2024, 3, 31))
    assert Calendar.fixed(4).containing(date(2024, 4, 1)).label == (2024, 2)
    with pytest.raises(InvalidIndex):
        weekly.period((2021, 53))
    with pytest.raises(InvalidIndex):
        Calendar.fixed(24).bounds((2012, 1))


@pytest.mark.parametrize(
    "call",
    [
        lambda: Calendar.fixed(True),
        lambda: Calendar.fixed(0),
        lambda: Calendar("unknown"),
        lambda: Calendar("iso-week", 53),
        lambda: Calendar.fixed(4).period((2012, 5)),
        lambda: Calendar.fixed(4).period((True, 1)),
        lambda: Period(Calendar.iso_week(), (2021, 53)),
        lambda: PeriodIndex(Calendar.fixed(4), (2012, 1), -1),
        lambda: Calendar.gregorian_day().period("2100-02-29"),
    ],
)
def test_invalid_calendar_inputs(call):
    with pytest.raises((InvalidIndex, BoundaryError)):
        call()


def test_boundaries_empty_index_and_qualified_order():
    c = Calendar.fixed(4)
    with pytest.raises(BoundaryError):
        c.period((1, 1)).shift(-1)
    with pytest.raises(BoundaryError):
        c.period((9999, 4)).shift(1)
    with pytest.raises(CalendarMismatch):
        c.period((2012, 1)) < Calendar.fixed(12).period((2012, 1))
    index = PeriodIndex(c, (2012, 2), 4)
    assert [p.label for p in index] == [(2012, 2), (2012, 3), (2012, 4), (2013, 1)]
    assert index.at(-1) == index.last
    assert index.position((2013, 1)) == 3
    with pytest.raises(InvalidIndex):
        index.at(4)
    empty = PeriodIndex(c, (2012, 2), 0)
    assert empty.last is None and list(empty) == []


def test_series_is_an_immutable_snapshot():
    source = np.array([3.0, 5.0, 7.0, 9.0])
    metadata = {"unit": "index"}
    series = Series(
        source, index=PeriodIndex(Calendar.fixed(4), (2012, 2), 4), metadata=metadata
    )
    source[0], metadata["unit"] = 99, "changed"
    assert series.values[0] == 3 and series.metadata["unit"] == "index"
    with pytest.raises(ValueError):
        series.values.flags.writeable = True
    with pytest.raises(TypeError):
        series.metadata["unit"] = "changed"
    with pytest.raises((AttributeError, TypeError)):
        series.index = None
    assert series[-1] == 9
    assert series.at((2012, 3)) == 5
    np.testing.assert_array_equal(
        series.between((2012, 3), (2013, 1)).values, [5, 7, 9]
    )
    np.testing.assert_array_equal(series[1:3].values, [5, 7])
    with pytest.raises(InvalidIndex):
        series[::2]


@pytest.mark.parametrize("values", [[np.inf], [1j], [[1]], [1, 2]])
def test_storage_rejects_invalid_values_or_shape(values):
    with pytest.raises((ValueError, TypeError)):
        Series(values, index=PeriodIndex(Calendar.fixed(1), (2012, 1), 1))


def test_replacement_and_projection():
    s = make([3, 5, 7, 9])
    np.testing.assert_array_equal(
        s.replace_periods((2012, 2), (2012, 3), values=6).values, [3, 6, 6, 9]
    )
    np.testing.assert_array_equal(
        s.replace_positions([0, -1], [10, 12]).values, [10, 5, 7, 12]
    )
    np.testing.assert_array_equal(s.values, [3, 5, 7, 9])
    with pytest.raises(ValueError):
        s.replace_periods((2012, 2), (2012, 3), values=[6])
    with pytest.raises(InvalidIndex):
        s.replace_positions([0, 0], 1)
    with pytest.raises(InvalidIndex):
        s.replace_periods((2013, 1), (2013, 1), values=1)
    enlarged = s.replace_periods((2013, 2), (2013, 2), values=11, extend=True)
    np.testing.assert_equal(enlarged.values, [3, 5, 7, 9, np.nan, 11])
    np.testing.assert_equal(s.project((2011, 4), (2012, 2)).values, [np.nan, 3, 5])
    assert len(s.between((2015, 1), (2016, 1))) == 0
    assert len(s[2:1]) == 0


@pytest.mark.parametrize(
    "join,expected",
    [
        ("inner", [7]),
        ("outer", [3, 5, 7, np.nan, np.nan]),
        ("left", [3, 5, 7]),
        ("right", [7, np.nan, np.nan]),
    ],
)
def test_alignment_policies(join, expected):
    a, b = align(make([3, 5, 7]), make([10, 12, 14], start=(2012, 3)), join=join)
    np.testing.assert_equal(a.values, expected)
    assert a.index == b.index


def test_empty_alignment_and_calendar_mismatch():
    a, b = make([3]), make([5], start=(2013, 1))
    assert len(a + b) == 0
    empty = Series.empty(calendar=a.calendar, origin=(2000, 1))
    assert len(align(empty, a, join="outer")[0]) == 1
    assert len(align(empty, a)[0]) == 0
    with pytest.raises(CalendarMismatch):
        a + make([1], count=12)


def test_arithmetic_domains_and_metadata():
    s = make([2, 4, np.nan])
    np.testing.assert_equal(((10 - s) / 2).values, [4, 3, np.nan])
    np.testing.assert_equal((2 / s).values, [1, 0.5, np.nan])
    np.testing.assert_equal((s**2).values, [4, 16, np.nan])
    np.testing.assert_allclose(s.log().exp().values, s.values, equal_nan=True)
    np.testing.assert_equal(abs(-s).sqrt().values, [np.sqrt(2), 2, np.nan])
    for calculation in (
        lambda: s / 0,
        lambda: make([-1]).log(),
        lambda: make([-1]).sqrt(),
        lambda: make([-1]) ** 0.5,
        lambda: make([1000]).exp(),
    ):
        with pytest.raises(DomainError):
            calculation()
    with pytest.raises(TypeError):
        bool(s)


def test_three_valued_logic_complete_truth_table():
    for a, b in product([True, False, None], repeat=2):
        index = PeriodIndex(Calendar.fixed(1), (2012, 1), 1)
        x, y = BooleanSeries([a], index=index), BooleanSeries([b], index=index)
        expected_and = (
            False
            if a is False or b is False
            else None
            if a is None or b is None
            else True
        )
        expected_or = (
            True
            if a is True or b is True
            else None
            if a is None or b is None
            else False
        )
        assert (x & y).values == (expected_and,)
        assert (x | y).values == (expected_or,)
    s = make([1, np.nan, 3])
    assert (s > 2).values == (False, None, True)
    assert (~(s > 2)).values == (True, None, False)
    with pytest.raises(TypeError):
        bool(s > 2)
    with pytest.raises(TypeError):
        bool(BooleanSeries([None], index=PeriodIndex(Calendar.fixed(1), (2012, 1), 1)))


def test_shifts_differences_and_growth():
    s = make([3 * 1.25**i for i in range(6)])
    delayed = s.shift_values(2)
    np.testing.assert_equal(delayed.values, s.values)
    assert delayed.index.first.label == (2012, 3)
    np.testing.assert_allclose(s.growth().values, 25)
    np.testing.assert_allclose(s.growth(kind="log").values, np.log(1.25))
    np.testing.assert_allclose(s.growth(annualize=True).values, 100 * (1.25**4 - 1))
    quadratic = make([i * i for i in range(7)])
    np.testing.assert_equal(quadratic.difference(order=2).values, [2] * 5)
    with pytest.raises(DomainError):
        make([-2, 3]).growth(annualize=True)


def test_windows_cumulatives_rebasing_and_trim():
    s = make([2, 4, 6, 8])
    np.testing.assert_equal(s.rolling([-1, 0], reduction="sum").values, [6, 10, 14])
    np.testing.assert_equal(s.rolling([0, 1], reduction="mean").values, [3, 5, 7])
    assert len(s.rolling([-10, 0], reduction="sum")) == 0
    np.testing.assert_equal(s.rebase((2012, 1), (2012, 4)).values, [40, 80, 120, 160])
    x = make([np.nan, 2, np.nan, 4])
    np.testing.assert_equal(
        x.cumulative(reduction="sum", missing="skip").values, [np.nan, 2, 2, 6]
    )
    np.testing.assert_equal(
        x.cumulative(reduction="product", missing="skip").values, [np.nan, 2, 2, 8]
    )
    assert np.all(np.isnan(x.cumulative(reduction="sum").values))
    np.testing.assert_equal(
        make([2, np.nan, 3]).rolling([0, 1], reduction="sum", missing="skip").values,
        [2, 3],
    )
    assert np.isnan(
        make([np.nan, np.nan])
        .rolling([0, 1], reduction="sum", missing="skip")
        .values[0]
    )
    np.testing.assert_equal(
        make([np.nan, 2, np.nan, 4, np.nan]).trim().values, [2, np.nan, 4]
    )
    assert len(make([np.nan]).trim()) == 0
    np.testing.assert_equal(
        make([1, 2, 3], start=(2012, 4))
        .cumulative(reduction="sum", reset="year")
        .values,
        [1, 2, 5],
    )
    with pytest.raises(MissingObservation):
        x.rebase((2012, 1), (2012, 4))


def test_merge_splice_and_extrapolation():
    left, right = make([3, 5, 7]), make([10, 12, 14], start=(2012, 3))
    np.testing.assert_equal(
        merge(left, right, overlap="left").values, [3, 5, 7, 12, 14]
    )
    np.testing.assert_equal(
        merge(left, right, overlap="right").values, [3, 5, 10, 12, 14]
    )
    np.testing.assert_equal(
        merge(left, right, overlap=lambda x, y: x + y).values, [3, 5, 17, 12, 14]
    )
    np.testing.assert_equal(
        splice(left, right, anchor=(2012, 3), method="additive").values,
        [3, 5, 7, 9, 11],
    )
    np.testing.assert_allclose(
        splice(left, right, anchor=(2012, 3), method="multiplicative").values,
        [3, 5, 7, 8.4, 9.8],
    )
    np.testing.assert_allclose(
        extend(left, (2011, 4), (2013, 1), method="linear", window=3).values,
        [1, 3, 5, 7, 9, 11],
    )
    np.testing.assert_equal(
        extend(left, (2012, 1), (2013, 1), method="constant").values, [3, 5, 7, 7, 7]
    )
    np.testing.assert_equal(
        extend(left, (2012, 1), (2013, 1), method="value", value=20).values,
        [3, 5, 7, 20, 20],
    )
    geometric = make([4, 8])
    np.testing.assert_equal(
        extend(geometric, (2011, 4), (2012, 4), method="growth", rate=1).values,
        [2, 4, 8, 16, 32],
    )
    square = make([0, 1, 4])
    np.testing.assert_allclose(
        extend(
            square, (2012, 1), (2013, 1), method="polynomial", degree=2, window=3
        ).values,
        [0, 1, 4, 9, 16],
        atol=1e-12,
    )


def test_resampling_conservation_stock_and_missing():
    monthly = make([3, 5, 7], count=12)
    target = Calendar.fixed(4)
    assert resample(monthly, calendar=target, reduction="sum").values[0] == 15
    assert resample(monthly, calendar=target, reduction="mean").values[0] == 5
    assert resample(monthly, calendar=target, reduction="last").values[0] == 7
    bad = make([3, np.nan, 7], count=12)
    assert np.isnan(resample(bad, calendar=target, reduction="sum").values[0])
    assert (
        resample(bad, calendar=target, reduction="sum", missing="skip").values[0] == 10
    )
    with pytest.raises(MissingObservation):
        resample(make([3, 5], count=12), calendar=target, reduction="sum")
    assert np.isnan(
        resample(
            make([3, 5], count=12),
            calendar=target,
            reduction="sum",
            completeness="missing",
        ).values[0]
    )
    assert (
        resample(
            make([3, 5], count=12),
            calendar=target,
            reduction="sum",
            completeness="partial",
        ).values[0]
        == 8
    )


def test_abstract_partitions_and_civil_duration_weights():
    source = make([10, 20, 30, 40, 50], count=5)
    split = resample(
        source,
        calendar=Calendar.fixed(10),
        interpolation="repeat",
        flow_allocation="duration",
    )
    np.testing.assert_equal(split.values, [5, 5, 10, 10, 15, 15, 20, 20, 25, 25])
    np.testing.assert_equal(
        resample(split, calendar=source.calendar, reduction="sum").values, source.values
    )
    weighted = resample(
        make([1, 4, 2], start=(2021, 1), count=12),
        calendar=Calendar.fixed(4),
        reduction="duration_mean",
    )
    assert weighted.values[0] == pytest.approx(205 / 90)
    days = Series(
        np.ones(29), index=PeriodIndex(Calendar.gregorian_day(), date(2024, 2, 1), 29)
    )
    assert resample(days, calendar=Calendar.fixed(12), reduction="sum").values[0] == 29
    with pytest.raises(ValueError):
        resample(source, calendar=Calendar.fixed(6), interpolation="repeat")
    with pytest.raises(CalendarMismatch):
        resample(make([1], count=5), calendar=Calendar.gregorian_day(), reduction="sum")


def test_linear_interpolation_respects_anchor_domain():
    quarterly = make([0, 90], start=(2021, 1), count=4)
    output = resample(
        quarterly, calendar=Calendar.fixed(12), interpolation="linear_begin"
    )
    np.testing.assert_equal(output.values, [0, 31, 59, 90, np.nan, np.nan])
    endpoint = resample(
        quarterly,
        calendar=Calendar.fixed(12),
        interpolation="linear_begin",
        extrapolation="endpoint",
    )
    np.testing.assert_equal(endpoint.values, [0, 31, 59, 90, 90, 90])


def test_dataset_scenarios_are_ordered_atomic_and_immutable():
    series = make([3, 5, 7, 9])
    data = Dataset({"x": series, "y": series * 2}, metadata={"experiment": "original"})
    inputs = np.array([2.0, 3.0])
    update = Update("x", (2012, 2), (2012, 3), values=inputs)
    inputs[:] = 100
    result = data.apply_scenario(
        Scenario((update, Update("x", (2012, 2), (2012, 3), values=1, action="add")))
    )
    np.testing.assert_equal(result["x"].values, [3, 3, 4, 9])
    np.testing.assert_equal(data["x"].values, [3, 5, 7, 9])
    assert result.metadata == data.metadata
    assert list(data.select(["y", "x"])) == ["y", "x"]
    assert list(data.rename({"x": "z"})) == ["z", "y"]
    with pytest.raises(ValueError):
        data.rename({"x": "y"})
    with pytest.raises(KeyError):
        data.apply_scenario(
            Scenario((update, Update("absent", (2012, 1), (2012, 1), values=0)))
        )
    np.testing.assert_equal(data["x"].values, [3, 5, 7, 9])
    mixed = data.with_series(
        {
            "daily": Series(
                [1], index=PeriodIndex(Calendar.gregorian_day(), date(2012, 1, 1), 1)
            )
        }
    )
    with pytest.raises(CalendarMismatch):
        mixed.align()


def test_inspection_display_and_empty_metadata():
    series = make([np.nan, -240, 3])
    assert series.inspect()["magnitude"] == 2
    assert series.inspect()["missing"] == 1
    assert "NaN" in str(series) and "Series [Q]" in str(series)
    assert "PeriodIndex" in repr(series)
    assert make([0]).inspect()["magnitude"] == 0
    assert make([np.nan]).inspect()["magnitude"] is None
    assert (
        Series.empty(calendar=series.calendar, origin=(2012, 1)).inspect()["end"]
        is None
    )


@pytest.mark.parametrize("freq", ["Y", "S", "Q", "M", "W", "D", 24, 36, 7])
def test_period_and_series_display(freq):
    series = Series([1.25], start=(2026, 1), freq=freq)
    assert str(series.index.first) == "(2026, 1)"
    assert series[str(series.index.first)] == series["2026-P01"] == 1.25
    assert str(series).startswith(f"Series [{freq}]")
    assert "(2026, 1): 1.25" in str(series)


@pytest.mark.parametrize(
    "calendar,label,expected",
    [
        (Calendar.iso_week(), (2026, 3), "2026-W03"),
        (Calendar.gregorian_day(), date(2026, 1, 15), "2026-01-15"),
        (Calendar.fixed(53), (2026, 1), "(2026, 1)"),
    ],
)
def test_explicit_calendars_keep_unambiguous_labels(calendar, label, expected):
    series = Series([2], index=PeriodIndex(calendar, label, 1))
    assert str(series.index.first) == expected
    assert f"[{calendar.id}]" in str(series)
    assert expected in str(Dataset({"x": series}))


def test_dataset_display_distinguishes_missing_and_unsupported():
    data = Dataset({"x": make([1, np.nan]), "y": make([3], (2012, 2)), "z": make([])})
    assert [line.split() for line in str(data).splitlines()[2:]] == [
        ["Period", "x", "y", "z"],
        ["(2012,", "1)", "1", "—", "—"],
        ["(2012,", "2)", "NaN", "3", "—"],
    ]
    assert "PeriodIndex" in repr(data)
    assert str(Dataset({})) == "Dataset (0 series)"
    assert "0 periods" in str(Dataset({"z": make([])}))


def test_dataset_display_mixed_calendars():
    data = Dataset({"x": make([1, 2]), "y": make([], count=12)})
    lines = [" ".join(line.split()) for line in str(data).splitlines()]
    assert lines[2:] == [
        "Series Freq Start End Obs",
        "x Q (2012, 1) (2012, 2) 2",
        "y M (2012, 1) — 0",
    ]


def test_dataset_display_bounds_both_axes_without_alignment(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("display must not align the entire dataset")

    monkeypatch.setattr(Dataset, "align", fail)
    data = Dataset({f"x{i}": make([1], (1 if i == 0 else 9999, 1)) for i in range(10)})
    text = str(data)
    assert len(text.splitlines()) == 16
    assert "(1, 1)" in text and "(9999, 1)" in text
    assert "x0" in text and "x9" in text and "…" in text and "x5" not in text


@pytest.mark.parametrize("freq,index", [("Q", "label"), ("D", "period")])
def test_pandas_encoded_labels_round_trip(freq, index):
    pytest.importorskip("pandas")
    from tsema.pandas import from_frame, to_frame

    s = Series([1, 2], start=(2026, 1), freq=freq)
    frame = to_frame(Dataset({"x": s}), index=index)
    assert list(frame.index) == ["2026-P01", "2026-P02"]
    restored = from_frame(frame, calendar=s.calendar)["x"]
    assert restored.index == s.index
    np.testing.assert_array_equal(restored.values, s.values)
