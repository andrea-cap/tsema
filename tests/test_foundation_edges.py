"""Original boundary and metamorphic checks of PM-001–PM-014 contracts."""

from datetime import date

import numpy as np
import pytest

from tsema import (
    BooleanSeries,
    Calendar,
    CalendarMismatch,
    Dataset,
    DomainError,
    InvalidIndex,
    MissingObservation,
    PeriodIndex,
    Scenario,
    Series,
    Update,
    align,
    extend,
    resample,
    splice,
)

pytestmark = pytest.mark.requirement("PM-001:PM-014")


def sample(values, start=(2019, 1), frequency=4):
    return Series(
        values, index=PeriodIndex(Calendar.fixed(frequency), start, len(values))
    )


def test_seeded_original_alignment_and_shift_properties():
    rng = np.random.default_rng(81723)
    for start in range(1, 5):
        left = sample(rng.normal(size=9), start=(2019, start))
        right = sample(rng.normal(size=7), start=(2020, start))
        a, b = align(left, right)
        np.testing.assert_allclose((left + right).values, (right + left).values)
        for i, period in enumerate(a.index):
            assert a.values[i] == left.at(period)
            assert b.values[i] == right.at(period)
        np.testing.assert_array_equal(
            left.shift_values(3).shift_values(-3).values, left.values
        )
        assert left.shift_values(3).shift_values(-3).index == left.index


def test_real_domain_checks_apply_to_updates_and_adapters():
    s = sample([1, 2])
    complex_values = np.array([2 + 3j])
    for call in (
        lambda: s.replace_periods((2019, 1), (2019, 1), values=complex_values),
        lambda: s.replace_positions([0], complex_values),
        lambda: Update("x", (2019, 1), (2019, 1), values=complex_values),
    ):
        with pytest.raises(DomainError):
            call()


@pytest.mark.parametrize(
    "metadata", [{"unit": []}, {"scale": float("nan")}, {1: "invalid"}]
)
def test_metadata_is_finite_scalar_only(metadata):
    with pytest.raises((TypeError, ValueError)):
        Series(
            [1], index=PeriodIndex(Calendar.fixed(1), (2019, 1), 1), metadata=metadata
        )


def test_empty_and_error_policies_do_not_guess():
    s = sample([1, 2, 3])
    for call in (
        lambda: align(s, s, join="guess"),
        lambda: s.between((2020, 1), (2019, 1)),
        lambda: s.project((2020, 1), (2019, 1)),
        lambda: s.replace_periods((2020, 1), (2019, 1), values=0),
        lambda: s.replace_positions([0, 1], [3]),
        lambda: s.difference(periods=0),
        lambda: s.growth(kind="guess"),
        lambda: s.growth(kind="log", annualize=True),
        lambda: s.rolling([0, 0], reduction="sum"),
        lambda: s.cumulative(reduction="mean"),
        lambda: s.cumulative(reduction="sum", reset="month"),
        lambda: s.rebase((2019, 1), (2019, 2), statistic="single"),
    ):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(DomainError):
        s + np.inf
    with pytest.raises(TypeError):
        s + object()
    with pytest.raises(TypeError):
        s == "invalid"
    with pytest.raises(DomainError):
        sample([0]).rebase((2019, 1), (2019, 1))
    np.testing.assert_equal((2 ** sample([1, 2])).values, [2, 4])
    np.testing.assert_equal((+s).values, s.values)
    assert bool(
        BooleanSeries([True], index=s.index.__class__(s.calendar, (2019, 1), 1))
    )
    with pytest.raises(TypeError):
        BooleanSeries([True], index=[1])
    with pytest.raises(ValueError):
        BooleanSeries([1], index=PeriodIndex(s.calendar, (2019, 1), 1))


def test_extrapolation_rejects_unidentified_or_missing_rules():
    s = sample([1, np.nan, 4])
    cases = [
        dict(method="guess"),
        dict(method="growth", rate=-1),
        dict(method="value"),
        dict(method="linear", window=3),
        dict(method="polynomial", degree=3, window=2),
    ]
    for options in cases:
        with pytest.raises(ValueError):
            extend(s, (2018, 4), (2020, 1), **options)
    with pytest.raises(MissingObservation):
        extend(
            Series.empty(calendar=s.calendar, origin=(2019, 1)),
            (2019, 1),
            (2020, 1),
            method="constant",
        )
    with pytest.raises(MissingObservation):
        extend(sample([np.nan]), (2018, 4), (2019, 2), method="constant")
    with pytest.raises(ValueError):
        extend(s, (2019, 2), (2020, 1), method="missing")
    with pytest.raises(DomainError):
        splice(sample([1]), sample([0]), anchor=(2019, 1), method="multiplicative")
    with pytest.raises(CalendarMismatch):
        splice(
            sample([1]), sample([1], frequency=12), anchor=(2019, 1), method="additive"
        )


def test_daily_month_reset_and_interpolation_missing_policy():
    daily = Series(
        [2, np.nan, 3, 4],
        index=PeriodIndex(Calendar.gregorian_day(), date(2024, 1, 30), 4),
    )
    np.testing.assert_equal(
        daily.cumulative(reduction="sum", reset="month", missing="skip").values,
        [2, 2, 3, 7],
    )
    quarterly = sample([1, np.nan, 5], frequency=4)
    propagation = resample(
        quarterly, calendar=Calendar.fixed(12), interpolation="linear_begin"
    )
    assert np.isnan(propagation.values[1])
    skipped = resample(
        quarterly,
        calendar=Calendar.fixed(12),
        interpolation="linear_begin",
        missing="skip",
    )
    assert np.isfinite(skipped.values[1])
    absent = resample(
        sample([np.nan, np.nan]),
        calendar=Calendar.fixed(12),
        interpolation="linear_midpoint",
        missing="skip",
    )
    assert np.all(np.isnan(absent.values))


def test_resampling_requires_declared_policies():
    s = sample([1, 2])
    for options in (
        {},
        {"reduction": "sum", "interpolation": "repeat"},
        {"reduction": "unknown"},
        {"reduction": "sum", "missing": "unknown"},
        {"interpolation": "unknown"},
        {"interpolation": "repeat", "flow_allocation": "unknown"},
    ):
        with pytest.raises(ValueError):
            resample(s, calendar=Calendar.fixed(12), **options)
    with pytest.raises(ValueError):
        resample(s, calendar=Calendar.fixed(12), reduction="sum")
    with pytest.raises(ValueError):
        resample(
            sample([1, 2, 3], frequency=12),
            calendar=Calendar.fixed(4),
            interpolation="repeat",
            flow_allocation="level",
        )
    repeated = resample(
        s, calendar=Calendar.fixed(12), interpolation="repeat", flow_allocation="level"
    )
    np.testing.assert_equal(repeated.values, [1, 1, 1, 2, 2, 2])


def test_dataset_configuration_and_scenario_guards():
    s = sample([2, 3])
    for source in ({"x": 1}, {"": s}, [("x", s), ("x", s)]):
        with pytest.raises(TypeError):
            Dataset(source)
    data = Dataset({"x": s})
    with pytest.raises(ValueError):
        data.select(["x", "x"])
    with pytest.raises(KeyError):
        data.rename({"missing": "z"})
    with pytest.raises(ValueError):
        data.align(join="guess")
    assert len(Dataset({}).align()) == 0
    with pytest.raises(TypeError):
        Scenario((1,))
    with pytest.raises(ValueError):
        Update("x", (2019, 1), (2019, 1), values=1, action="guess")
    with pytest.raises(ValueError):
        Update("x", (2019, 1), (2019, 1), values=[[1]])
    with pytest.raises(InvalidIndex):
        data.apply_scenario(Scenario((Update("x", (2018, 1), (2018, 1), values=0),)))
