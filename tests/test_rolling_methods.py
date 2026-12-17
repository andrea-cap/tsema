"""Window oracles use independent compensated sums, complete masks and labels."""

import math

import numpy as np
import pytest

from tsema import DomainError, Series

pytestmark = pytest.mark.requirement("PM-010", "PM-013")


def test_window_width_selects_trailing_periods_and_preserves_labels():
    series = Series([3, np.nan, 9, 15], start=(2023, 3), freq="Q")
    expected = series.rolling((-2, -1, 0), reduction="mean", missing="skip")
    actual = series.rolling(window=np.int64(3), reduction="mean", missing="skip")
    assert actual.start == expected.start == (2024, 1)
    np.testing.assert_array_equal(actual.values, [6, 12])
    np.testing.assert_array_equal(actual.values, expected.values)
    assert len(series.rolling(window=10**30, reduction="sum")) == 0


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"window": 2, "offsets": (0,)},
        *({"window": value} for value in (0, -1, True, 2.5)),
    ],
)
def test_rolling_rejects_missing_conflicting_or_invalid_window_specifications(options):
    series = Series([3, 6], start=(2024, 1), freq="Q")
    with pytest.raises(ValueError):
        series.rolling(reduction="sum", **options)


@pytest.mark.parametrize("method", ["auto", "direct", "prefix"])
@pytest.mark.parametrize("width", [1, 16, 129, 4097])
@pytest.mark.parametrize("missing", ["propagate", "skip"])
def test_window_methods_match_compensated_oracle_and_support(method, width, missing):
    rng = np.random.default_rng(12)
    values = rng.normal(size=width + 87)
    values[::19] = np.nan
    series = Series(values, start=(2010, 366), freq="D")
    for reduction in ("sum", "mean"):
        out = series.rolling(
            range(-width + 1, 1), reduction=reduction, method=method, missing=missing
        )
        expected = []
        for i in range(88):
            sample = values[i : i + width]
            finite = sample[~np.isnan(sample)]
            value = (
                (math.fsum(finite) / (len(finite) if reduction == "mean" else 1))
                if len(finite)
                else np.nan
            )
            if missing == "propagate" and len(finite) != width:
                value = np.nan
            expected.append(value)
        np.testing.assert_allclose(
            out.values, expected, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        assert out.start == series.period_at(width - 1).label


@pytest.mark.parametrize("method", ["direct", "prefix"])
def test_prefix_poisoning_cancellation_empty_and_all_missing(method):
    values = np.r_[1e20, np.ones(9000), -1e20, [1e16, 1, -1e16] * 3]
    series = Series(values, start=(2000, 1), freq="D")
    out = series.rolling(range(4), reduction="sum", method=method)
    expected = [math.fsum(values[i : i + 4]) for i in range(len(values) - 3)]
    np.testing.assert_array_equal(out.values, expected)
    exact = series.rolling(
        range(4), reduction="sum", method=method, cancellation_rtol=0
    )
    np.testing.assert_array_equal(exact.values, expected)
    empty = Series([1], start=(2000, 1), freq="Y").rolling(
        range(3), reduction="mean", method=method
    )
    assert len(empty) == 0
    missing = Series([np.nan] * 8, start=(2000, 1), freq="Y").rolling(
        range(3), reduction="sum", method=method, missing="skip"
    )
    assert np.isnan(missing.values).all()
    overflowing_missing = Series([1.7e308, 1.7e308, np.nan], start=(2000, 1), freq="Y")
    masked = overflowing_missing.rolling(range(3), reduction="sum", method=method)
    assert np.isnan(masked.values).all()
    with pytest.raises(DomainError):
        overflowing_missing.rolling(
            range(3), reduction="sum", method=method, missing="skip"
        )
    with pytest.raises(DomainError):
        Series([1.7e308] * 2, start=(2000, 1), freq="Y").rolling(
            range(2), reduction="sum", method=method
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "fast"},
        {"method": "prefix", "reduction": "min"},
        {"method": "prefix", "offsets": [0, 2]},
    ],
)
def test_inapplicable_method_is_explicit_error(kwargs):
    settings = {"offsets": [0, 1], "reduction": "sum", **kwargs}
    with pytest.raises(ValueError):
        Series([1, 2, 3], start=(2000, 1), freq="Y").rolling(**settings)
