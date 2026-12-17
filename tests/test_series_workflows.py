"""Original n-ary aggregation and trusted Python transport contracts."""

import copy
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from tsema import (
    CalendarMismatch,
    Dataset,
    DomainError,
    Series,
    coalesce_series,
    combine_series,
)

pytestmark = pytest.mark.requirement("PM-003", "PM-006", "PM-012")


def _transport(data):
    series = data["a"]
    immutable = False
    try:
        series.values.setflags(write=True)
    except ValueError:
        immutable = True
    return (
        series.start,
        series.end,
        series.freq,
        series.values.tolist(),
        dict(data.metadata),
        immutable,
    )


@pytest.mark.parametrize("protocol", [4, 5])
def test_pickle_and_deepcopy_restore_true_immutability_and_shared_series(protocol):
    series = Series(
        [3, np.nan, 7],
        start=(2023, 365),
        freq="D",
        metadata={"unit": "index", "optional": None},
    )
    original = Dataset(
        {"a": series, "b": series, "empty": Series([], start=(2021, 53), freq="W")},
        metadata={"owner": "original"},
    )
    for restored in (
        pickle.loads(pickle.dumps(original, protocol=protocol)),
        copy.deepcopy(original),
    ):
        assert (
            list(restored) == list(original) and restored.metadata == original.metadata
        )
        assert restored["a"] is restored["b"]
        assert (
            restored["a"].index == series.index
            and restored["a"].metadata == series.metadata
        )
        np.testing.assert_equal(restored["a"].values, series.values)
        assert restored["empty"].end is None
        with pytest.raises(ValueError):
            restored["a"].values.setflags(write=True)
        with pytest.raises(TypeError):
            restored.metadata["owner"] = "changed"
        with pytest.raises((AttributeError, TypeError)):
            restored["a"].index = None


def test_dataset_can_cross_a_spawn_process():
    data = Dataset(
        {"a": Series([3, 5], start=(2020, 4), freq="Q")}, metadata={"case": "original"}
    )
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        result = pool.submit(_transport, data).result(timeout=30)
    assert result == ((2020, 4), (2021, 1), 4, [3.0, 5.0], {"case": "original"}, True)


def series_inputs():
    return [
        Series(v, start=(2020, 1), freq="Q")
        for v in ([0, 1, np.nan], [3, 4, 9], [6, np.nan, 12])
    ]


def test_nary_means_weights_missingness_and_coalescing_are_distinct():
    inputs = series_inputs()
    np.testing.assert_allclose(
        combine_series(inputs, reduction="mean", missing="skip").values, [3, 2.5, 10.5]
    )
    np.testing.assert_allclose(
        combine_series(
            inputs, reduction="mean", missing="skip", weights=[1, 2, 3]
        ).values,
        [4, 3, 10.8],
    )
    np.testing.assert_equal(
        combine_series(inputs, reduction="mean").values, [3, np.nan, np.nan]
    )
    np.testing.assert_equal(coalesce_series(inputs).values, [0, 1, 9])
    np.testing.assert_equal(
        combine_series(
            inputs, reduction="sum", missing="skip", weights=[1, -1, 0]
        ).values,
        [-3, -3, -9],
    )
    np.testing.assert_equal(
        combine_series(inputs, reduction="min", missing="skip").values, [0, 1, 9]
    )
    np.testing.assert_equal(
        combine_series(inputs, reduction="max", missing="skip").values, [6, 4, 12]
    )
    np.testing.assert_equal(inputs[0].values, [0, 1, np.nan])
    assert combine_series(inputs, reduction="sum").metadata == {}
    large = [Series([v], start=(2020, 1), freq="Y") for v in (1e16, 1.0, -1e16)]
    assert combine_series(large, reduction="sum").values[0] == 1


@pytest.mark.parametrize("join", ["inner", "outer", "left", "right"])
def test_common_support_and_empty_series(join):
    a = Series([1, np.nan], start=(2020, 1), freq="Q")
    b = Series([3, 4], start=(2020, 2), freq="Q")
    expected = {
        "inner": [(2020, 2), [3]],
        "outer": [(2020, 1), [1, 3, 4]],
        "left": [(2020, 1), [1, 3]],
        "right": [(2020, 2), [3, 4]],
    }[join]
    merged = coalesce_series([a, b], join=join)
    assert merged.start == expected[0]
    np.testing.assert_equal(merged.values, expected[1])
    empty = Series([], start=(2020, 1), freq="Q")
    assert len(combine_series([empty, a], reduction="sum", join="inner")) == 0
    all_missing = Series([np.nan, np.nan], start=(2020, 1), freq="Q")
    assert np.isnan(
        combine_series([all_missing], reduction="sum", missing="skip").values
    ).all()


@pytest.mark.parametrize(
    "options",
    [
        {"reduction": "invalid"},
        {"reduction": "sum", "missing": "invalid"},
        {"reduction": "sum", "weights": [0, 0, 0]},
        {"reduction": "mean", "weights": [1, -1, 1]},
        {"reduction": "min", "weights": [1, 1, 1]},
        {"reduction": "sum", "weights": [1]},
        {"reduction": "sum", "weights": [True, False, True]},
    ],
)
def test_invalid_combinations_are_not_ignored(options):
    with pytest.raises(ValueError):
        combine_series(series_inputs(), **options)


def test_combination_rejects_calendar_mismatch_and_overflow():
    with pytest.raises(CalendarMismatch):
        coalesce_series(
            [
                Series([1], start=(2020, 1), freq="Q"),
                Series([1], start=(2020, 1), freq="Y"),
            ]
        )
    with pytest.raises(ValueError):
        combine_series([], reduction="sum")
    values = [Series([1e308], start=(2020, 1), freq="Y") for _ in range(2)]
    with pytest.raises(DomainError):
        combine_series(values, reduction="sum")


def test_dataset_convenience_operations_use_the_same_nary_services():
    a, b, c = series_inputs()
    data = Dataset({"a": a, "b": b, "c": c})
    actual = data.combine(
        ["a", "b", "c"], reduction="mean", missing="skip", weights=[1, 2, 3]
    )
    expected = combine_series(
        [a, b, c], reduction="mean", missing="skip", weights=[1, 2, 3]
    )
    np.testing.assert_equal(actual.values, expected.values)
    np.testing.assert_equal(
        data.coalesce(["c", "a", "b"]).values, coalesce_series([c, a, b]).values
    )
    with pytest.raises(ValueError):
        data.combine(["a", "a"], reduction="mean")
