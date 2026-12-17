"""Frequency headers and year/period CSV coordinates preserve calendar semantics."""

from datetime import date

import numpy as np
import pytest

from tsema import (
    Calendar,
    Dataset,
    Model,
    ModelValidationError,
    PeriodIndex,
    ResourceLimitError,
    Series,
    read_csv,
    write_csv,
)
from tsema.persistence._calendar_codec import calendar_from_record, calendar_record


@pytest.mark.parametrize(
    "record, expected",
    [
        ({"kind": "fixed", "freq": 1}, Calendar.fixed(1)),
        ({"kind": "fixed", "freq": "Y"}, Calendar.fixed(1)),
        ({"kind": "fixed", "freq": "Q"}, Calendar.fixed(4)),
        ({"kind": "fixed", "freq": 7}, Calendar.fixed(7)),
        ({"kind": "year-day", "freq": "D"}, Calendar.daily()),
        ({"kind": "year-week", "freq": "W"}, Calendar.weekly()),
        ({"kind": "gregorian-day"}, Calendar.gregorian_day()),
        ({"kind": "iso-week"}, Calendar.iso_week()),
    ],
)
def test_calendar_file_records_use_frequency_without_changing_calendar_kind(
    record, expected
):
    assert calendar_from_record(record) == expected
    saved = calendar_record(expected)
    assert "periods_per_year" not in saved
    assert calendar_from_record(saved) == expected


@pytest.mark.parametrize(
    "record",
    [
        {"kind": "fixed", "periods_per_year": 4},
        {"kind": "fixed", "freq": True},
        {"kind": "fixed", "freq": 4.0},
        {"kind": "fixed", "freq": 0},
        {"kind": "fixed"},
        {"kind": "gregorian-day", "freq": "D"},
        {"kind": "iso-week", "freq": "W"},
    ],
)
def test_invalid_or_obsolete_calendar_file_fields_are_rejected(record):
    with pytest.raises(ValueError):
        calendar_from_record(record)


@pytest.mark.parametrize(
    "freq", ["Y", "S", "Q", "M", "W", "D", "q", 3, 7, 24, 36, 53, 366]
)
def test_frequency_header_matches_series(tmp_path, freq):
    expected = Series(
        [1.5, np.nan],
        start=(2023, Calendar.from_frequency(freq).periods_per_year),
        freq=freq,
    )
    path = tmp_path / "data.csv"
    path.write_text(f"year,{freq},x\n2023,{expected.start[1]},1.5\n2024,1,\n")
    actual = read_csv(path)["x"]
    assert actual.index == expected.index
    np.testing.assert_array_equal(actual.values, expected.values)


@pytest.mark.parametrize(
    "calendar,start",
    [
        (Calendar.fixed(24), (2024, 24)),
        (Calendar.fixed(53), (2024, 53)),
        (Calendar.fixed(366), (2019, 366)),
        (Calendar.gregorian_day(), date(2019, 12, 31)),
        (Calendar.gregorian_day(), date(2020, 12, 31)),
        (Calendar.iso_week(), (2020, 53)),
        (Calendar.month_partition(3), (2024, 36)),
        (Calendar.daily(), (2019, 366)),
    ],
)
def test_all_calendar_kinds_roundtrip(tmp_path, calendar, start):
    source = Series([1, np.nan], index=PeriodIndex(calendar, start, 2))
    path = write_csv(Dataset({"x": source}), tmp_path / "data.csv")
    actual = read_csv(path)["x"]
    assert actual.index == source.index
    np.testing.assert_array_equal(actual.values, source.values)


def test_mixed_dataset_preserves_unequal_supports_missing_and_empty(tmp_path):
    source = Dataset(
        {
            "year": Series([1, np.nan, 3], start=(2020, 4), freq="Q"),
            "prices": Series([1 / 3], start=(2025, 2), freq="M"),
            "empty": Series([], start=(1999, 366), freq="D"),
            "period": Series([7, 8], start=(2024, 1), freq=7),
        },
        metadata={"title": "not serialized"},
    )
    path = write_csv(source, tmp_path / "data.csv")
    assert (
        path.read_text().splitlines()[0]
        == "year,Q,year,year,M,prices,year,D,empty,year,7,period"
    )
    actual = read_csv(path)
    assert list(actual) == list(source)
    assert not actual.metadata
    for name in source:
        assert actual[name].index == source[name].index
        np.testing.assert_array_equal(actual[name].values, source[name].values)
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(FileExistsError):
        write_csv(source, path)
    write_csv(source, path, overwrite=True)


def test_empty_dataset_roundtrip(tmp_path):
    assert len(read_csv(write_csv(Dataset({}), tmp_path / "empty.csv"))) == 0


@pytest.mark.parametrize(
    "body,match",
    [
        ("year,period,x\n2024,1,1\n", "frequency"),
        ("year,0,x\n2024,1,1\n", "frequency"),
        ("year,Q,x,year,M,x\n", "unique"),
        ("year,Q,x\n2024,5,1\n", "row 2"),
        ("year,gregorian-day,x\n2019,366,1\n", "Gregorian"),
        ("year,iso-week,x\n2021,53,1\n", "row 2"),
        ("year,Q,x\n2024,1,1\n2024,1,2\n", "unique"),
        ("year,Q,x\n2024,2,1\n2024,1,2\n", "increasing"),
        ("year,Q,x\n2024,1,EMPTY\n2024,2,1\n", "EMPTY"),
        ("year,Q,x\n2024,1,1\n2024,2,EMPTY\n", "EMPTY"),
        ("year,Q,x\n,,,\n", "ragged"),
        ("year,Q,x\n,,,1\n", "ragged"),
        ("year,Q,x\n,,\n2024,1,1\n", "trailing"),
        ("year,Q,x\n2024,,1\n", "row 2"),
        ("year,Q,x\n", "origin"),
        ("date,x\n2024-01-01,1\n", "triplets"),
        ("year,Q,x\n2024,1,nan\n", "finite"),
        ("year,Q,x\n2024,1,1e400\n", "finite"),
    ],
)
def test_invalid_csv_is_diagnostic(tmp_path, body, match):
    path = tmp_path / "bad.csv"
    path.write_text(body)
    with pytest.raises(ModelValidationError, match=match):
        read_csv(path)


def test_options_gap_fill_selection_and_budgets(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("year;Q;x;year;M;ignored\n2024;2;1,5;2024;1;text\n2024;4;3,5;;;\n")
    options = dict(columns={"selected": "x"}, delimiter=";", decimal_separator=",")
    with pytest.raises(ModelValidationError, match="contiguous"):
        read_csv(path, **options)
    actual = read_csv(path, **options, gaps="fill")
    np.testing.assert_array_equal(actual["selected"].values, [1.5, np.nan, 3.5])
    with pytest.raises(ResourceLimitError):
        read_csv(path, **options, gaps="fill", max_periods=2)
    with pytest.raises(ResourceLimitError):
        read_csv(path, max_bytes=2)
    with pytest.raises(ModelValidationError):
        read_csv(path, delimiter=";", columns={"x": "absent"})


def test_custom_missing_decimal_and_bom(tmp_path):
    source = Dataset({"x": Series([np.nan, 1.25], start=(2024, 1), freq="Q")})
    path = write_csv(
        source,
        tmp_path / "custom.csv",
        delimiter=";",
        decimal_separator=",",
        missing="--",
    )
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    actual = read_csv(
        path, delimiter=";", decimal_separator=",", missing_values=("--",)
    )
    np.testing.assert_array_equal(actual["x"].values, source["x"].values)


def test_model_external_calendar_is_optional_and_asserted_if_present(tmp_path):
    (tmp_path / "data.csv").write_text("year;Q;driver\n2024;4;4\n2025;1;5\n")
    text = """name="response"
equations=["out=2+3*driver"]
[[variables]]
name="driver"
role="exo"
[[data.series]]
name="driver"
file="data.csv"
csv={delimiter=";"}
"""
    path = tmp_path / "model.toml"
    path.write_text(text)
    model = Model.from_file(path)
    np.testing.assert_allclose(
        model.solve(start=(2024, 4), end=(2025, 1)).trajectory["out"].values, [14, 17]
    )
    path.write_text(text + 'calendar={kind="fixed",freq="M"}\n')
    with pytest.raises(ModelValidationError, match="frequency header"):
        Model.from_file(path)


def test_total_budget_counts_independent_series(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("year,Q,a,year,M,b\n2024,1,1,2024,1,1\n2024,2,2,2024,2,2\n")
    with pytest.raises(ResourceLimitError, match="mixed.csv.*budget"):
        read_csv(path, max_periods=3)
    assert len(read_csv(path, max_periods=4)) == 2


@pytest.mark.parametrize("name", ["year", "Q", "a,b", 'a"b', "GDP in €", "line\nbreak"])
def test_quoted_and_coordinate_like_series_names_roundtrip(tmp_path, name):
    source = Series([1 / 3, np.nan], start=(2024, 1), freq="Q")
    path = write_csv(Dataset({name: source}), tmp_path / "quoted.csv")
    restored = read_csv(path)
    assert list(restored) == [name]
    np.testing.assert_array_equal(restored[name].values, source.values)


@pytest.mark.parametrize("missing", ["EMPTY", "0", "NaN", "inf", None])
def test_invalid_missing_output_tokens_cannot_ambiguously_encode_values(
    tmp_path, missing
):
    data = Dataset({"x": Series([1], start=(2024, 1), freq="Y")})
    with pytest.raises(ValueError):
        write_csv(data, tmp_path / "bad.csv", missing=missing)
    assert not (tmp_path / "bad.csv").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"delimiter": "\0"},
        {"delimiter": ";", "decimal_separator": ";"},
        {"missing_values": ["EMPTY"]},
        {"missing_values": "NA"},
        {"gaps": "interpolate"},
        {"max_periods": True},
        {"max_bytes": 0},
    ],
)
def test_invalid_csv_configuration_is_rejected(tmp_path, options):
    path = tmp_path / "data.csv"
    path.write_text("year,Q,x\n2024,1,1\n")
    with pytest.raises(ValueError):
        read_csv(path, **options)


def test_oversized_civil_year_has_a_source_and_row_diagnostic(tmp_path):
    path = tmp_path / "large-year.csv"
    path.write_text("year,gregorian-day,x\n9999999999999999999999999,1,1\n")
    with pytest.raises(ModelValidationError, match="large-year.csv.*row 2"):
        read_csv(path)


def test_csv_ignores_json_files_beside_it(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("year,Y,x\n2024,1,7\n")
    (tmp_path / "data.csv.json").write_text("not a data source")
    assert read_csv(path)["x"].values.tolist() == [7]
