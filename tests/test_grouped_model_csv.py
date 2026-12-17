"""Grouped/individual persistence preserves exact supports, masks and metadata."""

import tomllib

import numpy as np
import pytest

from tsema import (
    Dataset,
    Equation,
    Model,
    ModelSpec,
    ModelValidationError,
    Series,
    Variable,
    parse_expression,
)

pytestmark = pytest.mark.requirement("PM-014", "PM-015", "PM-016")


@pytest.mark.parametrize("csv_layout", ["grouped", "individual"])
def test_grouped_and_individual_files_preserve_all_series(csv_layout, tmp_path):
    data = Dataset(
        {
            "period": Series(
                [1, np.nan, 3], start=(2000, 1), freq="Q", metadata={"unit": "a"}
            ),
            "value": Series(
                [np.nan, 2, 9], start=(2000, 1), freq="Q", metadata={"unit": "b"}
            ),
            "shifted": Series([7, 8, 9], start=(2000, 2), freq="Q"),
            "annual": Series([1, 2, 3], start=(2000, 1), freq="Y"),
            "empty_a": Series([], start=(2000, 1), freq="Q"),
            "empty_b": Series([], start=(2000, 1), freq="Q", metadata={"x": None}),
        },
        metadata={"source": "original"},
    )
    spec = ModelSpec((Variable("y", "endo"),), (Equation("y", parse_expression("1")),))
    model = Model(spec, data)
    path = tmp_path / "model.toml"
    model.to_file(path, layout="split", csv_layout=csv_layout)
    assert len(list(tmp_path.rglob("*.csv"))) == (1 if csv_layout == "grouped" else 6)
    restored = Model.from_file(path)
    assert tuple(restored.data) == tuple(data)
    assert restored.data.metadata == data.metadata
    for name in data:
        assert restored.data[name].index == data[name].index
        assert restored.data[name].metadata == data[name].metadata
        np.testing.assert_array_equal(restored.data[name].values, data[name].values)
    if csv_layout == "grouped":
        doc = tomllib.loads(path.read_text())
        assert doc["data"]["series"][0]["file"] == doc["data"]["series"][1]["file"]
        assert doc["data"]["series"][0]["name"] != doc["data"]["series"][1]["name"]
    with pytest.raises(FileExistsError):
        model.to_file(path, layout="split", csv_layout=csv_layout)


def test_invalid_csv_layout(tmp_path):
    spec = ModelSpec((Variable("y", "endo"),), (Equation("y", parse_expression("1")),))
    for layout, csv_layout in [("inline", "individual"), ("split", "unknown")]:
        with pytest.raises(ModelValidationError):
            Model(spec).to_file(
                tmp_path / "a.toml", layout=layout, csv_layout=csv_layout
            )
