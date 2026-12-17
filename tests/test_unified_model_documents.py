"""One declarative model format with explicit computation-time requirements."""

import tomllib

import numpy as np
import pytest

from tsema import (
    BoundaryError,
    Dataset,
    ExpressionLimits,
    MissingObservation,
    Model,
    ModelValidationError,
    ResourceLimitError,
    Series,
    SolverOptions,
    parse_model_spec,
    read_model_spec,
)

pytestmark = pytest.mark.requirement("PM-013", "PM-015", "PM-016", "PM-032")

MODEL = """name = "response"
equations = ["y = a + 2*x"]
[[variables]]
name = "x"
role = "exo"
[[parameters]]
name = "a"
"""


def write_model(tmp_path, text=MODEL):
    path = tmp_path / "model.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    "equations",
    ['equations = ["y = 14"]', '[[equations]]\noutput = "y"\nexpression = "14"'],
)
def test_minimal_document_is_shared_by_all_readers(tmp_path, equations):
    text = 'name = "constant"\n' + equations + "\n"
    path = write_model(tmp_path, text)
    model = Model.from_file(path)
    assert model.spec == read_model_spec(path) == parse_model_spec(text)
    assert not model.data and not model.spec.parameters
    assert model.solver == SolverOptions()
    result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y")
    assert result.trajectory["y"][0] == pytest.approx(14.0)


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_saved_complete_model_can_be_read_as_specification(tmp_path, layout):
    model = Model.from_equations(
        "y = a + 2*x",
        inputs=("x",),
        parameters={"a": 1.0},
        data=Dataset({"x": Series([3, 4], start=(2024, 1), freq="Y")}),
    )
    path = model.to_file(tmp_path / "model.toml", layout=layout)
    # The envelope has just model declarations and optional application fields.
    record = tomllib.loads(path.read_text())
    assert set(record) == {
        "name",
        "limits",
        "variables",
        "parameters",
        "equations",
        "restrictions",
        "regressions",
        "path_constraints",
        "metadata",
        "metadata_nulls",
        "solver",
        "data",
    } | ({"equation_files", "equation_order"} if layout == "split" else set())
    restored = Model.from_file(path)
    assert (
        restored.spec
        == read_model_spec(path)
        == parse_model_spec(
            path.read_text(),
            base_path=tmp_path,
        )
    )
    before = model.solve(start=(2024, 1), end=(2025, 1)).trajectory["y"].values
    after = restored.solve(start=(2024, 1), end=(2025, 1)).trajectory["y"].values
    np.testing.assert_allclose(before, after, atol=1e-12)
    if layout == "split":
        for csv in tmp_path.rglob("*.csv"):
            csv.unlink()
        assert read_model_spec(path) == restored.spec
        with pytest.raises(ModelValidationError, match=r"data.series\[0\].*csv"):
            Model.from_file(path)


def test_parse_text_requires_a_directory_only_for_equation_files(tmp_path):
    text = MODEL.replace(
        'equations = ["y = a + 2*x"]', 'equation_files = ["response.eq"]'
    )
    (tmp_path / "response.eq").write_text("y = a + 2*x\n")
    with pytest.raises(ModelValidationError, match="base_path"):
        parse_model_spec(text)
    path = write_model(tmp_path, text)
    assert parse_model_spec(text, base_path=tmp_path) == read_model_spec(path)


def test_specification_does_not_read_external_observations(tmp_path):
    text = (
        MODEL
        + """[[data.series]]
name = "x"
calendar = {kind = "fixed", freq = "Y"}
file = "missing.csv"
[solver]
linear_solver = "dense"
"""
    )
    path = write_model(tmp_path, text)
    assert parse_model_spec(text) == read_model_spec(path)
    with pytest.raises(ModelValidationError, match=r"data.series\[0\].*missing.csv"):
        Model.from_file(path)


@pytest.mark.parametrize(
    "suffix, fragment",
    [
        ("[[parameters]]\nvalue = 1\n", "parameters[1]"),
        ("[solver]\nunknown = 1\n", "solver"),
        ("[solver]\nresidual_atol = -1\n", "solver"),
        ("[data]\nunknown = []\n", "data"),
        ('[[data.series]]\nname = "x"\nvalues = [1]\n', "calendar"),
        (
            '[[data.series]]\nname = "x"\ncalendar = {kind="fixed", freq=1}\nvalues=[1]\n',
            "start",
        ),
        (
            '[[data.series]]\nname = "x"\ncalendar = {kind="fixed", freq=1}\nstart="2024-P01"\n',
            "values or file",
        ),
        (
            '[[data.series]]\nname="x"\ncalendar={kind="fixed",freq=1}\nfile="x.csv"\ncsv={delimiter=".."}\n',
            "delimiter",
        ),
    ],
)
@pytest.mark.parametrize("reader", ["model", "file_spec", "text_spec"])
def test_known_sections_have_diagnostics_even_in_spec_only_reads(
    tmp_path, suffix, fragment, reader
):
    path = write_model(tmp_path, MODEL + suffix)
    with pytest.raises(ModelValidationError) as error:
        if reader == "model":
            Model.from_file(path)
        elif reader == "file_spec":
            read_model_spec(path)
        else:
            parse_model_spec(path.read_text(), source="example.toml")
    assert fragment in str(error.value)
    assert ("example.toml" if reader == "text_spec" else "model.toml") in str(
        error.value
    )


@pytest.mark.parametrize(
    "text, fragment",
    [
        ('equations=["y = 1"]', "name"),
        ('name="empty"', "equations"),
        (MODEL.replace('[[parameters]]\nname = "a"\n', ""), "a"),
        (MODEL.replace('[[variables]]\nname = "x"\nrole = "exo"\n', ""), "x"),
        (MODEL.replace('name = "x"\nrole = "exo"', 'role = "exo"'), "name"),
        ('name="bad"\nequation_files=["missing.eq"]', "missing.eq"),
    ],
)
def test_missing_declarations_are_errors_at_load_time(tmp_path, text, fragment):
    path = write_model(tmp_path, text)
    for reader in (Model.from_file, read_model_spec):
        with pytest.raises(ModelValidationError) as error:
            reader(path)
        assert str(path) in str(error.value) and fragment in str(error.value)


def test_loading_does_not_require_observations_or_calibrated_parameters(tmp_path):
    model = Model.from_file(write_model(tmp_path))
    assert not model.data and model.spec.parameters[0].value is None
    check = model.check_data(start=(2024, 1), end=(2024, 1), freq="Y")
    assert {issue.name for issue in check.issues} == {"a", "x"}
    with pytest.raises(ModelValidationError, match="missing values:.*'a'"):
        model.solve(start=(2024, 1), end=(2024, 1), freq="Y")
    with pytest.raises(ModelValidationError, match="x.*2024"):
        model.solve(start=(2024, 1), end=(2024, 1), freq="Y", parameters={"a": 1.0})
    result = model.solve(
        start=(2024, 1), end=(2024, 1), freq="Y", parameters={"a": 1.0}, data={"x": 3.0}
    )
    assert result.trajectory["y"][0] == pytest.approx(7.0)
    assert not model.data and model.spec.parameters[0].value is None


@pytest.mark.parametrize(
    "equation, data, name, period",
    [
        ("y = lag(y, 1) + x", {"x": 1.0}, "y", "2023"),
        ("y = lead(y, 1) + x", {"x": 1.0}, "y", "2025"),
        (
            "y = lag(y, 1) + x",
            {"x": 1.0, "y": Series([0], start=(2022, 1), freq="Y")},
            "y",
            "2024",
        ),
        (
            "y = x",
            {"x": Series([float("nan")], start=(2024, 1), freq="Y")},
            "x",
            "2024",
        ),
    ],
)
def test_missing_observations_and_boundaries_name_the_variable_and_period(
    tmp_path, equation, data, name, period
):
    text = (
        'name="dynamic"\nequations=['
        + repr(equation)
        + ']\n[[variables]]\nname="x"\nrole="exo"\n'
    )
    model = Model.from_file(write_model(tmp_path, text))
    with pytest.raises(
        (ModelValidationError, BoundaryError, MissingObservation)
    ) as error:
        model.solve(start=(2024, 1), end=(2024, 1), freq="Y", data=data)
    assert name in str(error.value) and period in str(error.value)


def test_estimation_reports_missing_selection_and_observed_response(tmp_path):
    model = Model.from_file(write_model(tmp_path))
    with pytest.raises(ModelValidationError, match="estimate="):
        model.fit(start=(2024, 1), end=(2026, 1), freq="Y")
    with pytest.raises(ModelValidationError, match="y.*2024"):
        model.fit(
            start=(2024, 1), end=(2026, 1), freq="Y", estimate=("a",), data={"x": 1.0}
        )


def test_shared_reader_keeps_path_confinement_and_cumulative_limits(tmp_path):
    folder = tmp_path / "inside"
    folder.mkdir()
    (tmp_path / "outside.eq").write_text("y = 14\n")
    path = folder / "model.toml"
    path.write_text('name="outside"\nequation_files=["../outside.eq"]\n')
    with pytest.raises(ModelValidationError, match="escapes"):
        read_model_spec(path)
    assert (
        read_model_spec(path, allow_external_paths=True)
        == Model.from_file(path, allow_external_paths=True).spec
    )
    text = path.read_text()
    with pytest.raises(ResourceLimitError):
        parse_model_spec(
            text,
            base_path=folder,
            allow_external_paths=True,
            limits=ExpressionLimits(document_bytes=len(text.encode()) + 1),
        )
