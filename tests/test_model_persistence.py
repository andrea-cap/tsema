"""Original model/CSV persistence contracts; no external models or observations."""

import shutil
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tsema import (
    Branch,
    Calendar,
    Constant,
    Dataset,
    Equation,
    ErrorSpec,
    ExpressionLimits,
    LinearRestriction,
    Model,
    ModelSpec,
    ModelSyntaxError,
    ModelValidationError,
    Parameter,
    PathConstraint,
    PeriodIndex,
    RegressionSpec,
    ResourceLimitError,
    Series,
    SolverOptions,
    Variable,
    evaluate,
    fit,
    format_expression,
    parse_equations,
    parse_expression,
    prepare,
    read_csv,
    read_model_spec,
    solve,
    write_csv,
)
from tsema.persistence._model_codec import spec_record

pytestmark = pytest.mark.requirement("PM-013", "PM-015", "PM-016", "PM-017")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/models"
MINIMAL = """name = "original-linear"
equations = ["y = 2.0 + 3.0 * x"]
[[variables]]
name = "y"
role = "endo"
[[variables]]
name = "x"
role = "exo"
"""


def assert_semantic_equal(actual, expected):
    assert spec_record(actual.spec) == spec_record(expected.spec)
    assert actual.solver == expected.solver
    assert actual.metadata == expected.metadata
    assert actual.data.metadata == expected.data.metadata
    assert list(actual.data) == list(expected.data)
    for name in expected.data:
        assert actual.data[name].index == expected.data[name].index
        assert actual.data[name].metadata == expected.data[name].metadata
        np.testing.assert_equal(actual.data[name].values, expected.data[name].values)


def response(model):
    problem = prepare(
        model.spec, model.data, index=PeriodIndex(Calendar.fixed(4), (2020, 1), 4)
    )
    return solve(problem, solver=model.solver).trajectory["out"].values


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_examples_round_trip_preserves_analytical_response(tmp_path, layout):
    source = Model.from_file(EXAMPLES / "single.toml")
    separate = Model.from_file(EXAMPLES / "split/model.toml")
    # The teaching examples supply only history, never placeholder simulated outputs.
    assert source.data["out"].start == source.data["out"].end == (2019, 4)
    assert source.data["driver"].start == (2020, 1)
    assert source.data["driver"].end == (2020, 4)
    assert_semantic_equal(separate, source)
    np.testing.assert_allclose(response(source), [4, 6, 8, 10], atol=1e-9)
    np.testing.assert_allclose(response(separate), [4, 6, 8, 10], atol=1e-9)
    path = tmp_path / "saved.toml"
    source.to_file(path, layout=layout)
    if layout == "inline":
        assert "2019-P04" in path.read_text()
    assert not list(tmp_path.rglob("*.json"))
    restored = Model.from_file(path)
    assert_semantic_equal(restored, source)
    np.testing.assert_allclose(
        response(restored), response(source), rtol=1e-10, atol=1e-10
    )
    with pytest.raises(FileExistsError):
        source.to_file(path, layout=layout)
    source.to_file(path, layout=layout, overwrite=True)
    assert_semantic_equal(Model.from_file(path), source)


def test_relative_references_survive_relocation_and_other_working_directory(
    tmp_path, monkeypatch
):
    folder = tmp_path / "moved"
    shutil.copytree(EXAMPLES / "split", folder)
    monkeypatch.chdir(tmp_path.parent)
    model = Model.from_file(folder / "model.toml")
    np.testing.assert_allclose(response(model), [4, 6, 8, 10], atol=1e-9)


def test_loading_never_estimates_or_solves(tmp_path, monkeypatch):
    import tsema.estimation
    import tsema.simulation

    def forbidden(*args, **kwargs):
        raise AssertionError("loading called a numerical service")

    monkeypatch.setattr(tsema.estimation, "fit", forbidden)
    monkeypatch.setattr(tsema.simulation, "solve", forbidden)
    Model.from_file(EXAMPLES / "split/model.toml")


def test_specification_and_application_loaders_share_inline_equations(tmp_path):
    path = tmp_path / "model.toml"
    path.write_text(MINIMAL)
    spec = read_model_spec(path)
    assert Model.from_file(path).spec == spec
    Model(spec).to_file(tmp_path / "saved.toml")
    assert_semantic_equal(Model.from_file(tmp_path / "saved.toml"), Model(spec))


@pytest.mark.parametrize(
    "text",
    [
        "-x**2 + 1",
        "(x**2)**3",
        "x**(y**2)",
        "x - (y - 3)",
        "x / (y / 3)",
        "x * (y / 3)",
        "not (x > 1 and y < 3)",
        "lag(x, 2) + lead(y, 1)",
        "window_mean(x, -2, 0)",
        "poly_lag(x, 3, p0, p1)",
        "-(x + y)",
        "x**(-2)",
    ],
)
def test_expression_printer_preserves_semantics(text):
    expression = parse_expression(text)
    restored = parse_expression(format_expression(expression))
    values = {"x": 1.7, "y": 2.2, "p0": 0.3, "p1": 0.2}
    assert evaluate(expression, values) == pytest.approx(evaluate(restored, values))


def test_direct_negative_constant_round_trip(tmp_path):
    spec = ModelSpec((Variable("y", "endo"),), (Equation("y", Constant(-3.0)),))
    Model(spec).to_file(tmp_path / "negative.toml")
    restored = Model.from_file(tmp_path / "negative.toml")
    assert evaluate(restored.spec.equations[0].expression, {}) == -3.0


def test_all_existing_model_families_and_metadata_survive(tmp_path):
    expr = parse_expression
    spec = ModelSpec(
        variables=(
            Variable("y", "endo"),
            Variable("z", "endo"),
            Variable("x", "exo", unit="original", scale=10, domain=(0, 20)),
        ),
        equations=(
            Equation(
                "y",
                branches=(
                    Branch(expr("x > 0"), expr("a + b*x")),
                    Branch(expr("x <= 0"), expr("a")),
                ),
                fallback="observed",
            ),
            Equation("z", expr("y + 1"), transform="percent_change"),
        ),
        parameters=(Parameter("a", 0.2, (0, 1)), Parameter("b", 0.8, (0, 1))),
        restrictions=(LinearRestriction("total", {"a": 1, "b": 1}, 1),),
        regressions=(
            RegressionSpec(
                "y",
                ("a", "b"),
                method="iv",
                instruments=(expr("x"),),
                restrictions=("total",),
                sample_start="2010-P01",
                sample_end="2020-P04",
                error=ErrorSpec(
                    order=1,
                    max_iterations=37,
                    atol=1e-8,
                    rtol=1e-7,
                    stationarity_margin=0.002,
                ),
                conditional_sample=expr("x > 0"),
            ),
        ),
        path_constraints=(
            PathConstraint("cap", expr("y-30"), "le", scale=30, scope="trajectory"),
        ),
    )
    data = Dataset(
        {
            "x": Series(
                [1, np.nan, 3],
                index=PeriodIndex(Calendar.daily(), (2019, 365), 3),
                metadata={"optional": None},
            ),
            "unused": Series.empty(calendar=Calendar.weekly(), origin=(2021, 3)),
        },
        metadata={"source": "authored", "nullable": None},
    )
    model = Model(
        spec,
        data,
        SolverOptions(equation_scales={"y": 2}),
        metadata={"author": "original", "null": None},
    )
    for layout in ("inline", "split"):
        path = tmp_path / f"{layout}.toml"
        model.to_file(path, layout=layout)
        assert_semantic_equal(Model.from_file(path), model)
    assert not list(tmp_path.rglob("*.json"))


def test_estimation_is_numerically_unchanged_by_round_trip(tmp_path):
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a + b*x")),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(RegressionSpec("y", ("a", "b")),),
    )
    index = PeriodIndex(Calendar.fixed(1), (2010, 1), 6)
    data = Dataset(
        {
            "x": Series([-2, -1, 0, 1, 2, 3], index=index),
            "y": Series([-4, -1, 2, 5, 8, 11], index=index),
        }
    )
    model = Model(spec, data)
    before = fit(model.spec, model.data, index=index)
    model.to_file(tmp_path / "fit.toml", layout="split")
    restored = Model.from_file(tmp_path / "fit.toml")
    after = fit(restored.spec, restored.data, index=index)
    assert before.parameters == pytest.approx({"a": 2, "b": 3})
    assert after.parameters == pytest.approx(before.parameters)
    np.testing.assert_allclose(
        after.equations["y"].residuals, before.equations["y"].residuals, atol=1e-12
    )


def test_mixed_equation_layout_preserves_writer_order(tmp_path):
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("z", "endo")),
        (
            Equation("y", parse_expression("1"), transform="log"),
            Equation("z", parse_expression("y+2")),
        ),
    )
    Model(spec).to_file(tmp_path / "mixed.toml", layout="split")
    loaded = Model.from_file(tmp_path / "mixed.toml")
    assert [e.output for e in loaded.spec.equations] == ["y", "z"]
    assert_semantic_equal(loaded, Model(spec))


def test_equation_statement_envelope_uses_existing_parser():
    equations = parse_equations(
        "# comment\ny = (\n x + 2 # rhs comment\n)\nz = y*3\n", source="original.eq"
    )
    assert [e.output for e in equations] == ["y", "z"]
    assert evaluate(equations[0].expression, {"x": 4}) == 6
    with pytest.raises(ModelSyntaxError, match="original.eq:1"):
        parse_equations("y = x + @", source="original.eq")
    with pytest.raises(ModelSyntaxError, match="unclosed"):
        parse_equations("y = (x+1")


@pytest.mark.parametrize(
    "old,new",
    [
        ("y = 2.0 + 3.0 * x", "y = undeclared + 2"),
        ("y = 2.0 + 3.0 * x", "y = x.__class__"),
        ("y = 2.0 + 3.0 * x", "y = import(x)"),
        ('name = "original-linear"', 'name = "original-linear"\nunknown = 4'),
    ],
)
def test_invalid_documents_have_source_diagnostics(tmp_path, old, new):
    path = tmp_path / "invalid.toml"
    path.write_text(MINIMAL.replace(old, new))
    with pytest.raises(ModelValidationError, match="invalid.toml"):
        Model.from_file(path)


def test_unknown_solver_and_invalid_scale_are_rejected(tmp_path):
    path = tmp_path / "solver.toml"
    for solver in (
        "[solver]\nmax_iteration=10",
        '[solver]\nmethod="exec"',
        "[solver.equation_scales]\nunknown=2",
    ):
        path.write_text(MINIMAL + "\n" + solver)
        with pytest.raises(ModelValidationError):
            Model.from_file(path)


def test_external_path_requires_explicit_opt_in(tmp_path):
    folder = tmp_path / "child"
    folder.mkdir()
    (tmp_path / "outside.eq").write_text("y = 2+3*x\n")
    path = folder / "model.toml"
    path.write_text(
        MINIMAL.replace(
            'equations = ["y = 2.0 + 3.0 * x"]', 'equation_files = ["../outside.eq"]'
        )
    )
    with pytest.raises(ModelValidationError, match="escapes"):
        Model.from_file(path)
    assert Model.from_file(path, allow_external_paths=True).spec.endogenous == ("y",)


def test_missing_file_and_duplicate_writers_have_diagnostics(tmp_path):
    path = tmp_path / "broken.toml"
    path.write_text(
        MINIMAL.replace(
            'equations = ["y = 2.0 + 3.0 * x"]', 'equation_files = ["missing.eq"]'
        )
    )
    with pytest.raises(ModelValidationError, match="missing.eq"):
        Model.from_file(path)
    (tmp_path / "missing.eq").write_text("y=1\ny=2\n")
    with pytest.raises(ModelValidationError, match="writer"):
        Model.from_file(path)


def test_cumulative_input_budget_counts_equation_files(tmp_path):
    path = tmp_path / "bounded.toml"
    text = MINIMAL.replace(
        'equations = ["y = 2.0 + 3.0 * x"]', 'equation_files = ["system.eq"]'
    )
    path.write_text(text)
    equation = "# original filler\n" * 50 + "y = 2 + 3*x\n"
    (tmp_path / "system.eq").write_text(equation)
    cap = ExpressionLimits(
        document_bytes=len(text.encode()) + len(equation.encode()) - 1
    )
    with pytest.raises(ResourceLimitError, match="budget"):
        Model.from_file(path, limits=cap)


def test_existing_referenced_output_is_preflighted_before_main_write(tmp_path):
    source = Model.from_file(EXAMPLES / "single.toml")
    equation = tmp_path / "saved.eq"
    equation.write_text("sentinel\n")
    with pytest.raises(FileExistsError):
        source.to_file(tmp_path / "saved.toml", layout="split")
    assert not (tmp_path / "saved.toml").exists()
    assert equation.read_text() == "sentinel\n"


def test_standalone_csv_custom_format_and_missing_policy(tmp_path):
    calendar = Calendar.fixed(4)
    series = Series([1.25, np.nan, 3.5], index=PeriodIndex(calendar, (2020, 1), 3))
    path = tmp_path / "plain.csv"
    write_csv(
        Dataset({"x": series}),
        path,
        delimiter=";",
        decimal_separator=",",
        missing="MISSING",
    )
    assert not Path(str(path) + ".json").exists()
    restored = read_csv(
        path,
        delimiter=";",
        decimal_separator=",",
        missing_values=["MISSING"],
    )
    np.testing.assert_equal(restored["x"].values, series.values)
    with pytest.raises(FileExistsError):
        write_csv(Dataset({"x": series}), path)


def test_csv_period_column_mapping_and_explicit_gap_fill(tmp_path):
    path = tmp_path / "external.csv"
    path.write_text("year;Q;observed\n2020;1;1,5\n2020;3;3,5\n")
    options = dict(
        delimiter=";",
        decimal_separator=",",
        columns={"x": "observed"},
    )
    with pytest.raises(ModelValidationError, match="contiguous"):
        read_csv(path, **options)
    actual = read_csv(path, **options, gaps="fill")
    np.testing.assert_equal(actual["x"].values, [1.5, np.nan, 3.5])
    with pytest.raises(ResourceLimitError):
        read_csv(path, **options, gaps="fill", max_periods=2)


@pytest.mark.parametrize(
    "rows",
    [
        "2020,1,1\n2020,1,2",
        "2020,2,2\n2020,1,1",
        "2020,1,garbage",
        "2020,1,inf",
        "2020,1,nan",
        "2020,1,1,2",
    ],
)
def test_invalid_csv_rows_are_diagnostic(tmp_path, rows):
    path = tmp_path / "bad.csv"
    path.write_text("year,Q,x\n" + rows + "\n")
    with pytest.raises(ModelValidationError, match="bad.csv"):
        read_csv(path)


def test_serialized_model_and_configured_limits_are_explicit(tmp_path):
    source = Model.from_file(EXAMPLES / "single.toml")
    path = source.to_file(tmp_path / "config.toml")
    doc = tomllib.loads(path.read_text())
    assert doc["name"] == source.spec.name
    assert doc["solver"]["residual_atol"] == source.solver.residual_atol
    assert doc["limits"]["nodes"] == source.spec.limits.nodes
    with pytest.raises(ResourceLimitError):
        replace(
            source,
            spec=replace(source.spec, limits=ExpressionLimits(document_bytes=30)),
        ).to_file(tmp_path / "small.toml")
    assert not (tmp_path / "small.toml").exists()


def test_shared_csv_ignores_unselected_text_columns_and_parses_once(
    tmp_path, monkeypatch
):
    import tsema.persistence.models as adapter

    source = tmp_path / "shared.csv"
    source.write_text(
        "year,Q,first,year,Q,second,year,Q,note\n2020,1,1,2020,1,2,2020,1,original text\n"
    )
    path = tmp_path / "model.toml"
    path.write_text(
        MINIMAL
        + """
[[data.series]]
name = "x"
column = "first"
file = "shared.csv"
calendar = {kind="fixed", freq =4}
[[data.series]]
name = "y"
column = "second"
file = "shared.csv"
calendar = {kind="fixed", freq =4}
"""
    )
    calls = []
    original = adapter.csv_from_text

    def counted(*args, **kwargs):
        calls.append(kwargs["columns"])
        return original(*args, **kwargs)

    monkeypatch.setattr(adapter, "csv_from_text", counted)
    actual = Model.from_file(path)
    assert len(calls) == 1
    np.testing.assert_equal(actual.data["x"].values, [1])
    np.testing.assert_equal(actual.data["y"].values, [2])


def test_failed_multifile_publication_rolls_back_created_files(tmp_path, monkeypatch):
    import tsema.persistence.models as adapter

    source = Model.from_file(EXAMPLES / "single.toml")
    original = adapter.os.link
    count = 0

    def failing_link(source, target):
        nonlocal count
        count += 1
        if count == 3:
            raise OSError("manufactured publication failure")
        original(source, target)

    monkeypatch.setattr(adapter.os, "link", failing_link)
    with pytest.raises(OSError, match="manufactured"):
        source.to_file(tmp_path / "rollback.toml", layout="split")
    assert not (tmp_path / "rollback.toml").exists()
    assert not (tmp_path / "rollback.eq").exists()
    assert not (tmp_path / "rollback.data").exists()


def test_symlinked_external_input_requires_opt_in(tmp_path):
    inside = tmp_path / "inside"
    inside.mkdir()
    (tmp_path / "outside.eq").write_text("y=2+3*x\n")
    (inside / "linked.eq").symlink_to(tmp_path / "outside.eq")
    path = inside / "model.toml"
    path.write_text(
        MINIMAL.replace(
            'equations = ["y = 2.0 + 3.0 * x"]', 'equation_files = ["linked.eq"]'
        )
    )
    with pytest.raises(ModelValidationError, match="escapes"):
        Model.from_file(path)


def test_metadata_control_characters_unicode_and_nulls_survive(tmp_path):
    original = Model.from_file(EXAMPLES / "single.toml")
    model = replace(
        original, metadata={"description": "text\x7f\n\t🌱", "absent": None}
    )
    model.to_file(tmp_path / "metadata.toml")
    assert Model.from_file(tmp_path / "metadata.toml").metadata == model.metadata


def test_invalid_data_descriptor_does_not_silently_coerce_values(tmp_path):
    path = tmp_path / "values.toml"
    path.write_text(
        MINIMAL
        + """
[[data.series]]
name = "x"
calendar = {kind="fixed", freq =4}
start = "2020-P01"
values = [true]
"""
    )
    with pytest.raises(ModelValidationError, match=r"data.series\[0\]"):
        Model.from_file(path)


def test_standalone_csv_empty_series_needs_origin(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("year,Q,x\n")
    with pytest.raises(ModelValidationError, match="origin"):
        read_csv(path)
    path.write_text("year,D,x\n2019,366,EMPTY\n")
    actual = read_csv(path)
    assert actual["x"].index.first.label == (2019, 366)
    assert len(actual["x"]) == 0


def test_csv_preserves_non_civil_annual_slots(tmp_path):
    data = Dataset({"x": Series([1], start=(2019, 366), freq="D")})
    path = write_csv(data, tmp_path / "annual-slots.csv")
    assert read_csv(path)["x"].index == data["x"].index


def test_toml_boolean_is_not_a_numeric_solver_policy(tmp_path):
    path = tmp_path / "solver-boolean.toml"
    path.write_text(MINIMAL + "\n[solver]\nrelaxation = true\n")
    with pytest.raises(ModelValidationError, match="relaxation"):
        Model.from_file(path)


def test_direct_restriction_rows_do_not_need_expression_expansion(tmp_path):
    model = Model.from_file(EXAMPLES / "single.toml")
    spec = replace(
        model.spec,
        restrictions=(LinearRestriction("sum", {"a": 0.5, "persistence": 1}, 1),),
    )
    path = tmp_path / "rows.toml"
    replace(model, spec=spec).to_file(path)
    document = tomllib.loads(path.read_text())
    assert document["restrictions"][0]["coefficients"] == {
        "a": 0.5,
        "persistence": 1,
    }
    assert "expression" not in document["restrictions"][0]
    assert Model.from_file(path).spec.restrictions == spec.restrictions


def test_failed_overwrite_restores_every_previous_file(tmp_path, monkeypatch):
    import tsema.persistence.models as adapter

    original_model = Model.from_file(EXAMPLES / "single.toml")
    path = tmp_path / "model.toml"
    original_model.to_file(path, layout="split")
    previous = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    changed = replace(original_model, metadata={"revision": "manufactured replacement"})
    original_replace = adapter.os.replace
    calls = 0

    def fail_once(source, destination):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("manufactured overwrite failure")
        original_replace(source, destination)

    monkeypatch.setattr(adapter.os, "replace", fail_once)
    with pytest.raises(OSError, match="manufactured overwrite"):
        changed.to_file(path, layout="split", overwrite=True)
    actual = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    assert actual == previous
    assert_semantic_equal(Model.from_file(path), original_model)


def test_split_save_refuses_a_symlinked_data_directory(tmp_path):
    inside = tmp_path / "inside"
    outside = tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()
    (inside / "model.data").symlink_to(outside, target_is_directory=True)
    model = Model.from_file(EXAMPLES / "single.toml")
    with pytest.raises(ValueError, match="unsafe output"):
        model.to_file(inside / "model.toml", layout="split")
    assert list(outside.iterdir()) == []
    assert not (inside / "model.toml").exists()
    assert not (inside / "model.eq").exists()


def test_same_empty_csv_preserves_distinct_series_origins(tmp_path):
    (tmp_path / "empty.csv").write_text(
        "year,Q,a,year,Q,b\n2019,4,EMPTY,2021,2,EMPTY\n"
    )
    path = tmp_path / "model.toml"
    path.write_text(
        MINIMAL
        + """
[[data.series]]
name = "x"
file = "empty.csv"
column = "a"
calendar = {kind="fixed", freq =4}
start = "2019-P04"
length = 0
[[data.series]]
name = "y"
file = "empty.csv"
column = "b"
calendar = {kind="fixed", freq =4}
start = "2021-P02"
length = 0
"""
    )
    loaded = Model.from_file(path)
    assert loaded.data["x"].index.first.label == (2019, 4)
    assert loaded.data["y"].index.first.label == (2021, 2)
    assert len(loaded.data["x"]) == len(loaded.data["y"]) == 0


@pytest.mark.parametrize("contents", [b"year,Q,x\n\xff,1\n", b"\xff"])
def test_csv_rejects_non_utf8_text_with_source_diagnostic(tmp_path, contents):
    path = tmp_path / "encoding.csv"
    path.write_bytes(contents)
    with pytest.raises(ModelValidationError, match="encoding.csv.*UTF-8"):
        read_csv(path)


def test_csv_coordinates_must_identify_distinct_periods(tmp_path):
    path = tmp_path / "duplicate-quarter.csv"
    path.write_text("year,Q,x\n2020,1,1\n2020,1,2\n")
    with pytest.raises(ModelValidationError, match="row 3.*unique"):
        read_csv(path)


@pytest.mark.parametrize("columns", [None, {}])
def test_period_only_csv_cannot_silently_discard_observations(tmp_path, columns):
    path = tmp_path / "period-only.csv"
    path.write_text("year,Q\n2020,1\n")
    with pytest.raises(ModelValidationError, match="triplets"):
        read_csv(path, columns=columns)


@pytest.mark.parametrize("names", [("b", "a"), ("a", "b", "unused")])
def test_explicit_parameter_order_and_unused_regression_names_survive(tmp_path, names):
    # Explicit declarations can predate the shorthand and have a different order.
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a + b*x")),),
        parameters=tuple(Parameter(n) for n in names),
        regressions=(RegressionSpec("y", tuple(sorted(names))),),
    )
    path = tmp_path / "explicit.toml"
    Model(spec).to_file(path)
    restored = Model.from_file(path).spec
    assert restored.parameters == spec.parameters
    assert restored.regressions == spec.regressions


@pytest.mark.parametrize("layout", ["inline", "split"])
@pytest.mark.parametrize("use_regressions", [False, True])
def test_shared_parameters_compact_only_reconstructible_suffix(
    tmp_path, layout, use_regressions
):
    groups = {"y": ("a", "b"), "z": ("c", "b")}
    model = Model.from_equations(
        "y = a + b*x\nz = c + b*x",
        inputs="x",
        parameters={"c": None, "a": {"value": 1.0, "bounds": (0, 2)}},
        estimate=groups,
    )
    if use_regressions:
        model = Model(
            replace(
                model.spec,
                default_estimate=(),
                regressions=tuple(RegressionSpec(k, v) for k, v in groups.items()),
            )
        )
    path = tmp_path / "shared.toml"
    model.to_file(path, layout=layout)
    assert tomllib.loads(path.read_text())["parameters"] == [
        {"name": "c"},
        {"name": "a", "value": 1.0, "bounds": [0.0, 2.0]},
    ]
    restored = Model.from_file(path)
    assert restored.spec.parameters == model.spec.parameters
    assert restored.spec.default_estimate == model.spec.default_estimate
    assert restored.spec.regressions == model.spec.regressions


def test_unused_shared_name_must_remain_explicit_in_every_regression(tmp_path):
    spec = ModelSpec(
        (Variable("y", "endo"), Variable("z", "endo")),
        parse_equations("y = a + b\nz = c"),
        parameters=(Parameter("a"), Parameter("b"), Parameter("c")),
        regressions=(RegressionSpec("y", ("a", "b")), RegressionSpec("z", ("b", "c"))),
    )
    path = tmp_path / "explicit.toml"
    Model(spec).to_file(path)
    assert tomllib.loads(path.read_text())["parameters"] == [
        {"name": "a"},
        {"name": "b"},
    ]
    assert Model.from_file(path).spec.parameters == spec.parameters
