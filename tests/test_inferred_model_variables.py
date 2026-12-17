"""Compact model declarations keep explicit input roles and canonical semantics."""

import json
import tomllib

import numpy as np
import pytest

from tsema import Model, ModelValidationError, parse_model_spec
from tsema.persistence._model_codec import spec_record

pytestmark = pytest.mark.requirement("PM-003", "PM-013", "PM-015", "PM-032")

EQUATIONS = "y = a * z + x\nz = 2 * x\n"
INPUT = '[[variables]]\nname = "x"\nrole = "exo"\n'
PARAMETER = '[[parameters]]\nname = "a"\nvalue = 0.5\n'


def write_model(folder, mode, variables=INPUT, parameters=PARAMETER):
    text = 'name = "compact"\n'
    if mode == "inline":
        text += f"equations = {json.dumps(EQUATIONS.splitlines())}\n"
    elif mode == "external":
        text += 'equation_files = ["system.eq"]\n'
        (folder / "system.eq").write_text(EQUATIONS)
    text += variables + parameters
    if mode == "structured":
        text += """[[equations]]
output = "y"
expression = "a * z + x"
[[equations]]
output = "z"
expression = "2 * x"
"""
    path = folder / "model.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize("mode", ["structured", "inline", "external"])
@pytest.mark.parametrize("layout", ["inline", "split"])
def test_compact_models_match_explicit_models_and_round_trip(
    tmp_path,
    mode,
    layout,
):
    path = write_model(tmp_path, mode)
    model = Model.from_file(path)
    assert [(v.name, v.role) for v in model.spec.variables] == [
        ("x", "exo"),
        ("y", "endo"),
        ("z", "endo"),
    ]
    explicit = (
        INPUT
        + """[[variables]]
name = "y"
role = "endo"
[[variables]]
name = "z"
role = "endo"
"""
    )
    reference = Model.from_file(write_model(tmp_path, mode, variables=explicit))
    assert spec_record(reference.spec) == spec_record(model.spec)
    options = dict(start=(2024, 1), end=(2024, 2), freq="Q", data={"x": 3.0})
    result = model.solve(**options)
    for name in ("y", "z"):
        np.testing.assert_allclose(result.trajectory[name].values, [6, 6], atol=1e-9)
        np.testing.assert_array_equal(
            result.trajectory[name].values,
            reference.solve(**options).trajectory[name].values,
        )
    destination = tmp_path / "saved.toml"
    model.to_file(destination, layout=layout)
    restored = Model.from_file(destination)
    assert spec_record(restored.spec) == spec_record(model.spec)
    np.testing.assert_array_equal(
        restored.solve(**options).trajectory["y"].values, result.trajectory["y"].values
    )
    assert tomllib.loads(destination.read_text())["name"] == "compact"


def test_application_loads_external_equations_data_and_solver(tmp_path):
    path = write_model(tmp_path, "external")
    path.write_text(
        path.read_text()
        + """[solver]
linear_solver = "dense"
[[data.series]]
name = "x"
calendar = {kind = "fixed", freq = 1}
start = "2024-P01"
values = [3.0, 4.0]
"""
    )
    model = Model.from_file(path)
    assert model.solver.linear_solver == "dense"
    result = model.solve(start=(2024, 1), end=(2025, 1))
    np.testing.assert_allclose(result.trajectory["y"].values, [6, 8], atol=1e-9)


def test_all_model_readers_share_the_same_mathematical_declarations(tmp_path):
    from tsema import read_model_spec

    path = write_model(tmp_path, "external")
    path.write_text(path.read_text() + '\n[solver]\nlinear_solver = "dense"\n')
    spec = read_model_spec(path)
    assert spec == parse_model_spec(path.read_text(), base_path=tmp_path)
    assert spec == Model.from_file(path).spec


def test_constant_equation_needs_no_variables_or_parameters(tmp_path):
    path = tmp_path / "constant.toml"
    text = 'name = "constant"\nequations = ["y = 14"]\n'
    path.write_text(text)
    model = Model.from_file(path)
    assert model.spec.endogenous == ("y",)
    assert model.spec == parse_model_spec(text)
    result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y")
    assert result.trajectory["y"][0] == pytest.approx(14, abs=1e-9)


def test_optional_endogenous_properties_keep_declared_order_and_bounds(tmp_path):
    path = write_model(
        tmp_path,
        "external",
        variables="""[[variables]]
name = "y"
unit = "index"
scale = 10.0
domain = [0.0, 100.0]
"""
        + INPUT,
    )
    model = Model.from_file(path)
    assert [v.name for v in model.spec.variables] == ["y", "x", "z"]
    output = model.spec.variables[0]
    assert (output.role, output.unit, output.scale, output.domain) == (
        "endo",
        "index",
        10.0,
        (0.0, 100.0),
    )


def test_equation_order_controls_inferred_output_order(tmp_path):
    path = write_model(tmp_path, "external")
    path.write_text(
        path.read_text().replace(
            'equation_files = ["system.eq"]',
            'equation_files = ["system.eq"]\nequation_order = ["z", "y"]',
        )
    )
    assert [v.name for v in Model.from_file(path).spec.variables] == ["x", "z", "y"]


@pytest.mark.parametrize(
    "variables, parameters, message",
    [
        ("", PARAMETER, "undefined symbol"),
        ('[[variables]]\nname = "x"\n', PARAMETER, "explicit role"),
        (INPUT, "", "undefined symbol"),
        (
            INPUT + '[[variables]]\nname = "y"\nrole = "exo"\n',
            PARAMETER,
            "cannot have role exo",
        ),
        (
            INPUT + '[[variables]]\nname = "q"\nrole = "endo"\n',
            PARAMETER,
            "exactly one equation",
        ),
        (
            INPUT + '[[variables]]\nname = "y"\n[[variables]]\nname = "y"\n',
            PARAMETER,
            "collide",
        ),
        (INPUT, PARAMETER + '[[parameters]]\nname = "y"\nvalue = 1.0\n', "collide"),
        (
            INPUT + '[[variables]]\nname = "y"\nunit = "index"\nunitt = "typo"\n',
            PARAMETER,
            "unknown keys",
        ),
    ],
)
def test_inference_never_hides_invalid_or_conflicting_declarations(
    tmp_path,
    variables,
    parameters,
    message,
):
    path = write_model(tmp_path, "external", variables, parameters)
    with pytest.raises(ModelValidationError, match=message) as error:
        Model.from_file(path)
    assert str(path) in str(error.value)


def test_data_does_not_implicitly_declare_input_variables(tmp_path):
    path = write_model(tmp_path, "inline", variables="")
    path.write_text(
        path.read_text()
        + """[[data.series]]
name = "x"
calendar = {kind = "fixed", freq = 1}
start = "2024-P01"
values = [3.0]
"""
    )
    with pytest.raises(ModelValidationError, match="undefined symbol"):
        Model.from_file(path)


def test_branch_outputs_also_declare_endogenous_variables(tmp_path):
    path = tmp_path / "branch.toml"
    path.write_text("""name = "branch"
[[variables]]
name = "x"
role = "exo"
[[equations]]
output = "y"
[[equations.branches]]
when = "x >= 0"
expression = "2*x"
[[equations.branches]]
when = "x < 0"
expression = "-x"
""")
    model = Model.from_file(path)
    result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y", data={"x": -3.0})
    assert result.trajectory["y"][0] == pytest.approx(3, abs=1e-9)
