"""Equation-text construction preserves canonical validation and numerical behavior."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Dataset,
    Equation,
    ExpressionLimits,
    Model,
    ModelSpec,
    ModelSyntaxError,
    ModelValidationError,
    Parameter,
    ResourceLimitError,
    Series,
    Variable,
    parse_expression,
)
from tsema.persistence._model_codec import spec_record

pytestmark = pytest.mark.requirement("PM-003", "PM-014", "PM-032")


def test_equation_text_matches_canonical_dynamic_model_and_preserves_inputs():
    data = Dataset(
        {
            "y": Series([2.0], start=(2023, 4), freq="Q"),
            "x": Series([3.0, 4.0, 5.0], start=(2024, 1), freq="Q"),
        }
    )
    parameters = {"a": 0.5}
    inputs = ["x"]
    model = Model.from_equations(
        "# An original dynamic equation\ny = (a * lag(y, 1)\n + x)",
        inputs=inputs,
        parameters=parameters,
        data=data,
        name="dynamic",
    )
    explicit = Model(
        ModelSpec(
            variables=(Variable("y", "endo"), Variable("x", "exo")),
            equations=(Equation("y", parse_expression("a * lag(y, 1) + x")),),
            parameters=(Parameter("a", 0.5),),
            name="dynamic",
        ),
        data,
    )
    assert model.spec == explicit.spec
    parameters["a"] = 99
    inputs.append("unused")
    result = model.solve(start=(2024, 1), end=(2024, 3))
    reference = explicit.solve(start=(2024, 1), end=(2024, 3))
    np.testing.assert_allclose(
        result.trajectory["y"].values, [4.0, 6.0, 8.0], atol=1e-9
    )
    np.testing.assert_array_equal(
        result.trajectory["y"].values, reference.trajectory["y"].values
    )
    assert model.data is data
    assert model.data["y"][0] == 2.0


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_simultaneous_equations_and_unbound_parameters_survive_round_trip(
    tmp_path, layout
):
    model = Model.from_equations(
        "consumption = propensity*income\nincome = consumption + spending",
        inputs=("spending",),
        parameters={"propensity": None},
    )
    options = dict(start=(2024, 1), end=(2024, 1), freq="Y", data={"spending": 20.0})
    with pytest.raises(ModelValidationError):
        model.solve(**options)
    result = model.solve(**options, parameters={"propensity": 0.8})
    assert result.trajectory["income"][0] == pytest.approx(100, abs=1e-8)
    assert result.trajectory["consumption"][0] == pytest.approx(80, abs=1e-8)
    assert model.spec.parameters[0].value is None
    path = tmp_path / "model.toml"
    model.to_file(path, layout=layout)
    restored = Model.from_file(path)
    assert spec_record(restored.spec) == spec_record(model.spec)
    np.testing.assert_allclose(
        restored.solve(**options, parameters={"propensity": 0.8})
        .trajectory["income"]
        .values,
        result.trajectory["income"].values,
        atol=1e-9,
    )


def test_constant_model_needs_no_inputs_and_retains_default_solver_options():
    model = Model.from_equations("y = 14")
    result = model.solve(start=(2024, 1), end=(2024, 2), freq="Q")
    np.testing.assert_allclose(result.trajectory["y"].values, [14, 14], atol=1e-9)
    assert model.solver == Model(model.spec).solver


@pytest.mark.parametrize(
    "equations, options",
    [
        ("y = misspelled", {}),
        ("y = x", {"inputs": ("x", "x")}),
        ("y = x", {"inputs": ("y", "x")}),
        ("y = x", {"inputs": ("x",), "parameters": {"x": 1}}),
        ("y = 1\ny = 2", {}),
        ("", {}),
        ("y = x", {"inputs": {"x"}}),
        ("y = x", {"inputs": (3,)}),
        ("y = a", {"parameters": [("a", 1)]}),
        ("y = a", {"parameters": {"a": float("inf")}}),
        ("y = 1", {"limits": False}),
        ("y = 1", {"data": {}}),
    ],
)
def test_invalid_or_ambiguous_declarations_are_rejected(equations, options):
    with pytest.raises(ModelValidationError):
        Model.from_equations(equations, **options)


def test_syntax_errors_identify_the_model_and_never_execute_python(tmp_path):
    marker = tmp_path / "executed"
    with pytest.raises(ModelSyntaxError, match="unsafe:1:y"):
        Model.from_equations(f'y = open("{marker}", "w")', name="unsafe")
    assert not marker.exists()


@pytest.mark.parametrize(
    "equations, options, limits",
    [
        ("y = 12345", {}, ExpressionLimits(document_bytes=8)),
        ("y = lag(x, 2)", {"inputs": ("x",)}, ExpressionLimits(offset=1)),
    ],
)
def test_text_constructor_respects_shared_resource_limits(equations, options, limits):
    with pytest.raises(ResourceLimitError):
        Model.from_equations(equations, limits=limits, **options)


def test_custom_limits_and_subclass_are_preserved():
    class CustomModel(Model):
        pass

    limits = replace(ExpressionLimits(), offset=2)
    model = CustomModel.from_equations("y = 2", limits=limits)
    assert isinstance(model, CustomModel)
    assert model.spec.limits is limits
