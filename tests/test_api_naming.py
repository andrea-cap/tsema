"""Canonical exports, removed spellings and public discovery."""

import importlib

import pytest

import tsema
from tsema import BooleanSeries, Calendar, PeriodIndex

REMOVED_NAMES = {
    "read_dataset": "read_csv",
    "write_dataset": "write_csv",
    "Instrument": "Control",
    "model_from_document": "parse_model_spec",
    "read_model": "read_model_spec",
    "TruthSeries": "BooleanSeries",
    "chow": "chow_test",
    "nested_f": "nested_model_test",
    "coefficient_stability": "coefficient_stability_test",
    "predictive_stability": "predictive_stability_test",
}
pytestmark = pytest.mark.requirement("PM-013", "PM-016", "PM-032")


def test_roles_use_only_the_short_values_in_models_and_controls(tmp_path):
    import tomllib

    model = tsema.Model.from_equations("out = 2*in", inputs=("in",))
    assert [(v.name, v.role) for v in model.spec.variables] == [
        ("out", "endo"),
        ("in", "exo"),
    ]
    period = Calendar.from_frequency("Q").period((2024, 1))
    assert tsema.Control("in", period).role == "exo"
    assert tsema.ShockSpec(("in",), "exo").role == "exo"
    path = model.to_file(tmp_path / "model.toml")
    assert {v["role"] for v in tomllib.loads(path.read_text())["variables"]} == {
        "endo",
        "exo",
    }
    assert [(v.name, v.role) for v in tsema.Model.from_file(path).spec.variables] == [
        ("out", "endo"),
        ("in", "exo"),
    ]


@pytest.mark.parametrize("role", ["endogenous", "exogenous"])
def test_expanded_role_names_are_not_aliases(role):
    with pytest.raises(tsema.ModelValidationError):
        tsema.Variable("x", role)
    period = Calendar.from_frequency("Q").period((2024, 1))
    with pytest.raises(tsema.ModelValidationError):
        tsema.Control("x", period, role=role)
    with pytest.raises(tsema.ModelValidationError):
        tsema.ShockSpec(("x",), role)


@pytest.mark.parametrize("removed,current", REMOVED_NAMES.items())
def test_only_canonical_public_names_are_available(removed, current):
    assert current in tsema.__all__
    assert current in dir(tsema)
    assert getattr(tsema, current) is not None
    assert removed not in tsema.__all__
    assert removed not in dir(tsema)
    with pytest.raises(AttributeError, match=removed):
        getattr(tsema, removed)


@pytest.mark.parametrize(
    "module,name",
    [
        ("tsema.persistence.specification", "model_from_mapping"),
        ("tsema.persistence.specification", "model_from_document"),
        ("tsema.persistence.specification", "read_model"),
        ("tsema.series", "TruthSeries"),
        ("tsema.interventions", "Instrument"),
        ("tsema.diagnostics", "chow"),
        ("tsema.diagnostics", "nested_f"),
        ("tsema.diagnostics", "coefficient_stability"),
        ("tsema.diagnostics", "predictive_stability"),
    ],
)
def test_removed_module_aliases_are_unavailable(module, name):
    assert not hasattr(importlib.import_module(module), name)


def test_boolean_series_preserves_unknown_and_alignment_semantics():
    index = PeriodIndex(Calendar.fixed(4), (2020, 1), 3)
    first = BooleanSeries([True, False, None], index=index)
    second = BooleanSeries([None, True, False], index=index)
    assert (first & second).values == (None, False, False)
    assert (first | second).values == (True, True, None)
    assert (~first).values == (False, True, None)
    with pytest.raises(TypeError, match="ambiguous"):
        bool(first)


def test_discovery_has_unique_names_and_no_uppercase_aliases():
    assert len(tsema.__all__) == len(set(tsema.__all__))
    assert all(
        getattr(tsema, name) is not None for name in tsema.__all__ if name in dir(tsema)
    )
    assert not any(name.isupper() for name in tsema.__all__)
    assert "evaluate_residuals" in tsema.__all__
    assert "tracking_adjustments" in tsema.__all__


def test_specification_readers_return_model_spec(tmp_path):
    text = """name="original"
[[variables]]
name="y"
role="endo"
[[equations]]
output="y"
expression="2.0"
"""
    path = tmp_path / "spec.toml"
    path.write_text(text)
    specification = tsema.parse_model_spec(text)
    assert tsema.read_model_spec(path) == specification
    assert tsema.load_model(path).spec == specification


@pytest.mark.parametrize(
    "module",
    [
        "io",
        "csv_io",
        "persistence.dataset",
        "model_io",
        "model_codec",
        "language",
        "model_document",
        "_documents",
    ],
)
def test_removed_module_paths_have_no_compatibility_shims(module):
    with pytest.raises(ModuleNotFoundError, match=f"tsema.{module}"):
        importlib.import_module(f"tsema.{module}")


def test_domain_imports_do_not_load_persistence_or_optional_adapters(tmp_path):
    import subprocess
    import sys

    code = """import sys
import tsema
from tsema import Model, ModelSpec, Series, SolverOptions
assert not any(name.startswith('tsema.persistence') for name in sys.modules)
assert 'tsema.pandas' not in sys.modules
assert 'pandas' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_iv_instruments_and_model_controls_have_distinct_roles():
    """Estimate with IV instruments, then vary the same regressor as a control."""
    import numpy as np

    z = np.arange(-3.0, 4.0)
    disturbance = z**2 - np.mean(z**2)
    x = z + 0.5 * disturbance
    y = 1.0 + 2.0 * x + disturbance
    model = tsema.Model.from_equations(
        "y = intercept + slope*x",
        inputs=("x", "z"),
        parameters={"intercept": None, "slope": None},
    )
    observations = tsema.Dataset(
        {
            name: tsema.Series(values, start=(2000, 1), freq="Y")
            for name, values in {"x": x, "y": y, "z": z}.items()
        }
    )
    regression = tsema.RegressionSpec(
        "y",
        ("intercept", "slope"),
        method="iv",
        instruments=(tsema.parse_expression("1"), tsema.parse_expression("z")),
    )
    fitted = model.fit(
        index=observations["x"].index,
        data=observations,
        regressions=(regression,),
    )
    np.testing.assert_allclose(
        [fitted.parameters["intercept"], fitted.parameters["slope"]],
        [1.0, 2.0],
        atol=1e-12,
    )
    problem = model.prepare(
        start=(2010, 1),
        end=(2010, 1),
        freq="Y",
        data={"x": 3.0},
        parameters=fitted.parameters,
    )
    controls = (tsema.Control("x", problem.index.first),)
    response = tsema.differentiate(
        problem,
        controls=controls,
        outputs=(tsema.Output("y", problem.index.first),),
    )
    assert response.controls == controls
    np.testing.assert_allclose(response.values, [[2.0]], rtol=1e-7)
