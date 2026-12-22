"""Concise selections preserve explicit-service results and statistical contracts."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Dataset,
    DomainError,
    ErrorSpec,
    LinearRestriction,
    Model,
    ModelValidationError,
    RegressionSpec,
    Series,
    ShockSpec,
    fit,
    fit_nonlinear,
    fit_system,
    parse_expression,
    run_experiment,
)

pytestmark = pytest.mark.requirement("PM-003", "PM-014", "PM-019", "PM-020")


def simple_model():
    return Model.from_equations(
        "y = a + b*x",
        inputs=("x",),
        parameters={"a": None, "b": None},
        data=Dataset(
            {
                "x": Series([-3, -1, 1, 3], start=(2020, 1), freq="Y"),
                "y": Series([-4, -1, 3, 8], start=(2020, 1), freq="Y"),
            }
        ),
    )


@pytest.mark.parametrize("estimate", [("a", "b"), {"y": ("a", "b")}])
def test_short_fit_matches_advanced_and_explicit_services_and_forecast(estimate):
    model = simple_model()
    index = model.data["x"].index
    reference = model.fit(index=index, regressions=(RegressionSpec("y", ("a", "b")),))
    result = model.fit(index=index, estimate=estimate)
    direct = fit(model.spec, model.data, index=index, estimate=estimate)
    assert result.parameters == reference.parameters == direct.parameters
    np.testing.assert_allclose(
        [result.parameters["a"], result.parameters["b"]], [1.5, 2], atol=1e-12
    )
    for actual in (result, direct):
        np.testing.assert_array_equal(
            actual.equations["y"].covariance, reference.equations["y"].covariance
        )
        np.testing.assert_array_equal(
            actual.equations["y"].residuals, reference.equations["y"].residuals
        )
        sample = actual.equations["y"].sample
        expected = reference.equations["y"].sample
        assert sample.periods == expected.periods
        assert sample.exclusions == expected.exclusions
        np.testing.assert_array_equal(sample.design, expected.design)
    forecast = model.forecast(
        start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 2.0}, fit_result=result
    )
    assert forecast.trajectory["y"][0] == pytest.approx(5.5, abs=1e-9)
    assert model.spec.regressions == ()
    assert all(p.value is None for p in model.spec.parameters)


def system_model(shared=False):
    x = np.arange(8.0)
    return Model.from_equations(
        "y = a + b*x\nz = c + " + ("b" if shared else "d") + "*x",
        inputs=("x",),
        parameters={
            name: None for name in (("a", "b", "c") if shared else ("a", "b", "c", "d"))
        },
        data=Dataset(
            {
                n: Series(v, start=(2020, 1), freq="Q")
                for n, v in {
                    "x": x,
                    "y": 1 + 2 * x,
                    "z": 3 + (2 if shared else 4) * x,
                }.items()
            }
        ),
    )


def test_mapping_selects_multiple_independent_equations_in_explicit_order():
    model = system_model()
    groups = {"z": ("c", "d"), "y": ("a", "b")}
    result = model.fit(index=model.data["x"].index, estimate=groups)
    reference = model.fit(
        index=model.data["x"].index,
        regressions=tuple(RegressionSpec(eq, names) for eq, names in groups.items()),
    )
    assert tuple(result.equations) == ("z", "y")
    assert result.parameters == reference.parameters
    np.testing.assert_allclose(
        [result.parameters[n] for n in ("a", "b", "c", "d")], [1, 2, 3, 4], atol=1e-12
    )


def test_shared_coefficients_require_explicit_joint_estimation():
    model = system_model(shared=True)
    with pytest.raises(ModelValidationError, match="cannot silently share"):
        model.fit(
            index=model.data["x"].index, estimate={"y": ("a", "b"), "z": ("c", "b")}
        )


@pytest.mark.parametrize("restricted", [False, True])
def test_joint_mapping_and_regression_overrides_match_gls_with_shared_parameters(
    restricted,
):
    model = system_model(shared=True)
    if restricted:
        model = replace(
            model,
            spec=replace(
                model.spec, restrictions=(LinearRestriction("anchor", {"a": 1}, 1),)
            ),
        )
    groups = {"y": ("a", "b"), "z": ("c", "b")}
    declarations = tuple(RegressionSpec(eq, names) for eq, names in groups.items())
    options = dict(index=model.data["x"].index, error_covariance=[[2, 0.5], [0.5, 1]])
    result = model.fit_system(**options, estimate=groups)
    reference = model.fit_system(**options, regressions=declarations)
    direct = fit_system(model.spec, model.data, **options, estimate=groups)
    assert result.names == ("a", "b", "c")
    np.testing.assert_allclose(result.coefficients, [1, 2, 3], atol=1e-12)
    for actual in (result, direct):
        np.testing.assert_array_equal(actual.coefficients, reference.coefficients)
        np.testing.assert_array_equal(actual.covariance, reference.covariance)
    assert model.spec.regressions == ()


def test_joint_tuple_is_available_for_single_equation_gls():
    model = simple_model()
    result = model.fit_system(
        index=model.data["x"].index, estimate=("a", "b"), error_covariance=[[1]]
    )
    np.testing.assert_allclose(result.coefficients, [1.5, 2], atol=1e-12)


@pytest.mark.parametrize(
    "estimate",
    [
        (),
        "a",
        ["a"],
        {},
        {"unknown": ("a",)},
        {"y": "a"},
        {"y": []},
        {"y": ("a", "a")},
        {"y": (1,)},
        {"y": ("unknown",)},
    ],
)
@pytest.mark.parametrize("method", ["fit", "fit_system"])
def test_invalid_short_selections_fail_before_estimation(estimate, method):
    model = simple_model()
    with pytest.raises(ModelValidationError):
        getattr(model, method)(index=model.data["x"].index, estimate=estimate)


@pytest.mark.parametrize("method", ["fit", "fit_system"])
def test_short_selection_never_guesses_equations_or_replaces_stored_settings(method):
    multi = system_model()
    with pytest.raises(ModelValidationError, match="multi-equation"):
        getattr(multi, method)(index=multi.data["x"].index, estimate=("a", "b"))
    model = simple_model()
    index = model.data["x"].index
    declarations = (RegressionSpec("y", ("a", "b")),)
    with pytest.raises(ModelValidationError, match="mutually exclusive"):
        getattr(model, method)(
            index=index, estimate=("a", "b"), regressions=declarations
        )
    for declaration in (
        declarations[0],
        replace(declarations[0], error=ErrorSpec(order=1)),
        replace(declarations[0], method="iv", instruments=(parse_expression("x"),)),
    ):
        configured = replace(
            model, spec=replace(model.spec, regressions=(declaration,))
        )
        with pytest.raises(ModelValidationError, match="stored regression settings"):
            getattr(configured, method)(index=index, estimate=("a", "b"))
    with pytest.raises(ModelValidationError, match="requires at least one"):
        model.fit(index=index)


def test_short_independent_fit_cannot_ignore_coefficient_restrictions():
    model = simple_model()
    model = replace(
        model,
        spec=replace(
            model.spec, restrictions=(LinearRestriction("anchor", {"a": 1}, 1),)
        ),
    )
    with pytest.raises(ModelValidationError, match="coefficient restrictions"):
        model.fit(index=model.data["x"].index, estimate=("a", "b"))
    result = model.fit(
        index=model.data["x"].index,
        regressions=(RegressionSpec("y", ("a", "b"), restrictions=("anchor",)),),
    )
    assert result.parameters["a"] == pytest.approx(1, abs=1e-12)


def nonlinear_model():
    x = np.linspace(-1, 1, 12)
    return Model.from_equations(
        "y = a + exp(b*x)\nz = 2*a + exp(b*x)",
        inputs=("x",),
        parameters={"a": None, "b": None},
        data=Dataset(
            {
                n: Series(v, start=(2020, 1), freq="Q")
                for n, v in {
                    "x": x,
                    "y": 1.5 + np.exp(0.7 * x),
                    "z": 3 + np.exp(0.7 * x),
                }.items()
            }
        ),
    )


def test_nonlinear_mapping_preserves_shared_estimates_and_direct_service():
    model = nonlinear_model()
    options = dict(index=model.data["x"].index, initial={"a": 1, "b": 0.2})
    mapping = {"y": ("a", "b"), "z": ("a", "b")}
    result = model.fit_nonlinear(**options, estimate=mapping)
    reference = model.fit_nonlinear(
        **options, estimate=("a", "b"), equations=("y", "z")
    )
    direct = fit_nonlinear(model.spec, model.data, **options, estimate=mapping)
    np.testing.assert_allclose(result.coefficients, [1.5, 0.7], atol=1e-9)
    for actual in (result, direct):
        np.testing.assert_array_equal(actual.coefficients, reference.coefficients)
        np.testing.assert_array_equal(actual.covariance, reference.covariance)
    subset = model.fit_nonlinear(**options, estimate={"z": ("a", "b")})
    assert tuple(subset.fitted) == ("z",)


def test_nonlinear_mapping_conflicts_and_incomplete_shared_lists_fail():
    model = nonlinear_model()
    options = dict(index=model.data["x"].index, initial={"a": 1, "b": 0.2})
    with pytest.raises(ModelValidationError, match="mutually exclusive"):
        model.fit_nonlinear(**options, estimate={"y": ("a", "b")}, equations=("y",))
    with pytest.raises(ModelValidationError, match="every estimated parameter"):
        model.fit_nonlinear(**options, estimate={"y": ("a",), "z": ("b",)})
    with pytest.raises(ModelValidationError, match="exactly"):
        model.fit_nonlinear(**options, estimate={"y": ("a",)})
    configured = replace(
        model,
        spec=replace(
            model.spec,
            regressions=(
                RegressionSpec(
                    "y", ("a",), sample_start="2020-P01", sample_end="2021-P04"
                ),
            ),
        ),
    )
    with pytest.raises(ModelValidationError, match="common sample"):
        configured.fit_nonlinear(**options, estimate={"y": ("a", "b")})


def test_joint_mapping_must_list_shared_coefficients_in_each_equation():
    model = system_model(shared=True)
    with pytest.raises(ModelValidationError, match="every estimated parameter"):
        model.fit_system(
            index=model.data["x"].index, estimate={"y": ("a", "b"), "z": ("c",)}
        )


def test_role_mapping_matches_explicit_shocks_including_channel_order():
    model = Model.from_equations("y = 2*x", inputs=("x",))
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 1.0})
    options = dict(
        samples=4,
        draws=np.array([[[1, 2]], [[-1, -2]], [[0.5, 1]], [[-0.5, -1]]]),
        retain=True,
    )
    result = run_experiment(
        problem, shocks={"adjustment": ("y",), "exo": ("x",)}, **options
    )
    reference = run_experiment(
        problem,
        shocks=(ShockSpec(("y",), "adjustment"), ShockSpec(("x",), "exo")),
        **options,
    )
    np.testing.assert_array_equal(result.mean, reference.mean)
    np.testing.assert_array_equal(result.covariance, reference.covariance)
    for actual, expected in zip(
        result.trajectories, reference.trajectories, strict=True
    ):
        np.testing.assert_array_equal(actual["y"].values, expected["y"].values)


@pytest.mark.parametrize(
    "shocks",
    [
        {},
        {"exo": "x"},
        {"exo": ["x"]},
        {"exo": ()},
        {"exo": ("x", "x")},
        {"exo": (1,)},
        {"unknown": ("x",)},
        {"innovation": ("x",)},
    ],
)
def test_invalid_shock_mappings_fail_with_explicit_diagnostics(shocks):
    model = Model.from_equations("y = 2*x", inputs=("x",))
    problem = model.prepare(start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 1.0})
    with pytest.raises(ModelValidationError):
        run_experiment(problem, shocks=shocks, samples=2, draws=np.zeros((2, 1, 1)))


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_default_estimate_matches_explicit_fit_and_survives_round_trip(
    tmp_path, layout
):
    old = simple_model()
    index = old.data["x"].index
    reference = old.fit(index=index, estimate=("a", "b"))
    model = Model.from_equations(
        "y = a + b*x", inputs="x", data=old.data, estimate=("a", "b")
    )
    path = tmp_path / "model.toml"
    model.to_file(path, layout=layout)
    assert "[[parameters]]" not in path.read_text()
    for current in (model, Model.from_file(path)):
        assert current.spec.parameters == old.spec.parameters
        result = current.fit(index=index)
        assert (
            result.parameters
            == reference.parameters
            == fit(current.spec, current.data, index=index).parameters
        )
        np.testing.assert_array_equal(
            result.equations["y"].covariance, reference.equations["y"].covariance
        )
        assert current.forecast(
            start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 2.0}, fit_result=result
        ).trajectory["y"][0] == pytest.approx(5.5)
        assert current.spec.regressions == ()


def test_defaults_preserve_calibrations_and_allow_explicit_replacement(tmp_path):
    data = simple_model().data
    index = data["x"].index
    model = Model.from_equations(
        "y = a + b*x + c",
        inputs="x",
        data=data,
        estimate=("a", "b"),
        parameters={
            "c": 0.5,
            "b": {"bounds": (0, 3)},
            "a": {"value": 0.0, "bounds": (-2, 2)},
        },
    )
    path = tmp_path / "model.toml"
    model.to_file(path)
    restored = Model.from_file(path)
    assert restored.spec.parameters == model.spec.parameters
    for current in (model, restored):
        assert current.fit(index=index).parameters == pytest.approx(
            {"a": 1, "b": 2, "c": 0.5}
        )
        for kwargs in (
            {"estimate": ("b",)},
            {"regressions": (RegressionSpec("y", ("b",)),)},
        ):
            assert current.fit(index=index, **kwargs).parameters == pytest.approx(
                {"a": 0, "b": 2, "c": 0.5}
            )
        assert current.spec.default_estimate == (("y", ("a", "b")),)
    limited = Model.from_equations(
        "y=a+b*x",
        inputs="x",
        estimate=("a", "b"),
        parameters={"b": {"bounds": (0, 1)}},
        data=data,
    )
    with pytest.raises(DomainError, match="unconstrained coefficient estimate"):
        limited.fit(index=index)


def test_system_defaults_share_a_coefficient_and_skip_identity():
    data = system_model(shared=True).data
    groups = {"y": ("a", "b"), "z": ("c", "b")}
    model = Model.from_equations(
        "y=a+b*x\nz=c+b*x\ntotal=y+z", inputs="x", estimate=groups, data=data
    )
    groups.clear()
    assert [p.name for p in model.spec.parameters] == ["a", "b", "c"]
    options = dict(index=data["x"].index, error_covariance=[[2, 0.5], [0.5, 1]])
    result = model.fit_system(**options)
    np.testing.assert_allclose(result.coefficients, [1, 2, 3], atol=1e-12)
    np.testing.assert_array_equal(
        result.coefficients, fit_system(model.spec, data, **options).coefficients
    )
    with pytest.raises(ModelValidationError, match="cannot silently share"):
        model.fit(index=data["x"].index)


def test_nonlinear_defaults_keep_bounds_and_skip_identity(tmp_path):
    data = nonlinear_model().data
    options = dict(index=data["x"].index, initial={"a": 1, "b": 0.2})
    model = Model.from_equations(
        "y=a+exp(b*x)\nz=2*a+exp(b*x)\ntotal=y+z",
        inputs="x",
        estimate={"y": ("a", "b"), "z": ("a", "b")},
        parameters={"b": {"bounds": (0, 1)}},
        data=data,
    )
    path = tmp_path / "nls.toml"
    model.to_file(path)
    for current in (model, Model.from_file(path)):
        result = current.fit_nonlinear(**options)
        np.testing.assert_allclose(result.coefficients, [1.5, 0.7], atol=1e-7)
        with pytest.raises(ModelValidationError, match="initial"):
            current.fit_nonlinear(index=options["index"], initial={"a": 1, "b": 2})
        with pytest.raises(ModelValidationError, match="affine"):
            current.fit(index=options["index"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimate": ("a", "typo")},
        {"estimate": ("a", "a")},
        {"estimate": ("a", "x")},
        {"estimate": {"unknown": ("a",)}},
        {"estimate": ()},
        {"estimate": []},
        {"estimate": "a"},
        {"parameters": {"a": {"typo": 1}}},
        {"parameters": {"a": {"bounds": 1}}},
        {"parameters": {"a": {"bounds": (1, 0)}}},
        {"parameters": {"a": {"value": 3, "bounds": (0, 1)}}},
    ],
)
def test_bad_constructor_selections_and_properties(kwargs):
    with pytest.raises(ModelValidationError):
        Model.from_equations("y=a+x", inputs="x", **kwargs)


def test_toml_regression_declares_coefficients_before_restrictions(tmp_path):
    path = tmp_path / "restricted.toml"
    text = """name = "restricted"
equations = ["y = a + b*x"]
[[variables]]
name = "x"
role = "exo"
[[restrictions]]
name = "anchor"
expression = "a"
equals = 1
[[regressions]]
equation = "y"
estimate = ["a","b"]
method = "ols"
restrictions = ["anchor"]
"""
    path.write_text(text)
    model = Model.from_file(path)
    data = simple_model().data
    assert model.fit(data=data, index=data["x"].index).parameters == pytest.approx(
        {"a": 1, "b": 2}
    )
    with pytest.raises(ModelValidationError, match="stored regression settings"):
        model.fit(data=data, index=data["x"].index, estimate=("a", "b"))
    for invalid in [
        text.replace('"a","b"', '"a","typo"'),
        text.replace('"a","b"', '"a","x"'),
        text + '\n[estimate]\ny=["a","b"]',
    ]:
        path.write_text(invalid)
        with pytest.raises(ModelValidationError):
            Model.from_file(path)
