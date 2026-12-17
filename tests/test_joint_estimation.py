"""Original small GLS systems checked against independent dense/KKT algebra."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag

from tsema import (
    ConvergenceError,
    Dataset,
    Equation,
    IdentificationError,
    JointFit,
    LinearRestriction,
    Model,
    ModelSpec,
    ModelValidationError,
    Parameter,
    RegressionSpec,
    Series,
    SystemOptions,
    Variable,
    fit_linear_system,
    fit_system,
    parse_expression,
)

pytestmark = pytest.mark.requirement("PM-019", "PM-020", "PM-021")


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("restricted", [False, True])
def test_gls_matches_kronecker_and_equality_oracle(shared, restricted):
    rng = np.random.default_rng(13)
    n = 16
    x = {
        "a": np.column_stack([np.ones(n), rng.normal(size=n)]),
        "b": np.column_stack([np.ones(n), rng.uniform(-2, 2, n)]),
    }
    y = {
        "a": x["a"] @ [1, 2] + rng.normal(size=n),
        "b": x["b"] @ [3, 2] + rng.normal(size=n),
    }
    labels = {"a": ("a", "slope"), "b": ("b", "slope")} if shared else None
    sigma = np.array([[2.0, 0.7], [0.7, 1.0]])
    if shared:
        design = np.zeros((2 * n, 3))
        design[:n, :2] = x["a"]
        design[n:, 2] = 1
        design[n:, 1] = x["b"][:, 1]
    else:
        design = block_diag(x["a"], x["b"])
    restriction = (np.eye(design.shape[1])[:1], np.array([1.0])) if restricted else None
    precision_design = np.linalg.solve(np.kron(sigma, np.eye(n)), design)
    information = design.T @ precision_design
    covariance = np.linalg.solve(information, np.eye(information.shape[0]))
    expected = np.linalg.solve(information, precision_design.T @ np.r_[y["a"], y["b"]])
    if restricted:
        r, target = restriction
        expected += (
            covariance
            @ r.T
            @ np.linalg.solve(r @ covariance @ r.T, target - r @ expected)
        )
        covariance -= (
            covariance @ r.T @ np.linalg.solve(r @ covariance @ r.T, r @ covariance)
        )
    result = fit_linear_system(
        y, x, coefficient_names=labels, error_covariance=sigma, restrictions=restriction
    )
    np.testing.assert_allclose(result.coefficients, expected, atol=1e-12)
    np.testing.assert_allclose(result.covariance, covariance, atol=1e-12)
    assert result.method == "gls"
    assert result.infer().names == result.names
    for e in y:
        np.testing.assert_allclose(result.fitted[e] + result.residuals[e], y[e])
    with pytest.raises(ValueError):
        result.covariance.setflags(write=True)


def system_model():
    rng = np.random.default_rng(28)
    n = 40
    x, w = rng.normal(size=(2, n))
    spec = ModelSpec(
        tuple(
            Variable(name, "endo" if name in ("y", "z") else "exo")
            for name in ("y", "z", "x", "w")
        ),
        (
            Equation("y", parse_expression("a+b*x")),
            Equation("z", parse_expression("c+b*w")),
        ),
        parameters=tuple(Parameter(name) for name in ("a", "b", "c")),
        regressions=(RegressionSpec("y", ("a", "b")), RegressionSpec("z", ("c", "b"))),
    )
    data = Dataset(
        {
            name: Series(values, start=(2000, 1), freq="Q")
            for name, values in {
                "x": x,
                "w": w,
                "y": 1 + 2 * x + rng.normal(size=n),
                "z": 3 + 2 * w + rng.normal(size=n),
            }.items()
        }
    )
    return Model(spec, data)


@pytest.mark.parametrize("iterate", [False, True])
def test_sur_fixed_point_shared_parameters_facade_forecast_and_persistence(
    iterate, tmp_path
):
    model = system_model()
    options = SystemOptions(iterate=iterate)
    fitted = model.fit_system(start=(2000, 1), end=(2009, 4), options=options)
    explicit = fit_system(
        model.spec, model.data, index=model.data["x"].index, options=options
    )
    np.testing.assert_array_equal(fitted.coefficients, explicit.coefficients)
    residual = np.column_stack(list(fitted.residuals.values()))
    np.testing.assert_allclose(fitted.error_covariance, residual.T @ residual / 40)
    if iterate:
        np.testing.assert_allclose(
            fitted.weighting_covariance, fitted.error_covariance, rtol=1e-7, atol=1e-8
        )
    assert fitted.names == ("a", "b", "c")
    assert fitted.settings["iterate"] == iterate
    assert "SUR" in str(fitted.summary())
    future = {n: Series([1, 2], start=(2010, 1), freq="Q") for n in ("x", "w")}
    forecast = model.forecast(
        start=(2010, 1), end=(2010, 2), data=future, fit_result=fitted
    )
    np.testing.assert_allclose(
        forecast.trajectory["y"].values,
        fitted.parameters["a"] + fitted.parameters["b"] * np.array([1, 2]),
    )
    path = tmp_path / "m.toml"
    model.to_file(path, layout="split")
    restored = Model.from_file(path)
    np.testing.assert_allclose(
        restored.fit_system(index=model.data["x"].index, options=options).coefficients,
        fitted.coefficients,
    )
    assert all(p.value is None for p in model.spec.parameters)


def test_cross_equation_restrictions_and_explicit_failures():
    model = system_model()
    constrained = replace(
        model.spec, restrictions=(LinearRestriction("equal", {"a": 1, "c": -1}, 0),)
    )
    result = fit_system(constrained, model.data, index=model.data["x"].index)
    assert result.parameters["a"] == pytest.approx(result.parameters["c"], abs=1e-12)
    with pytest.raises(ConvergenceError):
        model.fit_system(
            index=model.data["x"].index,
            options=SystemOptions(iterate=True, max_iterations=1),
        )
    different = replace(
        model.spec,
        regressions=(
            model.spec.regressions[0],
            replace(
                model.spec.regressions[1],
                sample_start="2001-P01",
                sample_end="2009-P04",
            ),
        ),
    )
    with pytest.raises(ModelValidationError, match="identical"):
        fit_system(different, model.data, index=model.data["x"].index)
    with pytest.raises(ModelValidationError, match="AR"):
        from tsema import ErrorSpec

        fit_system(
            replace(
                model.spec,
                regressions=(
                    replace(model.spec.regressions[0], error=ErrorSpec(order=1)),
                ),
            ),
            model.data,
            index=model.data["x"].index,
        )


@pytest.mark.parametrize(
    "sigma", [np.ones((2, 2)), [[1, 2], [2, 1]], [[1, 0], [1, 1]], np.eye(3)]
)
def test_invalid_or_singular_covariance(sigma):
    with pytest.raises((IdentificationError, ModelValidationError)):
        fit_linear_system(
            {"a": [1, 2, 4], "b": [2, 4, 3]},
            {"a": np.ones((3, 1)), "b": np.ones((3, 1))},
            error_covariance=sigma,
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"atol": 0},
        {"rtol": True},
        {"rank_rtol": -1},
        {"iterate": 1},
        {"max_iterations": 0},
        {"memory_budget_bytes": 0},
    ],
)
def test_invalid_options(settings):
    with pytest.raises(ModelValidationError):
        SystemOptions(**settings)


def test_system_guards_and_singular_design():
    y = {"a": [1.0, 2.0, 4.0]}
    x = {"a": np.ones((3, 1))}
    for kwargs in (
        {"coefficient_names": {}},
        {"options": SystemOptions(memory_budget_bytes=1)},
        {"error_covariance": [[1]], "options": SystemOptions(iterate=True)},
    ):
        with pytest.raises(ModelValidationError):
            fit_linear_system(y, x, **kwargs)
    with pytest.raises(ModelValidationError):
        fit_linear_system({}, {})
    with pytest.raises(IdentificationError):
        fit_linear_system(y, {"a": np.ones((3, 2))})
    with pytest.raises(IdentificationError):
        fit_linear_system({"a": [0, 0, 0]}, x)
    with pytest.raises(ModelValidationError):
        JointFit(("a",), [1], np.eye(2), {}, {}, "gls", {})


def test_fully_fixed_system_and_summary_inference_consistency():
    from tsema import summarize_fit

    result = fit_linear_system(
        {"a": [1.0, 2.0, 4.0]},
        {"a": np.ones((3, 1))},
        error_covariance=[[1]],
        restrictions=([[1]], [2]),
    )
    np.testing.assert_array_equal(result.coefficients, [2])
    np.testing.assert_array_equal(result.covariance, [[0]])
    assert summarize_fit(result).equations["system"].coefficients[0].estimate == 2
    with pytest.raises(ModelValidationError):
        summarize_fit(result, centered=True)
    with pytest.raises(ModelValidationError):
        summarize_fit(result, inference={})
    from tsema import infer_parameters

    np.testing.assert_array_equal(
        infer_parameters(result).covariance, result.infer().covariance
    )
    with pytest.raises(ModelValidationError):
        infer_parameters(result, method="sandwich")
    wrong = replace(result.infer(), estimates=[3])
    with pytest.raises(ModelValidationError):
        result.summary(inference=wrong)
    with pytest.raises(ModelValidationError):
        fit_linear_system({"a": [1, 2, 4]}, {"a": np.ones((3, 1))}, options=None)


def test_equation_unit_changes_do_not_change_gls_identification_or_coefficients():
    n = 8
    x = {
        "a": np.column_stack([np.ones(n), np.arange(n)]),
        "b": np.column_stack([np.ones(n), np.arange(n)[::-1]]),
    }
    y = {"a": np.arange(n) * 2 + 1.0, "b": np.arange(n)[::-1] * 3 + 4.0}
    sigma = np.array([[2.0, 0.7], [0.7, 1.0]])
    expected = fit_linear_system(y, x, error_covariance=sigma)
    scales = np.array([1e12, 1e-12])
    actual = fit_linear_system(
        {e: y[e] * scales[j] for j, e in enumerate(y)},
        {e: x[e] * scales[j] for j, e in enumerate(x)},
        error_covariance=scales[:, None] * sigma * scales[None, :],
    )
    np.testing.assert_allclose(actual.coefficients, expected.coefficients, atol=1e-12)
    np.testing.assert_allclose(actual.covariance, expected.covariance, atol=1e-12)
