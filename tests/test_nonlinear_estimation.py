"""Local nonlinear estimates checked by exact roots and independent Jacobians."""

import numpy as np
import pytest

from tsema import (
    ConvergenceError,
    Dataset,
    Equation,
    IdentificationError,
    Model,
    ModelSpec,
    ModelValidationError,
    NonlinearOptions,
    Parameter,
    Series,
    Variable,
    fit_linear,
    fit_nonlinear_arrays,
    parse_expression,
)

pytestmark = pytest.mark.requirement("PM-019", "PM-020", "PM-021")


@pytest.mark.parametrize("method", ["trf", "lm", "dogbox"])
@pytest.mark.parametrize("analytic", [False, True])
def test_linear_special_case_coefficients_and_covariance_match_ols(method, analytic):
    x = np.column_stack([np.ones(8), np.arange(8.0)])
    y = x @ [2.0, 0.5] + np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.1
    expected = fit_linear(y, x)
    fit = fit_nonlinear_arrays(
        y,
        lambda b: x @ b,
        [0, 0],
        jacobian=(lambda b: x) if analytic else None,
        options=NonlinearOptions(method=method),
    )
    np.testing.assert_allclose(fit.coefficients, expected.coefficients, atol=1e-8)
    np.testing.assert_allclose(
        fit.covariance, expected.covariance, rtol=1e-7, atol=1e-10
    )
    assert fit.infer().distribution == "asymptotic_normal"


def test_model_nonlinear_shared_parameters_forecast_and_roundtrip(tmp_path):
    x = np.linspace(-1, 1, 20)
    spec = ModelSpec(
        (
            Variable("y", "endo"),
            Variable("z", "endo"),
            Variable("x", "exo"),
        ),
        (
            Equation("y", parse_expression("a+exp(b*x)")),
            Equation("z", parse_expression("2*a+exp(b*x)")),
        ),
        parameters=(Parameter("a"), Parameter("b", bounds=(-2, 2))),
    )
    model = Model(
        spec,
        Dataset(
            {
                n: Series(v, start=(2000, 1), freq="Q")
                for n, v in {
                    "x": x,
                    "y": 1.5 + np.exp(0.7 * x),
                    "z": 3 + np.exp(0.7 * x),
                }.items()
            }
        ),
    )
    result = model.fit_nonlinear(
        index=model.data["x"].index, initial={"a": 1, "b": 0.2}
    )
    np.testing.assert_allclose(result.coefficients, [1.5, 0.7], atol=1e-9)
    for layout in ("inline", "split"):
        path = tmp_path / (layout + ".toml")
        model.to_file(path, layout=layout)
        restored = Model.from_file(path)
        forecast = restored.forecast(
            start=(2005, 1), end=(2005, 1), data={"x": 0.0}, freq="Q", fit_result=result
        )
        np.testing.assert_allclose(forecast.trajectory["y"].values, [2.5], atol=1e-8)
    assert model.spec.parameters[0].value is None


def test_active_bounds_and_identification_are_explicit():
    fit = fit_nonlinear_arrays(
        [3.0, 3.0, 3.0], lambda b: np.repeat(b[0], 3), [0.5], bounds=([0], [1])
    )
    assert fit.coefficients[0] == pytest.approx(1)
    assert fit.covariance is None
    assert "unavailable" in str(fit.summary())
    assert fit.settings["method"] == "trf"
    with pytest.raises(ModelValidationError, match="bounds"):
        fit.infer()
    with pytest.raises(IdentificationError):
        fit_nonlinear_arrays([1, 2, 3], lambda b: np.repeat(b.sum(), 3), [0.1, 0.1])
    with pytest.raises(ConvergenceError):
        fit_nonlinear_arrays(
            [1, 2, 3],
            lambda b: np.repeat(b[0], 3),
            [0],
            options=NonlinearOptions(max_evaluations=1),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bounds": ([1], [0])},
        {"bounds": ([0, 0], [1, 1])},
        {"bounds": ([0], [1]), "options": NonlinearOptions(method="lm")},
        {"jacobian": lambda b: np.ones((1, 1))},
        {"options": NonlinearOptions(memory_budget_bytes=1)},
    ],
)
def test_invalid_array_contracts(kwargs):
    with pytest.raises(ModelValidationError):
        fit_nonlinear_arrays([1, 2, 3], lambda b: np.repeat(b[0], 3), [0.5], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gtol": 0},
        {"ftol": True},
        {"derivative_rtol": np.nan},
        {"max_evaluations": 0},
        {"rank_rtol": 0},
        {"method": "auto"},
    ],
)
def test_invalid_nonlinear_policy(kwargs):
    with pytest.raises(ModelValidationError):
        NonlinearOptions(**kwargs)


def test_array_option_and_prediction_shapes_are_checked():
    with pytest.raises(ModelValidationError, match="options"):
        fit_nonlinear_arrays([1, 2, 3], lambda b: np.repeat(b[0], 3), [1], options=None)
    with pytest.raises(ModelValidationError, match="shape"):
        fit_nonlinear_arrays([1, 2, 3], lambda b: [1], [1])


def test_nonlinear_model_checks_fixed_parameter_equalities():
    from tsema import LinearRestriction

    spec = ModelSpec(
        (Variable("y", "endo"),),
        (Equation("y", parse_expression("p*p+q")),),
        parameters=(Parameter("p"), Parameter("q", value=0)),
        restrictions=(LinearRestriction("fixed", {"q": 1}, 1),),
    )
    model = Model(spec, Dataset({"y": Series([1, 1, 1], start=(2000, 1), freq="Y")}))
    with pytest.raises(ModelValidationError, match="equality"):
        model.fit_nonlinear(index=model.data["y"].index, initial={"p": 1})
