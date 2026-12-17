"""Original IV-AR moment/covariance oracles and persistence contracts."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from tsema import (
    Dataset,
    Equation,
    ErrorSpec,
    IdentificationError,
    Model,
    ModelSpec,
    ModelValidationError,
    Parameter,
    RegressionSpec,
    Series,
    Variable,
    fit,
    fit_linear,
    parse_expression,
)

pytestmark = pytest.mark.requirement("PM-019", "PM-020", "PM-015")


def inputs(order=1):
    rng = np.random.default_rng(712403)
    n = 180
    z1, z2, shocks = rng.normal(size=(3, n))
    u = np.zeros(n)
    for t in range(order, n):
        u[t] = (
            0.45 * u[t - 1] + (-0.12 * u[t - 2] if order == 2 else 0) + 0.3 * shocks[t]
        )
    x = np.column_stack([np.ones(n), 0.7 * z1 + 0.2 * z2 + 0.35 * u])
    return x @ [1.0, 0.7] + u, x, np.column_stack([np.ones(n), z1, z2])


def white(array, phi):
    p = len(phi)
    return array[p:] - sum(
        w * array[p - j : len(array) - j] for j, w in enumerate(phi, 1)
    )


@pytest.mark.parametrize("policy", ["filtered", "levels"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("restricted", [False, True])
def test_policy_satisfies_declared_iv_moments_and_covariance(policy, order, restricted):
    y, x, z = inputs(order)
    restrictions = ([[1.0, 0.0]], [1.0]) if restricted else None
    result = fit_linear(
        y,
        x,
        instruments=z,
        restrictions=restrictions,
        error=ErrorSpec(order=order, instrument_policy=policy),
    )
    wx, wy = white(x, result.ar), white(y, result.ar)
    conditioned_z = white(z, result.ar) if policy == "filtered" else z[order:]
    q = np.linalg.qr(conditioned_z, mode="reduced")[0]
    # Independent projection solve in free coordinates (no native estimator calls).
    b0 = np.array([1.0, 0.0]) if restricted else np.zeros(2)
    null = np.array([[0.0], [1.0]]) if restricted else np.eye(2)
    a, b = q.T @ wx @ null, q.T @ (wy - wx @ b0)
    theta = np.linalg.lstsq(a, b, rcond=None)[0]
    expected = b0 + null @ theta
    np.testing.assert_allclose(result.coefficients, expected, atol=1e-10, rtol=1e-10)
    residual = y - x @ result.coefficients
    lagged = np.column_stack(
        [residual[order - j : len(y) - j] for j in range(1, order + 1)]
    )
    np.testing.assert_allclose(
        result.ar, np.linalg.lstsq(lagged, residual[order:], rcond=None)[0], atol=2e-8
    )
    np.testing.assert_allclose(
        result.innovations, white(residual, result.ar), atol=1e-13
    )
    expected_cov = (
        (result.innovations @ result.innovations / result.df)
        * null
        @ np.linalg.solve(a.T @ a, null.T)
    )
    np.testing.assert_allclose(result.covariance, expected_cov, atol=1e-12, rtol=1e-10)
    assert result.df == len(y) - order - null.shape[1]
    assert len(result.fitted) == len(result.residuals) == len(y)
    assert len(result.innovations) == len(y) - order
    assert result.instrument_policy == policy
    assert result.diagnostics()["instrument_policy"] == policy
    with pytest.raises(FrozenInstanceError):
        result.instrument_policy = "other"


def test_default_is_identical_to_explicit_filtered_and_levels_is_a_distinct_problem():
    y, x, z = inputs()
    default = fit_linear(y, x, instruments=z, error=ErrorSpec(order=1))
    filtered = fit_linear(
        y, x, instruments=z, error=ErrorSpec(order=1, instrument_policy="filtered")
    )
    levels = fit_linear(
        y, x, instruments=z, error=ErrorSpec(order=1, instrument_policy="levels")
    )
    np.testing.assert_array_equal(default.coefficients, filtered.coefficients)
    np.testing.assert_array_equal(default.covariance, filtered.covariance)
    np.testing.assert_array_equal(default.ar, filtered.ar)
    assert np.max(abs(levels.coefficients - filtered.coefficients)) > 1e-4


@pytest.mark.parametrize("policy", ["auto", "LEVELS", "", None, True, []])
def test_invalid_policy_is_rejected(policy):
    with pytest.raises(ModelValidationError, match="instrument_policy"):
        ErrorSpec(order=1, instrument_policy=policy)


def test_nondefault_policy_is_rejected_outside_iv_ar():
    with pytest.raises(ModelValidationError, match="requires AR"):
        ErrorSpec(instrument_policy="levels")
    error = ErrorSpec(order=1, instrument_policy="levels")
    with pytest.raises(ModelValidationError, match="requires IV"):
        RegressionSpec("y", ("a",), error=error)
    y, x, _ = inputs()
    with pytest.raises(ModelValidationError, match="requires IV"):
        fit_linear(y, x, error=error)
    assert fit_linear(y, x).instrument_policy is None
    assert fit_linear(y, x).diagnostics()["instrument_policy"] == "not_applicable"


def test_levels_policy_does_not_hide_rank_loss_after_conditioning():
    y = [1.0, 3.0, 2.0, 5.0, 4.0, 8.0]
    x = np.column_stack([np.ones(6), np.arange(6.0)])
    z = np.column_stack([np.ones(6), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(IdentificationError, match="rank"):
        fit_linear(
            y, x, instruments=z, error=ErrorSpec(order=1, instrument_policy="levels")
        )


def model_for(policy):
    y, x, z = inputs(2)
    spec = ModelSpec(
        variables=tuple(
            Variable(n, "endo" if n == "y" else "exo") for n in ("y", "x", "z1", "z2")
        ),
        equations=(Equation("y", parse_expression("a + b*x")),),
        parameters=(Parameter("a"), Parameter("b")),
        regressions=(
            RegressionSpec(
                "y",
                ("a", "b"),
                method="iv",
                instruments=tuple(parse_expression(s) for s in ("1", "z1", "z2")),
                error=ErrorSpec(order=2, instrument_policy=policy),
            ),
        ),
    )
    data = Dataset(
        {
            n: Series(v, start=(2021, 1), freq="Q")
            for n, v in {"y": y, "x": x[:, 1], "z1": z[:, 1], "z2": z[:, 2]}.items()
        }
    )
    return Model(spec, data)


@pytest.mark.parametrize("policy", ["filtered", "levels"])
@pytest.mark.parametrize("layout", ["inline", "split"])
def test_model_round_trip_preserves_policy_and_numerical_fit(tmp_path, policy, layout):
    model = model_for(policy)
    before = fit(model.spec, model.data, index=model.data["y"].index)
    path = model.to_file(tmp_path / "model.toml", layout=layout)
    assert f'instrument_policy = "{policy}"' in path.read_text()
    loaded = Model.from_file(path)
    from tsema.persistence._model_codec import spec_record

    assert spec_record(loaded.spec) == spec_record(model.spec)
    after = fit(loaded.spec, loaded.data, index=loaded.data["y"].index)
    assert after.equations["y"].instrument_policy == policy
    assert after.sample_periods == before.sample_periods
    np.testing.assert_allclose(
        after.equations["y"].coefficients,
        before.equations["y"].coefficients,
        atol=1e-13,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        after.equations["y"].ar, before.equations["y"].ar, atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(
        after.equations["y"].covariance,
        before.equations["y"].covariance,
        atol=1e-13,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        after.equations["y"].innovations,
        before.equations["y"].innovations,
        atol=1e-13,
        rtol=1e-13,
    )


def test_toml_omission_preserves_default_and_invalid_policy_has_source_diagnostic(
    tmp_path,
):
    path = model_for("filtered").to_file(tmp_path / "policy-example.toml")
    text = path.read_text().replace('instrument_policy = "filtered"\n', "")
    path.write_text(text)
    assert (
        Model.from_file(path).spec.regressions[0].error.instrument_policy == "filtered"
    )
    path.write_text(
        text.replace("order = 2", 'order = 2\ninstrument_policy = "invalid"')
    )
    with pytest.raises(
        ModelValidationError, match="policy-example.toml.*instrument_policy"
    ):
        Model.from_file(path)
