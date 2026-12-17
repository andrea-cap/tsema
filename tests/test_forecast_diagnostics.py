"""Dated diagnostics, forecast conditioning and IV auxiliary-regression oracles."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import f

import tsema as ts
from tsema.iv_diagnostics import iv_diagnostics


def test_durbin_watson_is_unavailable_for_noncontiguous_dated_sample():
    fit = ts.fit_linear([1, 3, 2, 5], np.ones((4, 1)))
    periods = tuple(
        ts.Calendar.fixed(4).period(p)
        for p in [(2020, 1), (2020, 2), (2020, 4), (2021, 1)]
    )
    fit = replace(fit, sample=replace(fit.sample, periods=periods))
    assert np.isnan(fit.diagnostics()["durbin_watson"])
    assert "not contiguous" in str(fit.summary())
    contiguous = replace(
        fit,
        sample=replace(
            fit.sample, periods=tuple(periods[0].shift(j) for j in range(4))
        ),
    )
    assert contiguous.diagnostics()["durbin_watson"] == pytest.approx(14 / 8.75)


def ar_model():
    rng = np.random.default_rng(7)
    x = rng.normal(size=50)
    error = np.zeros(50)
    for i in range(1, 50):
        error[i] = 0.5 * error[i - 1] + rng.normal()
    model = ts.Model.from_equations(
        "y=a+b*x",
        inputs=("x",),
        parameters={"a": None, "b": None},
        data=ts.Dataset(
            {
                "x": ts.Series(x, start=(2000, 1), freq="Q"),
                "y": ts.Series(1 + 2 * x + error, start=(2000, 1), freq="Q"),
            }
        ),
    )
    fitted = model.fit(
        index=model.data["x"].index,
        regressions=(ts.RegressionSpec("y", ("a", "b"), error=ts.ErrorSpec(order=1)),),
    )
    return model, fitted


def test_check_data_and_forecast_share_fitted_states_and_conflicts():
    model, fitted = ar_model()
    origin = model.data["x"].index.last
    kwargs = dict(
        start=origin.shift(1),
        end=origin.shift(2),
        data={"x": 1.0},
        freq="Q",
        fit_result=fitted,
    )
    check = model.check_data(**kwargs)
    assert check.ready and check.mode == "forecast"
    assert model.forecast(**kwargs).success
    kwargs.update(start=origin.shift(2), end=origin.shift(3))
    check = model.check_data(**kwargs)
    issue = next(i for i in check.issues if i.source == "error_state")
    assert (
        issue.name == "y"
        and issue.period == origin.shift(1)
        and issue.reason == "outside_support"
    )
    for method in (model.check_data, model.forecast):
        with pytest.raises(ts.ModelValidationError, match="exclusive"):
            method(**kwargs, parameters=fitted.parameters)
        with pytest.raises(ts.ModelValidationError, match="different model"):
            ts.Model.from_equations("y=3*x", inputs=("x",)).check_data(**kwargs)


def iv_fit():
    rng = np.random.default_rng(19)
    n = 160
    w = rng.normal(size=n)
    z = rng.normal(size=(n, 2))
    v = rng.normal(size=n)
    x = 0.6 * z[:, 0] + 0.3 * z[:, 1] + w + v
    y = 1 + 2 * x + 0.5 * w + 0.7 * v + rng.normal(size=n)
    return ts.fit_linear(
        y,
        np.column_stack([np.ones(n), w, x]),
        instruments=np.column_stack([np.ones(n), w, z]),
    )


@pytest.mark.parametrize("covariance", ["homoskedastic", "HC0", "HAC"])
def test_iv_first_stage_and_anderson_rubin_match_independent_auxiliary_tests(
    covariance,
):
    result = iv_fit()
    diag = iv_diagnostics(
        result,
        endogenous=("coefficient_3",),
        covariance=covariance,
        lags=2 if covariance == "HAC" else 0,
        null={"coefficient_3": 2.0},
    )
    sample = result.sample
    x, z, y = sample.design, sample.instruments, sample.response
    first = diag.first_stage["coefficient_3"]
    restricted = x[:, 2] - x[:, :2] @ np.linalg.lstsq(x[:, :2], x[:, 2], rcond=None)[0]
    np.testing.assert_allclose(
        first.fitted, z @ np.linalg.lstsq(z, x[:, 2], rcond=None)[0]
    )
    assert diag.partial_r_squared["coefficient_3"] == pytest.approx(
        1 - first.sse / (restricted @ restricted)
    )
    if covariance == "homoskedastic":
        expected = ((restricted @ restricted - first.sse) / 2) / (
            first.sse / (len(y) - 4)
        )
        assert diag.strength["coefficient_3"].statistic == pytest.approx(expected)
        ar_y = y - 2 * x[:, 2]
        e0 = ar_y - x[:, :2] @ np.linalg.lstsq(x[:, :2], ar_y, rcond=None)[0]
        e1 = ar_y - z @ np.linalg.lstsq(z, ar_y, rcond=None)[0]
        ar_f = ((e0 @ e0 - e1 @ e1) / 2) / (e1 @ e1 / (len(y) - 4))
        assert diag.anderson_rubin.statistic == pytest.approx(ar_f)
        assert diag.anderson_rubin.pvalue == pytest.approx(f.sf(ar_f, 2, len(y) - 4))
    else:
        assert diag.strength["coefficient_3"].reference == "chi2"
        # Original-instrument regression: excluded raw columns are coordinates 2,3.
        auxiliary = ts.fit_linear(y - 2 * x[:, 2], z)
        cov = auxiliary.infer(
            method="sandwich", lags=2 if covariance == "HAC" else 0
        ).covariance[2:, 2:]
        b = auxiliary.coefficients[2:]
        assert diag.anderson_rubin.statistic == pytest.approx(
            b @ np.linalg.solve(cov, b)
        )


def test_iv_tests_are_invariant_to_nonsingular_instrument_units_and_reordering():
    fit = iv_fit()
    sample = fit.sample
    altered = ts.fit_linear(
        sample.response,
        sample.design,
        instruments=sample.instruments[:, [3, 1, 0, 2]] * np.array([2, 0.5, 1, 3]),
    )
    for covariance in ("homoskedastic", "HC0"):
        a = iv_diagnostics(fit, endogenous=("coefficient_3",), covariance=covariance)
        b = iv_diagnostics(
            altered, endogenous=("coefficient_3",), covariance=covariance
        )
        assert a.strength["coefficient_3"].statistic == pytest.approx(
            b.strength["coefficient_3"].statistic
        )


@pytest.mark.parametrize(
    "options",
    [
        {"endogenous": ()},
        {"endogenous": ("unknown",)},
        {"covariance": "robust"},
        {"lags": 2},
        {"null": {}},
    ],
)
def test_iv_rejects_ambiguous_or_unsupported_options(options):
    with pytest.raises(ts.ModelValidationError):
        iv_diagnostics(iv_fit(), **dict({"endogenous": ("coefficient_3",)}, **options))


def test_ar_coverage_checks_missing_values_calendars_and_innovations():
    model = ts.Model.from_equations("y=x", inputs=("x",))
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 1), 2)
    state = ts.ErrorState((0.2, 0.1), ts.Series([0, np.nan], start=(2023, 3), freq="Q"))
    checked = model.check_data(
        index=index,
        data={"x": 1.0},
        error_state={"y": state},
        innovations={"y": ts.Series([1], start=(2024, 1), freq="Q")},
    )
    assert {(i.name, i.period.label, i.source, i.reason) for i in checked.issues} == {
        ("y", (2023, 4), "error_state", "missing"),
        ("y", (2024, 2), "innovations", "outside_support"),
    }
    with pytest.raises(ts.ModelValidationError):
        model.check_data(index=index, data={"x": 1.0}, error_state={"unknown": state})
    with pytest.raises(ts.ModelValidationError):
        model.check_data(index=index, data={"x": 1.0}, innovations={"unknown": 1.0})
    with pytest.raises(ts.ResourceLimitError):
        model.check_data(
            index=index, data={"x": 1.0}, error_state={"y": state}, max_checks=3
        )


def test_iv_joint_null_supports_multiple_endogenous_regressors():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(300, 4))
    d = z[:, :2] + rng.normal(size=(300, 2))
    y = d @ np.array([2.0, -1.0]) + rng.normal(size=300)
    fit = ts.fit_linear(y, d, instruments=z)
    diagnostic = iv_diagnostics(
        fit,
        endogenous=fit.sample.names,
        null=dict(zip(fit.sample.names, [2.0, -1.0])),
        covariance="HC0",
        correction=True,
    )
    assert len(diagnostic.first_stage) == 2 and diagnostic.anderson_rubin.degrees == (
        4,
    )
    with pytest.raises(ts.ModelValidationError):
        iv_diagnostics(fit, endogenous=fit.sample.names, null={"coefficient_1": 2.0})
    restricted = ts.fit_linear(
        y, d, instruments=z, restrictions=(np.array([[1.0, 0.0]]), np.array([2.0]))
    )
    with pytest.raises(ts.ModelValidationError, match="restrictions"):
        iv_diagnostics(restricted, endogenous=("coefficient_2",))


def test_iv_hac_requires_contiguous_dates_and_explicit_valid_policies():
    fit = iv_fit()
    periods = tuple(
        ts.Calendar.fixed(4).period((2000, 1)).shift(2 * j)
        for j in range(len(fit.residuals))
    )
    fit = replace(fit, sample=replace(fit.sample, periods=periods))
    with pytest.raises(ts.ModelValidationError, match="contiguous"):
        iv_diagnostics(fit, endogenous=("coefficient_3",), covariance="HAC", lags=1)
    for options in (
        {"rank_rtol": 0},
        {"rank_rtol": np.nan},
        {"correction": True},
        {"lags": -1},
    ):
        with pytest.raises(ts.ModelValidationError):
            iv_diagnostics(fit, endogenous=("coefficient_3",), **options)
    ar_fit = ts.fit_linear(
        fit.sample.response,
        fit.sample.design,
        instruments=fit.sample.instruments,
        error=ts.ErrorSpec(order=1),
    )
    with pytest.raises(ts.ModelValidationError, match="AR"):
        iv_diagnostics(ar_fit, endogenous=("coefficient_3",))


def test_zero_variance_first_stage_is_explicitly_unavailable():
    fitted = ts.fit_linear(np.ones(20), np.ones((20, 1)), instruments=np.ones((20, 1)))
    diagnostic = iv_diagnostics(fitted, endogenous=("coefficient_1",))
    assert diagnostic.strength["coefficient_1"].reference == "unavailable"
    assert diagnostic.first_stage["coefficient_1"].method == "ols"


@pytest.mark.parametrize("covariance", ["homoskedastic", "HC0", "HAC"])
@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_perfect_first_stage_retains_fit_without_roundoff_significance(
    covariance, scale
):
    rng = np.random.default_rng(2026)
    z = rng.normal(size=160) * scale
    x = np.column_stack([np.ones(len(z)), z])
    fit = ts.fit_linear(2 + 3 * z + rng.normal(size=len(z)) * scale, x, instruments=x)
    diagnostic = iv_diagnostics(
        fit,
        endogenous=("coefficient_2",),
        covariance=covariance,
        lags=2 if covariance == "HAC" else 0,
        null={"coefficient_2": 3.0},
    )
    first = diagnostic.first_stage["coefficient_2"]
    np.testing.assert_allclose(first.fitted, z, rtol=1e-6, atol=1e-20)
    assert diagnostic.partial_r_squared["coefficient_2"] == pytest.approx(1.0)
    statistic = diagnostic.strength["coefficient_2"]
    assert (
        statistic.reference == "unavailable"
        and np.isnan(statistic.statistic)
        and np.isnan(statistic.pvalue)
    )
    assert "perfect prediction" in diagnostic.strength_unavailable["coefficient_2"]
    assert diagnostic.anderson_rubin.reference in {"F", "chi2"}
    assert np.isfinite(diagnostic.anderson_rubin.statistic)


@pytest.mark.parametrize("covariance", ["homoskedastic", "HC0", "HAC"])
@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_near_perfect_first_stage_with_real_residual_variation_remains_testable(
    covariance, scale
):
    rng = np.random.default_rng(304)
    z = rng.normal(size=160)
    x = z + 1e-5 * rng.normal(size=len(z))
    instruments = np.column_stack([np.ones(len(z)), z])
    fit = ts.fit_linear(
        (1 + 2 * x + rng.normal(size=len(z))) * scale,
        np.column_stack([np.ones(len(z)), x * scale]),
        instruments=instruments,
    )
    diagnostic = iv_diagnostics(
        fit,
        endogenous=("coefficient_2",),
        covariance=covariance,
        lags=2 if covariance == "HAC" else 0,
    )
    assert diagnostic.partial_r_squared["coefficient_2"] < 1
    assert diagnostic.strength["coefficient_2"].reference in {"F", "chi2"}
    assert np.isfinite(diagnostic.strength["coefficient_2"].statistic)
    assert not diagnostic.strength_unavailable


@pytest.mark.parametrize("covariance", ["homoskedastic", "HC0", "HAC"])
@pytest.mark.parametrize("offset", [0.0, 1e8])
@pytest.mark.parametrize("noise", [0.0, 1e-6])
def test_first_stage_uses_control_adjusted_variation_not_high_level(
    covariance, offset, noise
):
    z = np.arange(20.0)
    u = np.tile([1.0, -1.0], 10)
    x = z + noise * u + offset
    design = np.column_stack([np.ones(20), x])
    instruments = np.column_stack([np.ones(20), z])
    fit = ts.fit_linear(2 * x + np.sin(z), design, instruments=instruments)
    diagnostic = iv_diagnostics(
        fit,
        endogenous=("coefficient_2",),
        covariance=covariance,
        lags=2 if covariance == "HAC" else 0,
        null={"coefficient_2": 2.0},
    )
    first = diagnostic.first_stage["coefficient_2"]
    assert np.isfinite(first.coefficients).all()
    assert np.isfinite(diagnostic.partial_r_squared["coefficient_2"])
    if noise:
        assert diagnostic.strength["coefficient_2"].reference in {"F", "chi2"}
        assert np.isfinite(diagnostic.strength["coefficient_2"].statistic)
        assert not diagnostic.strength_unavailable
        centered = x - x[0]
        expected_residual = (
            centered
            - instruments @ np.linalg.lstsq(instruments, centered, rcond=None)[0]
        )
        np.testing.assert_allclose(first.residuals, expected_residual, atol=1e-13)
    else:
        assert diagnostic.strength["coefficient_2"].reference == "unavailable"
        assert np.isnan(diagnostic.strength["coefficient_2"].statistic)
        assert "perfect prediction" in diagnostic.strength_unavailable["coefficient_2"]
    assert diagnostic.anderson_rubin.reference in {"F", "chi2"}
    assert np.isfinite(diagnostic.anderson_rubin.statistic)


@pytest.mark.parametrize("covariance", ["homoskedastic", "HC0", "HAC"])
def test_anderson_rubin_is_invariant_to_a_nuisance_intercept_offset(covariance):
    rng = np.random.default_rng(815)
    z = rng.normal(size=80)
    x = z + 0.3 * rng.normal(size=80)
    design = np.column_stack([np.ones(80), x])
    instruments = np.column_stack([np.ones(80), z])
    y = 2 * x + 0.5 * rng.normal(size=80)
    tests = []
    for offset in (0.0, 1e8):
        fit = ts.fit_linear(y + offset, design, instruments=instruments)
        result = iv_diagnostics(
            fit,
            endogenous=("coefficient_2",),
            covariance=covariance,
            lags=2 if covariance == "HAC" else 0,
            null={"coefficient_2": 2.0},
        )
        assert result.anderson_rubin.reference in {"F", "chi2"}
        tests.append(result.anderson_rubin.statistic)
    np.testing.assert_allclose(tests[0], tests[1], rtol=1e-6, atol=1e-8)
