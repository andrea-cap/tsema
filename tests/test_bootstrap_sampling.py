"""Original seeded resampling oracles and explicit draw-family properties."""

import numpy as np
import pytest

from tsema import (
    ConvergenceError,
    ErrorSpec,
    ModelValidationError,
    bootstrap_parameters,
    fit_linear,
    sample_shocks,
)

pytestmark = pytest.mark.requirement("PM-020", "PM-021", "PM-029", "PM-030")


@pytest.mark.parametrize("interval", ["percentile", "basic"])
def test_gaussian_intercept_bootstrap_matches_draw_by_draw_oracle(interval):
    n, samples = 16, 120
    fit = fit_linear(2 + np.tile([-1.0, 1.0], n // 2), np.ones((n, 1)))
    expected = fit.coefficients[0] + np.random.default_rng(53).normal(
        scale=np.sqrt(fit.variance), size=(samples, n)
    ).mean(axis=1)
    out = bootstrap_parameters(
        fit, samples=samples, rng=np.random.default_rng(53), interval=interval
    )
    np.testing.assert_allclose(out.draws[:, 0], expected, atol=1e-14)
    limits = np.quantile(expected, [0.025, 0.975])
    if interval == "basic":
        limits = 2 * fit.coefficients[0] - limits[::-1]
    np.testing.assert_allclose(out.intervals[0], limits)
    assert out.standard_errors[0] == pytest.approx(np.std(expected, ddof=1))
    assert not out.failures
    via_method = fit.bootstrap(
        samples=samples, rng=np.random.default_rng(53), interval=interval
    )
    np.testing.assert_array_equal(via_method.draws, out.draws)
    with pytest.raises(ValueError):
        out.draws.setflags(write=True)


def test_bootstrap_restrictions_ar_history_and_failure_collection():
    rng = np.random.default_rng(91)
    x = np.column_stack([np.ones(30), np.linspace(-1, 1, 30)])
    fit = fit_linear(
        x @ [1, 1] + rng.normal(scale=0.2, size=30), x, restrictions=([[1, 1]], [2])
    )
    out = bootstrap_parameters(fit, samples=20, rng=np.random.default_rng(5))
    np.testing.assert_allclose(out.draws.sum(axis=1), 2, atol=1e-12)
    ar = fit_linear([5, 6, 3, 6, 5], np.ones((5, 1)), error=ErrorSpec(order=1))
    boot = bootstrap_parameters(
        ar, samples=12, rng=np.random.default_rng(6), failure="collect"
    )
    assert boot.names == ("coefficient_1", "ar[1]")
    assert len(boot.draws) + len(boot.failures) == 12

    def fail(rng, result):
        raise ConvergenceError("declared refit failure")

    collected = bootstrap_parameters(
        fit, samples=3, rng=np.random.default_rng(1), refit=fail, failure="collect"
    )
    assert collected.draws.shape == (0, 2) and np.isnan(collected.intervals).all()
    with pytest.raises(ConvergenceError):
        bootstrap_parameters(fit, samples=3, rng=np.random.default_rng(1), refit=fail)


def test_iv_requires_an_explicit_generator_and_refit_dimensions():
    fit = fit_linear(
        [1.0, 3.0, 4.0, 7.0],
        np.column_stack([np.ones(4), np.arange(4)]),
        instruments=np.column_stack([np.ones(4), np.arange(4)]),
    )
    with pytest.raises(ModelValidationError, match="IV"):
        bootstrap_parameters(fit, samples=2, rng=np.random.default_rng(1))
    out = bootstrap_parameters(
        fit, samples=2, rng=np.random.default_rng(1), refit=lambda rng, r: r
    )
    assert out.draws.shape == (2, 2)
    with pytest.raises(ModelValidationError):
        bootstrap_parameters(
            fit,
            samples=2,
            rng=np.random.default_rng(1),
            refit=lambda rng, r: fit_linear([1, 2, 4], np.ones((3, 1))),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"samples": 1},
        {"samples": True},
        {"confidence_level": 1},
        {"confidence_level": True},
        {"interval": "bca"},
        {"failure": "skip"},
        {"memory_budget_bytes": 1},
    ],
)
def test_invalid_bootstrap_policy(kwargs):
    fit = fit_linear([1, 2, 4], np.ones((3, 1)))
    with pytest.raises(ModelValidationError):
        bootstrap_parameters(fit, rng=np.random.default_rng(1), **kwargs)


@pytest.mark.parametrize("method", ["random", "antithetic", "sobol"])
@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_draws_reproduce_advance_and_preserve_labels(method, distribution):
    kwargs = dict(periods=3, channels=2, method=method, distribution=distribution)
    rng = np.random.default_rng(71)
    a = sample_shocks(16, rng=rng, **kwargs)
    b = sample_shocks(16, rng=np.random.default_rng(71), **kwargs)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.values.shape == (16, 3, 2) and np.isfinite(a.values).all()
    assert not np.array_equal(sample_shocks(16, rng=rng, **kwargs).values, a.values)
    if method == "antithetic":
        np.testing.assert_array_equal(
            a.values[:8] + a.values[8:], 0 if distribution == "normal" else 1
        )
    with pytest.raises(ValueError):
        a.values.setflags(write=True)


def test_sobol_balance_and_normal_endpoint_policy():
    uniform = sample_shocks(
        8,
        channels=2,
        rng=np.random.default_rng(3),
        method="sobol",
        distribution="uniform",
        scramble=False,
    )
    for column in uniform.values[:, 0].T:
        np.testing.assert_array_equal(np.sort(np.floor(column * 8)), np.arange(8))
    with pytest.raises(ModelValidationError, match="endpoint"):
        sample_shocks(8, rng=np.random.default_rng(3), method="sobol", scramble=False)
    clipped = sample_shocks(
        8, rng=np.random.default_rng(3), method="sobol", scramble=False, endpoint="clip"
    )
    assert np.isfinite(clipped.values).all()


@pytest.mark.parametrize(
    "count,kwargs",
    [
        (3, {"method": "antithetic"}),
        (3, {"method": "sobol"}),
        (8, {"channels": 21202, "method": "sobol"}),
        (0, {}),
        (True, {}),
        (8, {"scramble": False}),
        (8, {"endpoint": "clip"}),
        (8, {"method": "bad"}),
        (8, {"memory_budget_bytes": 1}),
    ],
)
def test_invalid_draw_contract(count, kwargs):
    with pytest.raises(ModelValidationError):
        sample_shocks(count, rng=np.random.default_rng(3), **kwargs)
