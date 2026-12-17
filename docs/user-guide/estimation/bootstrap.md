# Construct bootstrap intervals for regression coefficients

<!-- executable-example -->

A **bootstrap** approximates the sampling uncertainty of estimated coefficients
under a specified data-generating process. In this example, each replication
generates a new response and refits the same regression.

## Bootstrap a simple mean

With an intercept-only regression, the estimated coefficient is the sample mean.
Here the mean of 1, 2, 4 and 5 is 3.

```python
import numpy as np
from tsema import fit_linear

estimated = fit_linear([1, 2, 4, 5], np.ones((4, 1)))
assert abs(estimated.coefficients[0] - 3) < 1e-12
bootstrap = estimated.bootstrap(
    samples=32, rng=np.random.default_rng(17), confidence_level=0.95,
)
assert bootstrap.draws.shape == (32, 1)
assert not bootstrap.failures
print(bootstrap.intervals)
```

The default bootstrap generates Gaussian errors for the same fixed regressor
matrix and refits the coefficient. `intervals` contains lower and upper bounds
for each coefficient. We use 32 draws to keep the example short. The seed makes
the example repeatable within the same numerical environment.

The fixed-design assumption matters. With a lagged dependent variable, the
design must be rebuilt from each simulated response. With IV, the bootstrap must
generate and refit the complete instrumental-variable design. See the
[refit options](#parametric-bootstrap).

To study how uncertain inputs affect simulated outputs, see
[stochastic experiments](../scenario-analysis/stochastic-experiments.md).

## Parametric bootstrap

`linear_fit.bootstrap(rng=generator, samples=1000)` delegates to
`bootstrap_parameters` with the same arguments. The default simulates Gaussian
innovations for a fixed exogenous design, conditions on the initial AR
disturbances, and refits using the original restrictions and AR settings.
Select `interval` (`"percentile"` or `"basic"`), `confidence_level` and `failure`
(`"raise"` or `"collect"`) and a memory budget explicitly when needed.
Percentile intervals use quantiles of the refitted coefficients. Basic
intervals reflect those quantiles about the original estimate.

The default procedure assumes a fixed, exogenous design. For lagged responses
or IV, provide `refit(rng, original_fit)` to generate the response, regressors,
instruments and histories that your design requires. TSEMA rejects an IV fit
without this callback. For a fit with lagged responses, the caller must choose
the callback explicitly. Return a `LinearFit` with the same parameter ordering
and dimensions. You can use `fit` or `fit_linear` inside the callback.

The result records successful draws, the index and message of each collected
failure, the interval method and a fingerprint of the initial generator state.
TSEMA attempts each replication once and uses successful refits to calculate
marginal percentile or basic intervals. With fewer than two successes,
intervals and standard errors are unavailable.
Check whether failures concentrate in particular draws before interpreting the
intervals. The supplied NumPy `Generator` advances during resampling.
