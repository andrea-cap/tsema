# Simulate input shocks, equation adjustments and AR innovations

<!-- executable-example -->

This chapter starts with a one-period antithetic experiment, then uses a
dynamic model to compare correlated input shocks, equation adjustments and AR
innovations. Choose the [draw design](#explicit-random-antithetic-and-sobol-arrays)
and [quantile interpretation](#summarize-pointwise-trajectory-quantiles) for your task.

## Start with antithetic shocks

### Generate paired shocks

```python
import numpy as np
from tsema import sample_shocks

paired = sample_shocks(
    16, rng=np.random.default_rng(9), method="antithetic",
)
assert paired.values.shape == (16, 1, 1)
np.testing.assert_array_equal(paired.values[:8] + paired.values[8:], 0.0)
```

For normal shocks, the second half is the negative of the first. The array axes
are sample, period and channel. The design has eight independent pairs, with
dependent draws within each pair.

### Use the draws in an economic equation

The equation `y = 2*x` has one endogenous variable and one exogenous input.
An additive shock of 0.01 to `x` changes `y` by 0.02.

```python
from tsema import Dataset, Model, Series, run_experiment

paired_model = Model.from_equations(
    "y = 2*x", inputs=("x",),
    data=Dataset({"x": Series([1.0], start=(2024, 1), freq="Q")}),
)
paired_problem = paired_model.prepare(start=(2024, 1), end=(2024, 1))
paired_experiment = run_experiment(
    paired_problem, shocks={"exo": ("x",)}, samples=16,
    draws=0.01 * paired.values, covariance_mode="diagonal",
)
assert paired_experiment.successful == 16
np.testing.assert_allclose(paired_experiment.mean, [2.0], atol=1e-12)
```

The draws add to the baseline value of `x`. The mean matches the baseline up
to numerical precision because the equation is linear and the shocks cancel
in pairs. A nonlinear response can break that symmetry. The variance describes
dispersion across successful simulated paths.

## Set up the dynamic model

Start from the four files shown in the [what-if example](what-if.md#save-a-reusable-dynamic-model),
also bundled in [examples/models/scenarios](../../../examples/models/scenarios).
Place `macro.toml`, `macro.eq`, `history.csv` and `inputs.csv` in your working
directory. We will use the same model to distinguish three shock roles.

## Supply reproducible correlated shocks

The first channel changes the exogenous input (`exo`). The second changes the
additive equation term (`adjustment`), in equation units. The adjustment is
fixed within each solved path and varies across draws. The rows and columns of
the covariance matrix follow that channel order. Multiplication by the Cholesky
factor gives each normal draw the specified population covariance and preserves
the pairing.

```python
import numpy as np
from tsema import Model, run_experiment, sample_shocks

model = Model.from_file("macro.toml")
problem = model.prepare(start=(2024, 1), end=(2024, 4))
paired = sample_shocks(
    256, periods=4, channels=2, method="antithetic", rng=np.random.default_rng(17),
)
covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
draws = paired.values @ np.linalg.cholesky(covariance).T
experiment = run_experiment(
    problem, shocks={"exo": ("in",), "adjustment": ("out",)},
    samples=256, draws=draws, covariance_mode="diagonal", failure="collect",
)
assert experiment.successful == 256
assert not experiment.failures
np.testing.assert_allclose(experiment.mean, [4, 5, 5.5, 5.75], atol=1e-10)
assert experiment.variance.shape == (4,)
assert np.all(experiment.variance > 0)
```

The linear model's paired responses cancel around the baseline. The sample
variance can differ from its population counterpart. For an independent draw
design or scrambled quasi-Monte Carlo, see the
[sampling options](#explicit-random-antithetic-and-sobol-arrays).

`failure="collect"` records failed draws after the baseline solves successfully.
Inspect `failures` and `successful` before interpreting moments. With
`covariance_mode="diagonal"`, the result stores one variance per variable and
period. `"full"` also stores covariances between variable-period pairs. These
moments reflect the chosen shock channels with all coefficients held fixed.

## Distinguish an adjustment from an innovation

Now declare an AR(1) disturbance with coefficient 0.5 and zero prior disturbance.
This is an explicit conditioning assumption, separate from the endogenous history.

```python
from tsema import ErrorState, Series

state = ErrorState((0.5,), Series([0.0], start=(2023, 4), freq="Q"))
pulse = Series([1.0, 0.0, 0.0, 0.0], start=(2024, 1), freq="Q")
adjusted = model.solve(
    start=(2024, 1), end=(2024, 4),
    error_state={"out": state}, adjustments={"out": pulse},
)
innovated = model.solve(
    start=(2024, 1), end=(2024, 4),
    error_state={"out": state}, innovations={"out": pulse},
)
baseline = experiment.baseline.trajectory["out"].values
np.testing.assert_allclose(
    adjusted.trajectory["out"].values - baseline, [1, 0.5, 0.25, 0.125], atol=1e-10,
)
np.testing.assert_allclose(
    innovated.trajectory["out"].values - baseline, [1, 1, 0.75, 0.5], atol=1e-10,
)
```

The adjustment enters the equation once. The innovation also propagates through
the AR disturbance, in addition to the model's lagged endogenous response.
The same numeric pulse therefore produces a different path.

For stochastic innovations, declare the same AR state on the prepared problem
and use the `innovation` role:

```python
conditioned = model.prepare(
    start=(2024, 1), end=(2024, 4), error_state={"out": state},
)
innovations = run_experiment(
    conditioned, shocks={"innovation": ("out",)},
    samples=256, draws=0.1 * paired.values[:, :, :1], covariance_mode="diagonal",
)
np.testing.assert_allclose(innovations.mean, baseline, atol=1e-10)
assert innovations.successful == 256
```

See [sampling assumptions](../../concepts-and-methods/experiments.md) for
dependence and failed draws, and [coefficient bootstrap](../estimation/bootstrap.md)
for parameter uncertainty. Saving the actual draw array lets you reuse the same
shocks in another run or implementation.

## Explicit random, antithetic and Sobol arrays

```python
import numpy as np
from tsema import sample_shocks

draws = sample_shocks(
    256, periods=4, channels=2, method="sobol", distribution="normal",
    rng=np.random.default_rng(17),
)
assert draws.values.shape == (256, 4, 2)
```

Pass the array as `draws=draws.values` with `samples=256` in `run_experiment()`.
Array axes are sample, period and channel. `sample_shocks()` generates standard
normal or uniform coordinates. Apply any required covariance factor or quantile
transformation before passing them to the experiment. Choose either explicit
`draws` or Gaussian generation with `rng` and `covariance`. The independent-draw
standard error for a sample mean does not apply to the paired or Sobol designs.

Declare channels with `shocks={"exo": ("in",)}`. The other explicit
roles are `adjustment` and `innovation`; roles are never inferred from names.
A mapping supports joint roles and its insertion order fixes the channel order,
including the coordinates of supplied draws and covariance matrices. Values
must be nonempty tuples. `ShockSpec` and tuples of `ShockSpec` remain available
for reusable declarations and arbitrary interleaving of roles.

Antithetic designs require an even sample count. The second half negates normal
draws or complements uniform draws. Sobol designs require a power-of-two sample
count and `periods * channels <= 21201`. Scrambling is the default. Unscrambled Sobol
starts at zero, where the inverse normal CDF is infinite. For normal draws,
`endpoint="clip"` keeps the uniform coordinates between `eps/2` and `1-eps/2`,
where `eps` is machine epsilon. `sample_shocks()` returns immutable values and
the generation settings.

## Choose scalar or batched execution

Batch execution requires branch-free, identity-transformed equations that are
affine jointly in the endogenous values and inputs, and uses the Newton solver.
An experiment with `innovation` channels evaluates draws through the scalar path.

Experiments and policy search expose explicit execution settings:

| Setting | Requirement |
|---|---|
| `execution="auto"` | Exact affine batching when eligible, otherwise scalar execution |
| `execution="scalar"` | Evaluate candidates or draws one at a time. With warm starts, each successful solution initializes the next evaluation. |
| `execution="batch"` | Require proven global affinity and eligible policies; reject other problems |

Explicit initial guesses and warm starts use scalar execution. Auto mode also
falls back to scalar execution if the batch does not fit the memory budget.
See [initialization and continuation](../simulation/solver-settings.md#set-initial-guesses-warm-starts-or-a-continuation-path).

`covariance_mode="diagonal"` stores pointwise variances; `"full"` also stores
cross-output covariance. `retain=True` additionally stores paths. These choices
affect memory and returned information, not the supplied draws.

## Summarize pointwise trajectory quantiles

Retain paths when empirical quantiles are needed; streaming means and covariance
alone cannot recover them.

```python
from tsema import Model, run_experiment

quantile_model = Model.from_equations("y = 2*x", inputs=("x",))
quantile_problem = quantile_model.prepare(
    start=(2024, 1), end=(2024, 4), freq="Q", data={"x": 1.0},
)
quantile_run = run_experiment(
    quantile_problem, shocks={"exo": ("x",)}, samples=64,
    rng=np.random.default_rng(31), covariance=[[0.04]], retain=True,
    failure="collect", covariance_mode="diagonal",
)
quantiles = quantile_run.quantiles((0.05, 0.5, 0.95))
assert len(quantiles.rows) == 12
assert quantiles.metadata["successful"] == 64
assert quantiles.metadata["failed"] == 0
```

The report lists the shock channels and the number of successes and failures.
Here only `x` varies. Each quantile describes the successful draws at one date
for one variable, with the parameters and model assumptions fixed. These
pointwise quantiles do not address simultaneous coverage of the full path.
The baseline is available separately in `quantile_run.baseline`. If failures concentrate in
certain draws, the reported quantiles may describe a different distribution
from the one intended. Inspect `quantile_run.failures` before interpreting them.
Use the optional `to_frame(quantiles)` adapter for a DataFrame.
