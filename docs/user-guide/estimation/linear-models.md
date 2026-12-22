# Estimate linear regressions: OLS, IV, restrictions and AR errors

<!-- executable-example -->

Two questions arise when facing a linear regression:
- Are the regressors related to the unobserved factors in the equation's error term?
- Does that error persist from one period to the next?

The first question concerns exogeneity and the second concerns serial dependence.

**Ordinary least squares (OLS)** estimates coefficients by minimizing the sum
of squared residuals. Use it as a starting point when the regressors can be
treated as exogenous. For example, in a regression of consumption on income,
estimating the income coefficient by OLS requires that income be uncorrelated
with the unobserved factors that enter the consumption equation's error term.

**Instrumental-variable regression (IV)** addresses endogeneity. If an omitted
factor affects both income and consumption and enters the error term, OLS may
give inconsistent estimates of the equation's coefficients. Two-stage least
squares (2SLS) uses variation in the endogenous regressors explained by the
instruments after accounting for the included exogenous regressors. An excluded
instrument must help explain the endogenous regressors and be uncorrelated with
the equation error. These are identification assumptions to justify for the
application.

**Regression with autoregressive (AR) errors** models persistence in what the
regressors leave unexplained. In an AR(1) specification, part of last period's
error carries into the current period, along with a new innovation. This can
change the coefficient estimates and lets a forecast carry forward the latest
estimated disturbance. In TSEMA, you can specify AR errors with either OLS or
IV, subject to the assumptions of the chosen specification. If you only need
inference that accounts for serial dependence under suitable assumptions, HAC
covariance is a separate choice that leaves the fitted coefficients unchanged.

In [TOML configurations and shared equation file](../../../examples/models/advanced-regression) there are two examples: the first fits a model with an endogenous
regressor, using 2SLS. The second fits a model with AR(1) errors and a fixed
intercept, then uses robust inference and forecasts conditional on the estimated
disturbance history.

## Estimator to select

| Statistical problem | Method or specification | TSEMA entry point |
|---|---|---|
| Exogenous regressors in a linear equation | OLS | `fit_linear(y, x)` for arrays, or `model.fit(...)` / `fit(...)` for model equations estimated separately |
| Endogenous regressors with valid instruments | 2SLS | `fit_linear(y, x, instruments=z)` for arrays, or a model regression with `method="iv"` and explicit instruments |
| Serial dependence represented by an AR process | OLS or IV with AR errors | Pass `ErrorSpec` as `error` to `fit_linear` or include it in `RegressionSpec` for a model fit |
| Linear equations with a common sample and shared coefficients or correlated errors | Joint linear estimation using feasible SUR or GLS with a supplied error covariance | `model.fit_system(...)` |
| Smooth equations nonlinear in the unknown coefficients | Nonlinear least squares | `model.fit_nonlinear(...)` |

For array regression, include an intercept column if wanted. `x` has shape
(observations, coefficients). `instruments=z` selects 2SLS; `z` must include the
included exogenous regressors and intercept. Numerical rank is checked, but
exogeneity and instrument strength remain statistical assumptions.

For ordinary model OLS, use [tuple/map coefficient selection](#select-coefficients-without-a-regression-declaration).
IV, AR, restrictions and equation-specific samples require explicit regression settings.

Pass coefficient equalities as `(R, r)` for `R @ beta = r`. Model regressions
name their `LinearRestriction` declarations. Polynomial lag terms use a
`LagBasis`; `LinearFit.expanded_lag` returns ordinary lag weights and covariance.
Unknown or nonfinite required inputs and rank-deficient regression matrices
raise an error; observations are not silently dropped or coefficients regularized.

Equation-by-equation fits cannot estimate one parameter separately in multiple equations.
Use [joint or nonlinear estimation](systems-and-nonlinear.md) when appropriate.

## Declare an instrumental-variable regression

Save these files in your working directory. The coefficient `a` is the
intercept and `b` is the slope on `in`. The instrument list includes a
constant for the intercept.

**`iv.toml`**:

```toml
name = "instrumental-variables"
equation_files = ["regression.eq"]

[[variables]]
name = "in"
role = "exo"

[[variables]]
name = "z"
role = "exo"

[[regressions]]
equation = "out"
estimate = ["a", "b"]
method = "iv"
instruments = ["1", "z"]
```

Each entry in `instruments` is a mathematical expression that produces one
column of the instrument matrix. `"1"` supplies a column of ones for the
intercept; it is not a series name, and the instrument constant is not added
automatically. Instruments may also be transformed, for example:

```toml
instruments = ["1", "lag(z, 1)", "z**2"]
```

Here we use the constant, the previous observation of `z` and its
square. Expressions such as `log(z)` or `z * w` are also supported when the
referenced series are declared and supplied. Transformations must respect their
mathematical domains (`z > 0` for `log(z)`), and lags require the corresponding
history. Use the same expression syntax as the equations, including
`lag(z * w, 1)` to lag an entire expression. Transforming a variable does not
establish its instrument validity or relevance.

The runnable example below retains the original `instruments = ["1", "z"]` specification.

**`regression.eq`**:

```text
out = a + b * in
```

Here the input is correlated with the equation disturbance; `z` is generated
independently of that disturbance and contributes to the input. The file role
`exo` means supplied to the equation, not a guarantee of statistical exogeneity.
Control relevance and exogeneity remain modelling assumptions.

```python
import numpy as np
from tsema import Dataset, Model, PeriodIndex, Series

rng = np.random.default_rng(41)
n = 256
# Generate the instrument independently of the equation disturbance.
z = rng.normal(size=n)
disturbance = rng.normal(size=n)
# The shared disturbance makes x endogenous, and z helps predict x.
x = z + 0.8 * disturbance + 0.1 * rng.normal(size=n)
y = 1 + 2 * x + disturbance
observations = Dataset({
    "in": Series(x, start=(2000, 1), freq="Q"),
    "out": Series(y, start=(2000, 1), freq="Q"),
    "z": Series(z, start=(2000, 1), freq="Q"),
})
# The TOML names the instruments, the dataset supplies the values of z.
iv = Model.from_file("iv.toml")
fitted_iv = iv.fit(data=observations, index=observations["in"].index)

# Compute a reference 2SLS estimate with NumPy on the same sample.
design = np.column_stack([np.ones(n), x])
instruments = np.column_stack([np.ones(n), z])
# Use the QR basis to express the design and response in instrument space.
q, _ = np.linalg.qr(instruments)
oracle = np.linalg.lstsq(q.T @ design, q.T @ y, rcond=None)[0]
np.testing.assert_allclose(
    [fitted_iv.parameters["a"], fitted_iv.parameters["b"]], oracle, atol=1e-10,
)
```

The QR calculation checks the 2SLS algebra independently. Finite-sample estimates
need not equal the generating coefficients 1 and 2. Numerical rank checks cannot
establish instrument validity or a causal interpretation.

## Fit a restriction with AR errors

In this second experiment the input is generated independently of the errors.
The fit fixes the intercept `a` at 1 and estimates the slope `b` and the AR coefficient.
Save a second configuration; it reuses `regression.eq`.

**`ar.toml`**:

```toml
name = "restricted-ar-regression"
equation_files = ["regression.eq"]

[[variables]]
name = "in"
role = "exo"

[[restrictions]]
name = "known_intercept"
coefficients = { a = 1.0 }
equals = 1.0

[[regressions]]
equation = "out"
estimate = ["a", "b"]
method = "ols"
restrictions = ["known_intercept"]
error = { order = 1, max_iterations = 300, convergence = "joint", atol = 1e-10, rtol = 1e-8 }
```

```python
rng = np.random.default_rng(9)
x = rng.normal(size=n)
innovations = rng.normal(scale=0.2, size=n)
# Start the disturbance at zero and propagate it into the next quarter.
u = np.zeros(n)
for t in range(1, n):
    u[t] = 0.6 * u[t - 1] + innovations[t]
observed_ar = Dataset({
    "in": Series(x, start=(2000, 1), freq="Q"),
    "out": Series(1 + 2*x + u, start=(2000, 1), freq="Q"),
})
ar_model = Model.from_file("ar.toml")
index = observed_ar["in"].index
fitted = ar_model.fit(data=observed_ar, index=index)
equation_fit = fitted.equations["out"]
# The intercept is fixed and the first quarter conditions the AR fit.
assert abs(fitted.parameters["a"] - 1.0) < 1e-12
assert equation_fit.error_spec.order == 1
assert equation_fit.innovations.shape == (n - 1,)
assert abs(equation_fit.ar[0]) < 1
assert ar_model.spec.parameters[0].value is None
```

The first row conditions the AR recurrence and is excluded from the effective
sample. Include this row in the supplied data; TSEMA does not fetch earlier data
automatically. Stationarity and convergence are checked, but the fitted AR
coefficient is not expected to equal 0.6 exactly. The fixed intercept has no
freely estimated uncertainty.

## Inspect conditional and joint uncertainty

```python
# Estimate joint covariance for the regression and AR coefficients.
inferred = fitted.infer(method="sandwich", lags=4, correction=True)
assert inferred["out"].covariance.shape == (3, 3)
assert equation_fit.covariance.shape == (2, 2)
summary = fitted.summary(inference=inferred, centered=True)
assert summary.equations["out"].effective_observations == n - 1
```

By default, TSEMA computes the covariance of the regression coefficients `a`
and `b` while treating the estimated AR coefficient as fixed. Calling
`fitted.infer(method="sandwich", ...)` returns a separate covariance matrix for
all three coefficients. It accounts for uncertainty in the AR estimate and
how it relates to uncertainty in the regression coefficients. The covariance
stored in the original fit is still available.

With `lags=4`, the sandwich calculation uses heteroskedasticity and
autocorrelation consistent (HAC) covariance with Bartlett weights on
autocovariances up to four quarters apart. Four lags are an illustrative
choice made explicitly for this example. The resulting inference relies on
large-sample approximations for tests and confidence intervals.

## Forecast from the fitted disturbance history

```python
# Forecast three quarters from the fitted disturbance history.
horizon = PeriodIndex(index.calendar, index.last.shift(1), 3)
forecast = ar_model.forecast(
    index=horizon, data={"in": Series([0, 0, 0], index=horizon)}, fit_result=fitted,
)
# With zero inputs and innovations, the last disturbance decays geometrically.
expected = fitted.parameters["a"] + equation_fit.residuals[-1] * equation_fit.ar[0] ** np.arange(1, 4)
np.testing.assert_allclose(forecast.trajectory["out"].values, expected, atol=1e-9)
```

Future endogenous observations are not supplied. With zero future innovations,
the last fitted disturbance decays through the AR recurrence. These are
conditional deterministic forecasts, not prediction intervals. If newer
observations become available, reconstruct the error state explicitly as
described in the [forecasting guide](../forecasting/forecasts.md#condition-a-forecast-on-disturbances).

Continue with [polynomial distributed lags](distributed-lags.md) for a
multi-period input response. For IV-AR filtering choices and other restrictions,
see [AR options](#configure-ar-errors-and-iv-moments) and the
[statistical explanation](../../concepts-and-methods/estimation.md).

## Configure AR errors and IV moments

```python
from tsema import ErrorSpec

precise = ErrorSpec(
    order=2, convergence="joint", max_iterations=300,
    atol=1e-10, rtol=1e-8, ar_atol=1e-12, ar_rtol=1e-10,
)
levels = ErrorSpec(order=2, instrument_policy="levels")
```

Pass `error=precise` to `fit_linear`, or put it in `RegressionSpec` for a model
fit. Supply the p conditioning observations inside the declared sample. AR masks
must leave contiguous observations. Residuals include the conditioning rows;
conditional innovations do not.

- `convergence="joint"` requires stable coefficient and AR updates; it is the default.
- `convergence="ar"` stops when the changes in the AR coefficients between
  successive iterations fall within their tolerances, even if the regression
  coefficients are still changing.
- `ar_atol`/`ar_rtol` override AR thresholds; None inherits `atol`/`rtol`.
- IV-AR `instrument_policy="filtered"` filters instruments with the AR filter.
  `"levels"` uses their original levels after omitting the conditioning rows.
  Levels requires IV with positive AR order; the policies use different moments.

Inspect `error_spec`, `history`, `instrument_policy` and `diagnostics()` on the
returned equation fit. The [estimation explanation](../../concepts-and-methods/estimation.md)
defines the sample, stopping rule and stationarity checks.

## Inspect uncertainty and diagnostics

For conditional versus joint coefficient covariance, use the
[uncertainty example](#inspect-conditional-and-joint-uncertainty).
`method="sandwich", lags=0` selects HC0; a positive bandwidth selects Bartlett
HAC. The [inference assumptions](../../concepts-and-methods/parameter-inference.md)
explain the covariance and finite-sample correction.

`result.summary(centered=True)` requests centered R-squared. Array and fitted
model results retain their samples for subsequent diagnostics. Available tests
include `coefficient_tests`, `nested_model_test`, `chow_test`,
`predictive_stability_test` and `coefficient_stability_test`.
Exact classical F tests require their OLS/Gaussian assumptions and caller-verified
nesting. For AR predictive stability use `inference="conditional_asymptotic"`
with observed `history=(y0, x0)`; this is not an exact F test. IV information
criteria are descriptive pseudo-criteria, not a joint structural likelihood.

## Select coefficients without a regression declaration

Declare coefficients once when building the model. Here `c` is calibrated,
while `fit()` estimates `a` and `b`. The bound applies to `b`.

```python
from tsema import Model

response = Model.from_equations(
    "y = a + b*x + c*z", inputs=("x", "z"),
    estimate=("a", "b"),
    parameters={"c": 0.8, "b": {"bounds": (0, 1)}},
)
```

Linear estimators check bounds **after** fitting and raise `DomainError` if an
estimate lies outside the interval. They do not minimize the objective subject
to box constraints. For nonlinear least squares, `trf` and `dogbox` enforce
bounds during optimization. Supply initial values within the bounds.

For multiple equations use a mapping such as
`estimate={"consumption": ("a", "b"), "investment": ("c", "d")}`.
Omit identities. Each tuple must contain distinct names used by its equation.

You can still declare unvalued coefficients with `parameters={"a": None, "b": None}`
and select them later with `model.fit(estimate=("a", "b"), start=..., end=...)`.
A selection at fit time uses already declared names and overrides the model's
default for that call. Selecting a calibrated coefficient re-estimates it.
The original calibration remains available on the unchanged model.

Use `regressions=(RegressionSpec(...), ...)` for IV, AR errors, restrictions and
equation-specific samples. `estimate` and `regressions` cannot be combined.
If the model already stores regression declarations, omit both arguments to use
them or pass `regressions` for an explicit replacement. The shorthand rejects
stored declarations, including ordinary OLS, rather than discarding settings.
For equation-by-equation fits, models with coefficient restrictions require the explicit
route. Coefficients shared across equations require `fit_system` or a suitable
joint nonlinear estimator.

`fit_system(estimate={...})` uses the same selection syntax and permits shared
names; global equality restrictions remain effective. It also accepts explicit
`regressions` overrides. `fit_nonlinear` accepts a global tuple or an
equation-to-tuples mapping. For nonlinear maps, do not pass `equations` too;
list every shared estimated name in each equation that uses it. `initial`
must still provide exactly the selected parameters. Numerical and statistical
options remain those of the chosen estimator. The standalone services accept
the same arguments and perform the same normalization.

## Read results programmatically

Use `estimated.parameters` for named parameter values and
`estimated.summary().equations[name]` for sample and coefficient information.
Request `centered=True` or `False` when you want an R-squared. Read returned
fields rather than extracting values from the printed summary.

Equation-by-equation fits do not estimate cross-equation covariance. Use the
[inference options](#inspect-uncertainty-and-diagnostics) above. For heterogeneous
settings, infer each equation separately and pass the mapping to `FitResult.summary`.
See [inference assumptions](../../concepts-and-methods/parameter-inference.md).


## Diagnose instruments and test a weak-identification-robust null

For an unrestricted 2SLS equation without AR errors, call `iv_diagnostics` on its
`LinearFit`. `endogenous` names the coefficients multiplying econometrically
endogenous design columns; these are not the `endo`/`exo` model-variable roles.
All remaining design columns are declared included exogenous controls and must
lie in the instrument span.

```python
from tsema import fit_linear, iv_diagnostics

iv_rng = np.random.default_rng(83)
z = iv_rng.normal(size=(200, 2))
v = iv_rng.normal(size=200)
x_end = 0.4*z[:, 0] + 0.2*z[:, 1] + v
y_iv = 1 + 2*x_end + 0.7*v + iv_rng.normal(size=200)
iv_fit = fit_linear(y_iv, np.column_stack([np.ones(200), x_end]),
                    instruments=np.column_stack([np.ones(200), z]))
# Identify the coefficient on x_end and test whether it equals 2.
iv_check = iv_diagnostics(
    iv_fit, endogenous=("coefficient_2",), covariance="HC0",
    null={"coefficient_2": 2.0},
)
assert iv_check.strength["coefficient_2"].reference == "chi2"
assert 0 <= iv_check.partial_r_squared["coefficient_2"] <= 1
assert iv_check.anderson_rubin is not None
first_stage = iv_check.first_stage["coefficient_2"]
assert first_stage.fitted.shape == (200,)
```

First-stage results retain coefficients on original instruments, fitted values,
residuals and numerical samples. Their stored covariance is classical OLS;
`first_stage.infer(method="sandwich", ...)` gives robust coefficient inference.
The relevance statistics use the explicitly selected covariance: `homoskedastic`
reports a partial F; `HC0` or `HAC` reports Wald chi-square. Set the HAC
bandwidth with `lags`. A positive bandwidth requires consecutive periods when
the sample has a time index. `correction=True`
scales robust covariance by `n/(n-rank(Z))`. The partial R² removes included
exogenous controls from both the endogenous regressor and instruments.

The joint `null` must specify every endogenous coefficient. Anderson–Rubin tests
excluded-instrument effects in `y-X_endogenous*null` conditional on included
controls; it remains a valid joint null test under weak relevance when instrument
exogeneity and its covariance assumptions hold. Classical F is exact with
independent homoskedastic Gaussian structural errors; robust versions are
asymptotic. No automatic confidence-set inversion or subvector test is provided.
AR-error fits and coefficient restrictions are currently rejected explicitly.

If a regressor is perfectly predicted by the instruments to numerical precision,
its first-stage fit and defined partial R² remain available, but
`strength[name].reference` is `"unavailable"`, with NaN statistic/p-value and an
explanation in `strength_unavailable[name]`. The relative residual-norm threshold
is explicit in `perfect_fit_rtol` (default 100 machine epsilons); it scales with
the response variation after included controls are removed, rather than with the
response level. A constant offset is removed before fitting when it lies in the
included-control space; the reported fit is restored to the original units.
Input spacing and numerical-solve precision also bound the resolvable residual
variation, even when the user-relative margin is zero. This avoids assigning
numerical roundoff a significance interpretation without classifying an
observable small residual as perfect merely because its regressor has a large mean. A near-perfect first stage with residual variation
above that threshold still has a test. Anderson–Rubin uses a separate auxiliary
regression and remains testable when that regression is nondegenerate.

A robust Wald chi-square is not the classical partial F and has no universal
“greater than 10” cutoff. Marginal tests alone do not establish joint strength
with several endogenous regressors; no Kleibergen–Paap or effective-F statistic
is claimed. Neither relevance nor Anderson–Rubin proves instrument validity.
See [IV diagnostic assumptions](../../concepts-and-methods/estimation.md#instrument-diagnostics).
