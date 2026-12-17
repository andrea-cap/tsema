# Econometric estimation and regression diagnostics

Before choosing a numerical method, define the estimation sample, which
coefficients the model can identify and the criterion the estimator minimizes.
Two fits can agree on the coefficient estimates while giving different standard
errors. Comparing them also requires checking the observations used, the
residuals and the assumptions behind inference.

## Linear and instrumental-variable regression

Ordinary least squares (OLS) and two-stage least squares (2SLS) estimate equations
that are linear in the unknown coefficients. Regressors may still contain
nonlinear transformations of observed variables.

OLS minimizes the squared norm of `y - X beta`. An intercept is an explicit
column of `X`; missing observations are not silently removed from array fits.
Rank-revealing factorizations detect a rank-deficient regressor matrix without requiring
an explicit normal-equation inverse.

For 2SLS, the columns of `Q` form an orthonormal basis for the space spanned by
the instruments. The products `Q.T @ X` and `Q.T @ y` express the projected
regressors and response in that basis. TSEMA computes the covariance using
structural residuals `y - X @ beta` from the original regression. A numerical
rank check establishes whether the projected design has enough independent
directions to estimate the coefficients. Instrument exogeneity, strength and
causal interpretation require separate evidence.

Linear equality restrictions can be declared on a model's coefficients before
fitting it. For example, in `y = a + b*x + c*z`, you can fix the intercept with
`a = 1` or require equal slopes with `b - c = 0`. With `beta = [a, b, c]`, the
equal-slope restriction is the row `[0, 1, -1]` in `R` with a corresponding
value of `0` in `r`. The estimator searches among the coefficient vectors that
satisfy `R beta = r`. Each row of `R` specifies one equality. See how to
[declare a restriction in a model](../user-guide/estimation/linear-models.md#fit-a-restriction-with-ar-errors).

The coefficient vectors satisfying these equalities form the feasible affine
space. Writing `beta = beta0 + N theta`, with `beta0` satisfying the restrictions
and the columns of `N` forming an orthonormal basis for the null space of `R`,
keeps estimation and covariance in the same free parameterization. Polynomial
lag weights are another declared parameterization. Their expanded covariance is
obtained from the corresponding linear map.

If `d` is the free coefficient dimension, OLS residual degrees of freedom are
`n-d`. A fully fixed coefficient vector has zero coefficient covariance and
residual variance `SSE/n`. With AR order `p`, the effective residual degrees of
freedom are `n-p-d`.

## Polynomial distributed lags

A distributed lag allows an input `x` to contribute to the response over several
periods. With `q` terms, its contribution at time `t` is
`sum(beta[j] * x[t-j] for j in range(q))`. The weight `beta[0]` applies to the
current input and `beta[q-1]` to the input `q-1` periods earlier.

A polynomial distributed lag, also called an Almon lag, describes these weights
with a single polynomial. TSEMA places lag `j` at `s[j] = j / (q-1)` when `q > 1`,
so the first and last positions are 0 and 1. For a polynomial of degree `d`,
`beta[j] = sum(theta[r] * s[j]**r for r in range(d+1))`, where `theta[r]` is
the coefficient of power `r`. The degree must be less than `q`. Choosing
`d < q-1` reduces the number of coefficients to estimate and constrains how
the weights vary across lags. With `q = 1`, `s[0] = 0` and the only weight is
the constant `theta[0]`.

For example, four quarterly terms have positions `0`, `1/3`, `2/3` and `1`.
With a linear polynomial `0.6 - 0.3*s`, the weights are `0.6`, `0.5`, `0.4`
and `0.3`. The input contributes
`0.6*x[t] + 0.5*x[t-1] + 0.4*x[t-2] + 0.3*x[t-3]` to the equation. Two
polynomial coefficients determine all four weights.

Each weight is linear in the polynomial coefficients. If `B[j, r] = s[j]**r`,
then `beta = B @ theta` and the covariance of the estimated weights is
`B @ Cov(theta) @ B.T`. A restriction on an endpoint weight is also a linear
equality on `theta`. For example, requiring the last weight of a linear
polynomial to be zero gives `theta[0] + theta[1] = 0`, since its position is 1.

See the [distributed-lag guide](../user-guide/estimation/distributed-lags.md)
to fit a model and retrieve its lag weights and covariance.

## Observed samples and precision

Sample bounds and selection conditions determine which time-indexed observations
enter the fit. TSEMA evaluates the response, regressors and any instruments for
the selected dates. A missing value needed for one of these calculations raises
an error, even if the value belongs to a date outside the estimation sample.

For example, consider estimating `y = a + b*lag(x, 1)` using Q1 and Q3 of the
same year. The Q3 row uses `y` from Q3 and `x` from Q2. The Q1 row uses `y` from
Q1 and `x` from the previous year's Q4. Thus `y` in Q2 can be missing, provided
the selection condition does not need it, but `x` in Q2 is required. With AR(1)
disturbances, the selected dates must be contiguous. On Q1–Q3, the Q1 residual
provides the initial disturbance for computing the first innovation in Q2.

For `y = level + b*x` with a fixed `level`, the design column for `b` is `x`.
TSEMA extracts it from the equation. For example, with `level = 1e16` and
`x = 1`, subtracting `level` from the floating-point sum `level + x` gives
zero because the sum rounds to `level`. Extracting the column directly
preserves `x = 1`.

TSEMA evaluates the conditions needed to select a branch and then reads the
selected expression. If Q1 uses `x` and other quarters use `z`, the Q1 branch
does not require `z`. In `0*x`, multiplication still evaluates `x`, so a valid
value is required.

## Conditional autoregressive errors

An autoregressive error model allows a disturbance to depend on earlier
disturbances. For AR(1), `u[t] = phi*u[t-1] + innovation[t]`. A positive `phi`
means some of the previous period's disturbance carries into the current one.
For an AR model of order `p`, the recurrence uses `p` lagged disturbances.

TSEMA starts with an unfiltered OLS or 2SLS fit on the full sample. It estimates
the AR coefficients from the fitted residuals with no intercept, filters the
response and every regressor, and refits the equation. It repeats these steps
until convergence. For AR(1), the filter replaces each series `v[t]` with
`v[t] - phi*v[t-1]`. Applied to disturbances, this transformation produces
the innovations. Without instruments, least squares on the filtered data gives
the conditional feasible GLS estimate. With instruments, TSEMA applies 2SLS to
the filtered response and regressors, using the instrument policy described
below. The first `p` observations supply the starting history and are omitted
from the filtered fit. Exact stationary Gaussian maximum likelihood or a
stationary-distribution correction would handle those initial observations
differently.

For IV with AR errors, `ErrorSpec.instrument_policy="filtered"` applies the
same transformation to the instruments and is the default. With `"levels"`,
the instrument in the AR(1) example remains `z[t]` instead of
`z[t] - phi*z[t-1]`. Both choices use the same estimation dates and coefficient
restrictions. They impose different moment conditions because each uses a
different instrument against the filtered disturbance. The temporal exogeneity
assumptions of the application determine which choice is justified.

`ErrorSpec(convergence="joint")` is the default. Both the regression and AR
coefficients must pass the stopping check. For each component the rule is
`abs(new-old) <= atol + rtol * max(1, abs(old))`. The floor at one defines the
relative scale near zero. Defaults are `atol=1e-10`, `rtol=1e-8` and
`max_iterations=200`. Optional `ar_atol` and `ar_rtol` override the AR thresholds;
`None` inherits the corresponding regression threshold. Absolute tolerances
have coefficient units. For example, a regression slope expressed in dollars
and a unitless AR coefficient may warrant separate tolerances. A zero relative
tolerance selects an absolute-only rule. Each test needs at least one positive
tolerance.

`ErrorSpec(convergence="ar")` checks only the change in estimated AR
coefficients, starting with the second update. It can stop while the regression
coefficients are still moving, so its result can be a coarser approximation
to the joint fixed point. Both rules apply the same filter, coefficient
restrictions, instrument policy and sample selection. The returned coefficients,
innovations and covariance describe the final accepted update. Instability,
loss of identification and exhaustion of the iteration budget raise errors.

For a causal AR model, stationarity requires every root of
`1 - sum(phi[j]*z**j)` to have modulus greater than `1 + stationarity_margin`
under TSEMA's check. For AR(1) with `phi = 0.6`, a one-unit innovation contributes
`0.6` to the next disturbance and `0.36` to the one after that. The root is
`1/0.6`, and the effect decays over time.

A finite iteration budget and the stationarity policy remain explicit in
`ErrorSpec`. Results retain that effective policy in `error_spec`, every accepted
update in `history`, and the rule and update count in `diagnostics()` under
`ar_convergence` and `ar_iterations`. More iterations or smaller tolerances do
not prove statistical identification, global optimality or unbiased inference.

The default regression covariance treats the fitted AR coefficients as fixed
when calculating uncertainty for the regression coefficients. `LinearFit.ar`
contains AR point estimates. To estimate uncertainty for both sets of
coefficients jointly, use `infer_parameters(result, method="sandwich")`
with an explicit HAC bandwidth when needed.
See [joint parameter inference](parameter-inference.md) before interpreting
standard errors or p values.
`LinearFit.instrument_policy` and `diagnostics()["instrument_policy"]` identify
the IV-AR instrument policy. The property is None and diagnostics says
`"not_applicable"` for fits without IV-AR conditioning.

To report conditional R² in `summary()`, set `centered=True` or
`centered=False`. It is one minus the innovation sum of squares divided by
the filtered response's sum of squares. Centering measures that response
relative to its sample mean instead of zero. Gaussian information criteria
for IV fits are descriptive pseudo-criteria without a joint likelihood
interpretation.

## Stability tests and disturbance history for forecasting

Classical nested-model tests ask whether freeing coefficients improves the fit
enough to reject a simpler model. For example, a regression imposing `b = 0`
is nested in the same equation with `b` free. A Chow test asks whether the
coefficients are stable across a specified split in the sample. Exact classical
t and F inference requires the relevant distributional and sample assumptions.
TSEMA's classical Chow and nested tests reject IV or AR fits. Stability tests
with conditional or asymptotic reference distributions identify the inference
used. The researcher still needs to justify nesting and assumptions about
sample dependence.

For an equation `psi(y) = f + a + u`, `psi(y)` is the response expressed in
equation units, `f` is the systematic component and `a` is a deterministic
adjustment. The historical disturbance is `u = psi(y) - f - a`. With estimated
parameters this is a fitted residual. For AR(1), the innovation at time `t` is
the part of that disturbance left after subtracting `phi*u[t-1]`.

`FitResult.error_states()` uses the fitted disturbance history and estimation
policy. To condition a forecast on newer observations without re-estimating,
use `ErrorState.from_observations(..., adjustments=...)`. It reconstructs
disturbances with the same residual calculation used in simulation. An omitted
adjustment is zero. Supplied paths must cover the historical window with no
missing values. `stationarity_margin` has the same meaning as in `ErrorSpec`.
See how to [condition a forecast on disturbances](../user-guide/forecasting/forecasts.md#condition-a-forecast-on-disturbances).

See [the API](../api-reference/api.md) for exact defaults.

## Balanced SUR and shared coefficients

Seemingly unrelated regressions (SUR) estimate linear equations jointly while
allowing their disturbances to be correlated at the same date. For example,
consumption and investment equations may both respond to an unobserved shock in
one quarter. A balanced system uses the same dates for every equation. The
method assumes valid exogenous regressors and independence of the disturbance
vectors across dates.

At date `t`, stack the equations as `y_t = X_t @ beta + u_t`. Each equation's
regressor columns are aligned by coefficient name in the system-wide `beta`.
For example, two equations that use the same coefficient name for a slope
estimate one common slope. Global coefficient equalities use the same
`beta = beta0 + N @ theta` parameterization as restricted linear regression.

Generalized least squares (GLS) uses a supplied covariance matrix `Sigma` for
the disturbances across equations. Feasible SUR starts with identity weights,
then estimates `Sigma = E.T @ E / n`, where each row of `E` contains the
residuals for one date and `n` is the number of dates. It refits the coefficients
using this covariance. Optional iteration repeats both updates until the
coefficients and covariance meet their tolerances. The stopping check concerns
those updates. It supplies no guarantee of global convergence or instrument
validity.

TSEMA factors `Sigma = L @ L.T` and uses triangular solves to transform the
response and design along the equation axis at each date. This avoids forming
the full covariance across all dates. A column-scaled SVD checks identification
and returns parameter covariance in the original coefficient units. The
disturbance covariance estimate uses divisor `n` without a finite-sample
degrees-of-freedom correction. Parameter inference is conditional on the fitted
`Sigma` and has an asymptotic interpretation. A singular `Sigma` raises an error.

See the [guide to joint linear estimation](../user-guide/estimation/systems-and-nonlinear.md#joint-linear-estimation)
and the [linearmodels system-regression formulas](https://bashtage.github.io/linearmodels/system/mathematical-formula.html).

## Nonlinear least squares

Nonlinear least squares (NLS) estimates parameters that enter the regression
function nonlinearly. In `y = a * x**b + u`, estimating the exponent `b` makes
the problem nonlinear in the coefficients. For predictions `f(theta)`, the
objective is half the sum of squared differences between `f(theta)` and the
observed `y`, subject to any declared parameter bounds. Fitted residuals may
remain nonzero. Satisfying the optimizer's stopping criteria gives no guarantee
that the solution is the global minimum.

The model interface evaluates the declared equations, while the array interface
takes a prediction function and optionally a Jacobian. Both use the same
bounded fitting routine. The Jacobian `J` describes how predictions change
when each parameter changes. When TSEMA computes it numerically, the default
form of the step is `derivative_rtol * max(1, abs(theta[j]))`. The routine
compares predictions on both sides when possible and can use one side near a
bound. All prediction evaluations, including derivative probes, count toward
the evaluation budget.

TSEMA checks the rank of the final Jacobian for local identification. With
no active bounds, it computes the conventional covariance
`s² * inverse(J.T @ J)`, where `s² = SSE / (n-k)` and `k` is the parameter
count. It uses scaled SVD factors to obtain this result. The approximation
relies on local regularity and appropriate exogeneity and homoskedasticity
assumptions. When a bound is active, TSEMA leaves covariance unavailable because
the ordinary unconstrained normal approximation need not apply.

See the [nonlinear estimation guide](../user-guide/estimation/systems-and-nonlinear.md#estimate-a-nonlinear-parameter-and-inspect-its-effect),
[SciPy's least-squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
and [parametric bootstrap assumptions](parameter-inference.md#parametric-bootstrap).

## Durbin–Watson and gaps in the estimation sample

TSEMA computes Durbin–Watson from the fitted regression residuals, or from the
innovations after the initial conditioning periods in a fit with AR errors.
The statistic divides the sum of squared differences between consecutive values
by their sum of squares. If the time index contains Q1, Q2 and Q4, the change
from Q2 to Q4 spans two quarters. TSEMA reports the statistic as unavailable
and explains the gap in the summary. For arrays without a time index, it uses
the supplied row order. A zero sum of squares or fewer than two values also
makes the statistic unavailable.

A value near 2 is a descriptive benchmark. Whether a reported value supports
a formal test depends on the regression and its assumptions. In particular,
the usual Durbin–Watson critical values do not apply when the model includes a
lagged dependent variable.

## Instrument diagnostics

The first stage asks how well the instruments explain each endogenous regressor
after accounting for the included exogenous controls. Write the regression
design as `X = [W, D]`, where `W` contains the controls and `D` the endogenous
regressors. The full-rank instrument matrix `Z` spans the columns of `W` and
includes the excluded instruments. TSEMA regresses each column of `D` on `Z`
and compares its residual sum of squares `SSE_full` with `SSE_controls` from a
regression on `W` alone. Partial R² is `1 - SSE_full / SSE_controls`. If the two
sums of squares are 60 and 100, the excluded instruments explain 40% of the
sample variation left after the controls. If the controls already explain all
the sample variation in the endogenous regressor, `SSE_controls` is zero and
the partial R² is undefined.

The relevance test asks whether the excluded instrument coefficients are jointly
zero in that first stage. With `q = rank(Z) - rank(W)` excluded directions and
`n` observations, the classical reference distribution is `F(q, n-rank(Z))`.
The HC0 and Bartlett HAC versions use an asymptotic chi-square Wald statistic
with `q` degrees of freedom. HC0 assumes no serial covariance. HAC requires
an appropriate bandwidth and weak dependence. The first-stage statistic measures
relevance. Instrument validity needs a separate argument, and a single F cutoff
does not provide a universal threshold for strength under robust covariance.
See the [first-stage definitions](https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.results.FirstStageResults.diagnostics.html).

Anderson–Rubin tests a specified joint hypothesis `beta_D = b`. For example,
to test whether a single endogenous slope equals 2, the procedure regresses
`y - 2*D` on `Z` and tests whether the excluded instruments explain what remains
after accounting for `W`. With several endogenous regressors, `y - D @ b`
subtracts all their hypothesized contributions at once. The test can be used
with weak instruments because it does not divide by an estimated first-stage
effect. It still requires valid instrument moments and the assumptions for
the chosen reference distribution. The classical F version is exact under
the Gaussian homoskedastic assumptions, and the robust Wald versions are
asymptotic. The null concerns structural coefficients, separately from any
test of overidentifying restrictions. See Andrews and Stock (2005),
[Inference with Weak Instruments](https://stock.scholars.harvard.edu/publications/inference-weak-instruments).

These diagnostics apply to unrestricted 2SLS without estimated AR errors.
TSEMA reports relevance by endogenous regressor and tests the full vector in
Anderson–Rubin. Joint-rank strength diagnostics, effective F, subvector weak-IV
inference and automatic confidence-set inversion are outside this scope. A
confidence set would require testing candidate vectors and retaining the ones
the test does not reject. Coefficient sandwich inference serves a different
purpose by estimating uncertainty around the fitted coefficients.

When prediction is perfect to numerical precision or the test covariance is
singular, the test is reported as unavailable. The first-stage fit remains
available for inspection. For each auxiliary regression, `perfect_fit_rtol`
sets the residual norm tolerance relative to response variation left after the
included controls. If those controls span a constant, TSEMA removes a constant
offset for the calculation and restores it for reporting. This keeps a large
intercept from dominating the check. The threshold also accounts for floating-point
precision through half the norm of the input spacing and a solve-error bound
scaled by the matrix dimensions. The same procedure applies to the
Anderson–Rubin regression. It checks which residual variation is numerically
resolvable in the sample.

## Error-correction models

An error-correction model combines short-run changes with the previous period's
deviation from a long-run relation. In the equation below, `gap[t-1]` is the
deviation from the relation `y = beta*x`, and `delta_x[t]` is the change in `x`
since the previous period.

```text
gap[t-1] = y[t-1] - beta*x[t-1]
delta_y[t] = alpha*gap[t-1] + gamma*delta_x[t] + u[t]
```

`gamma` measures the contemporaneous short-run response to a change in `x`.
`alpha` measures the adjustment to the previous gap. With `alpha = -0.25`,
`x` fixed and no new disturbance, a gap of 4 falls by 1, leaving 3 for the next
period. The multiplier is `1 + alpha`, so the gap shrinks over time if
`abs(1 + alpha) < 1`. Larger systems require a system-level stability analysis.
Cointegration is a separate hypothesis about the stationarity of the long-run
combination when the individual series are nonstationary. The sign of `alpha`
alone cannot establish it.

The synthetic example calibrates `beta` and estimates `alpha` and `gamma`. The empirical
example instead estimates the long-run relation first and then conditions the
short-run fit on it. Its optional statsmodels diagnostics include unit-root and
Engle–Granger tests. These are example dependencies, not native TSEMA services;
TSEMA supplies neither unit-root nor Johansen tests. Estimated cointegrating
relations change asymptotic inference, and the adjustment coefficient's ordinary
p-value is not a cointegration test. Appropriate deterministic
terms, lag selection and weak exogeneity are substantive modelling choices.
See Engle and Granger (1987), *Co-integration and Error Correction:
Representation, Estimation, and Testing*, Econometrica 55(2), 251–276,
[DOI](https://doi.org/10.2307/1913236).

For complete examples see [IV diagnostics](../user-guide/estimation/linear-models.md#diagnose-instruments-and-test-a-weak-identification-robust-null)
and [error correction](../user-guide/estimation/error-correction.md).
