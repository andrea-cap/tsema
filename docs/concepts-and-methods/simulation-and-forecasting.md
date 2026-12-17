# Simulation, forecasting and forecast evaluation

An equation system defines a relationship between endogenous paths and supplied
inputs. TSEMA constructs a residual system over the selected horizon; it does
not infer causal direction or economic identification from the assignment syntax.
Contemporaneous feedback loops and endogenous leads can couple unknowns across equations
and periods. A forward-looking model therefore generally requires solving the
horizon jointly rather than recursively evaluating each written equation.

## Observation and error units

An equation is `psi(y[t]) = f[t] + adjustment[t] + u[t]`. Supported dependent-variable transformations
are identity, log, exp, difference, percent change and log difference.
Temporal maps require observed or solved preceding levels. Errors and adjustments
are additive in equation units, not necessarily in the original variable units.
For a supplied path, `psi(y)-f-adjustment` gives the implied equation disturbances.
With estimated parameters these are fitted residuals, not observed true disturbances.
Innovations are the new disturbances entering the AR recurrence,
`epsilon[t] = u[t] - sum(phi[j]*u[t-j])`; they are not simply first differences.

A conditional equation has at most one active branch. Multiple active conditions
are ambiguous. With no active branch, an explicit observed fallback fixes that
coordinate; otherwise evaluation fails. Imposed endogenous values similarly
replace the defining equation residual with an equality to the supplied path.

## Information sets and boundaries

Dynamic mode reads solved endogenous lags inside the horizon and uses supplied
values for any required terminal references beyond it. Static mode reads
supplied observations for endogenous lags and rejects models with leads.
Both modes require any history referenced before the horizon. Ordinary observed levels
are not imposed solution values; `exogenized` declares an imposed path and replaces
the corresponding defining equation residual. See [observation and error units](#observation-and-error-units).

A terminal observation is a modelling assumption, not a numerical starting guess.
Changing it or extending the horizon changes the problem. Solving one truncated
horizon does not establish an infinite-horizon transversality condition or select
an economically preferred equilibrium. See the
[forward-looking example](../user-guide/simulation/forward-looking.md).

## Conditional deterministic forecasts

A fitted result supplies estimated parameters and available sample disturbance
histories. For `psi(y) = f + adjustment + u`, an AR state propagates `u` from its
conditioning history. Zero future innovations yield a deterministic conditional
path. With nonlinear equations or transformations, solving at zero innovations
generally differs from taking the expectation of stochastic solutions.

Forecasts do not automatically integrate over parameter uncertainty, future input
uncertainty or model misspecification. Coefficient confidence intervals and
successful-path experiment variances describe different objects; neither is an
automatic prediction interval. Use [experiments](experiments.md) for explicit
perturbation designs and [parameter inference](parameter-inference.md) for
coefficient uncertainty. Historical disturbance reconstruction is defined in
[estimation](estimation.md#stability-tests-and-disturbance-history-for-forecasting).

## Rolling-origin evaluation

At each origin `T`, estimate using only its available history, form forecasts for
`T+h` and score against separately declared actuals. Report errors by `h`.
Pooling horizons hides changes in predictability. Expanding and rolling windows define
different estimators. Overlapping forecast errors are dependent; descriptive
MAE/RMSE does not provide an independent-sample test of model superiority.
See Hyndman and Athanasopoulos,
[Forecasting: Principles and Practice](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation).

With observed future regressors the exercise is an ex-post conditional
simulation. With imposed regressors it assesses a scenario. Ex-ante evaluation
requires input forecasts, plans and boundary values available at `T`. Data labels
alone cannot establish publication availability: origin snapshots must account
for release delays and revisions. Future endogenous observations are never
legitimate initial conditions inside an ordinary forecast horizon.

For a reproducible procedure, see [quarterly backtesting](../user-guide/forecasting/backtesting.md).

## What solver convergence establishes

The solver accepts a path when its residuals and last step meet their tolerances
and, for conditional equations, the active branches are stable across the final
checks. The path also has to satisfy domains and imposed values. These checks
establish numerical acceptance for the specified problem. Global uniqueness,
stability under perturbation and statistical validity require separate analysis.
Initial guesses and continuation can change which equilibrium the solver finds.
See the [acceptance and differentiability criteria](numerical-methods.md).
