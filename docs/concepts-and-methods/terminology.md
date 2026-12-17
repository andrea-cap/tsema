# Econometric terminology

TSEMA uses mostly a standard econometric and time-series terminology. API names sometimes
refer to computational roles rather than statistical assumptions; the distinctions
below matter when specifying and interpreting a model.

## Variables and estimation

| Term | Meaning in TSEMA |
|---|---|
| Dependent variable / response | The observed left-hand-side variable, possibly transformed, in a regression. The `response` array contains its estimation values. |
| Regressors / design matrix | The explanatory variables or their transformations; columns of the regression matrix `X`. An intercept is included only when declared. |
| `endo` / `exo` | Variables determined by the equation system / supplied to it. These roles alone do not establish statistical endogeneity or exogeneity relative to the disturbances. |
| IV instrument | A variable or expression used in instrumental-variable estimation, including two-stage least squares (2SLS), supplied through parameter `instruments`. Validity depends on the relevant exogeneity and relevance assumptions. |
| Policy instrument / control | An input or equation adjustment chosen in a scenario, target calculation or policy optimisation. Represented by `Control` and supplied through parameter `controls`. |
| Equation-by-equation estimation | Each equation is fitted separately. This does not assert independent disturbances across equations or estimate their cross-equation covariance. |
| Linear in parameters | Linear in the estimated coefficients, allowing a calibrated offset. Called *affine* in mathematical API descriptions. Regressors can include nonlinear transformations of observed variables. |
| Balanced system sample | Every jointly estimated equation uses the same selected observation periods; this is not a claim about a balanced panel dataset. |

## Disturbances, residuals and numerical errors

For an equation `psi(y[t]) = f[t] + a[t] + u[t]`, `u` is the stochastic disturbance
and `a` is a deterministic additive adjustment (an **add-factor**), both in equation
units. With estimated coefficients, `psi(y)-f-a` is a fitted residual, an estimate
of the disturbance. Under AR(p) errors, the **innovation** is
`epsilon[t] = u[t] - sum(phi[j]*u[t-j])`, the new disturbance entering that recurrence.
Regression residuals need not be zero.

A **solver residual** instead measures how closely a proposed path satisfies
the specified model, including its supplied disturbances, adjustments and imposed
values. A converged solution must satisfy the numerical tolerances. The API's
`IdentificationError` can report a rank deficiency in a regression, Jacobian or
control sensitivity matrix; a successful rank check does not establish economic
identification, valid instruments or a causal interpretation.

## Simulation, sensitivity and inference

- **Dynamic and static simulation:** both calculate endogenous values from the
  equations. Dynamic simulation uses previously calculated values for endogenous
  lags inside the solution horizon; static simulation uses supplied observations
  for those lags. Both need any required history before the horizon.
- **Boundary data and numerical starting guesses:** historical observations and
  terminal conditions supply values referenced outside the solution horizon.
  They are part of the mathematical problem. An initial numerical guess only
  starts the solver's search for a solution; it does not supply missing history
  or impose an endogenous path.
- **Conditional deterministic forecast:** a calculated future path for given
  coefficients, input paths and disturbance history. With zero future
  innovations, it traces the model without new random shocks. In a nonlinear
  model, this path need not equal the mean or median of stochastic forecasts.
- **Local sensitivity / marginal response:** how an output changes for a small
  change in an input or coefficient near a chosen baseline, usually expressed
  as a derivative. A scalar coefficient can affect every forecast period and
  still have a local sensitivity: "local" refers to nearby input/coefficient
  values, not a short time horizon. Global sensitivity analysis instead explores
  declared ranges or distributions of those values. TSEMA does not directly
  support global sensitivity analysis but can serve as the model-evaluation
  engine for an externally implemented analysis.
- **Structural impulse response:** the response over time to an identified
  structural shock. A simulated response becomes a structural impulse response
  only when the shock has the required economic interpretation and identifying
  assumptions; a numerical perturbation alone does not establish a causal effect.
- **Confidence and prediction intervals:** a coefficient confidence interval
  describes uncertainty about an unknown coefficient; a prediction interval
  describes uncertainty about a future observation. Separate intervals for each
  coefficient do not form a simultaneous confidence region for all coefficients.
  TSEMA's parameter intervals are not automatically forecast intervals.
- **Sources of uncertainty:** coefficient bootstrap approximates uncertainty in
  estimated coefficients under a declared data-generating and refitting scheme.
  Shock simulations instead vary declared inputs, equation adjustments or
  innovations. Each analysis includes only its specified uncertainty sources;
  simulated path quantiles are not automatically calibrated prediction intervals.

Time **support** refers to the indexed observation periods, not to the support of a
probability distribution; see [time indices and missing values](time-and-data.md).
Method-specific assumptions are given in [estimation](estimation.md),
[parameter inference](parameter-inference.md) and [forecasting](simulation-and-forecasting.md).
