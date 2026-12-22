# Specify and solve models

<!-- executable-example -->

Use `Model` to keep equations, observations and solver settings together.
The standalone functions take these inputs explicitly and use the same
numerical services. They also let you reuse a prepared problem for further
calculations.

## Start with equation text

For simple models, import only `Model` and write one equation per line:

```python
from tsema import Model

model = Model.from_equations(
    """
    consumption = propensity * income
    income = consumption + spending
    """,
    inputs=("spending",),
    parameters={"propensity": 0.8},
)
result = model.solve(
    start=(2024, 1), end=(2024, 1), freq="Y", data={"spending": 20.0},
)
assert abs(result.trajectory["income"][0] - 100.0) < 1e-8
```

Equation outputs are endogenous variables. Supply one input as `inputs="income"`
or several as `inputs=("income", "spending")`. List other variables in `inputs`
and the coefficients to estimate in `estimate`. Use `parameters` for calibrated
values or bounds. TSEMA checks each name when you build the model. Set a parameter to `None` to leave it unvalued. Select it
for estimation or supply a value when solving. You can attach a `Dataset` to
the model or pass observations for an individual computation. Equation text
uses the same language as `.eq` files, including `lag()` and `lead()`.

`Model.from_equations()` builds the same validated `ModelSpec` as direct
declarations. Use `Model(ModelSpec(...))` or `Model.from_file()` for branches,
variable bounds and observation transformations. Configure estimation on the
model or in each fitting call; see [coefficient selection](../estimation/linear-models.md#select-coefficients-without-a-regression-declaration).

## Prepare a model for repeated analysis

`model.solve(...)` prepares and solves in one call. Use `model.prepare(...)`
when several calculations share the same horizon, observations and parameters:

```python
from tsema import solve

problem = model.prepare(
    start=(2024, 1), end=(2024, 1), freq="Y", data={"spending": 20.0},
)
solution = solve(problem, solver=model.solver)
assert abs(solution.trajectory["income"][0] - 100.0) < 1e-8
```

`prepare()` builds a reusable `PreparedProblem` from the inclusive horizon,
observations and parameter values. `solve()` computes the solution. Pass
`solver=model.solver` to use the settings stored on the model. You can reuse the
prepared problem to solve targets, measure sensitivities or run stochastic
experiments. Prepare a new problem when the horizon, data or parameters change.
See [simulation modes and data requirements](#choose-simulation-modes-and-supply-the-required-data).

## Choose simulation modes and supply the required data

Choose the information mode before solving:

| Mode | Lagged endogenous values inside the horizon |
|---|---|
| `dynamic` | Values from the solution path |
| `static` | Supplied observed values |
| `forecast` | Values from the solution path |

`dynamic` and `forecast` can solve endogenous leads inside the horizon jointly
with the current equations. Exogenous leads use supplied input values.
`static` rejects leads. References before the horizon require history, and
leads beyond it require terminal observations. AR disturbance propagation is
controlled separately by `error_policy`. The convenience method
`model.forecast()` propagates a supplied AR state or one obtained from a fit.
The [forward-looking example](../simulation/forward-looking.md) provides a
complete model, equations and CSV data with an endogenous lead.

For ordinary dynamic simulation, supply exogenous inputs on the horizon and the
required endogenous history or terminal observations. History can also be
required by response transformations such as percent change. Supply only the
endogenous observations the model actually reads, such as initial lags,
terminal values for leads and any observed fallback values. Static mode uses
observed endogenous lags inside the horizon. Fitting also uses observed
responses, and `error_policy="observed"` requires the observations used to
reconstruct disturbances.

Supply `adjustments` for deterministic equation-unit add-factors, `exogenized`
for imposed endogenous paths, and `initial` for numerical starting guesses.
A partial imposed path fixes only its covered periods. Ordinary observations
and numerical initial guesses do not impose a solution.

Configure `SolverOptions` for Newton, Gauss-Seidel or dogleg trust-region solving.
Each method checks residuals, numerical steps, domains and active branches.
For imposed values, the residual checks the imposed equality. See
[solver configuration and failure diagnosis](../simulation/solver-settings.md).

### Set the sample and data explicitly

- Supply either `start` and `end`, or an `index`. Endpoints are inclusive.
- For `Model` methods, `freq` may be omitted when the supplied series have one
  common calendar. An absent or mixed calendar requires an explicit choice.
- A mapping passed through `data` replaces `model.data` for that call. Include
  any required history and terminal observations.
- Fitting and solving return new results. They do not update stored data or
  calibrated parameter values. `solver` overrides settings for one call.

Regression bounds and conditions select the estimation sample. With AR errors
of order `p`, its first `p` observations supply the conditioning history and
are excluded from the effective sample for the filtered fit.

## Choose the interface for each task

| Task | Convenient interface | Explicit interface |
|---|---|---|
| Estimate a sample | `model.fit(start=..., end=...)` | `fit(model.spec, data, index=...)` |
| Prepare a solution horizon | `model.prepare(...)` | `prepare(model.spec, data, index=...)` |
| Solve | `model.solve(...)` | `solve(problem, solver=...)` |
| Forecast with estimates | `model.forecast(..., fit_result=fitted)` | Prepare with fitted parameters and explicit AR states, then solve |
| Check input coverage | `model.check_data(...)` | `check_inputs(model.spec, data, index=...)` |
| Calculate coefficient uncertainty | `result.infer(...)` | `infer_parameters(result, ...)` |
| Display estimates | `result.summary(...)` | `summarize_fit(result, ...)` |
| Combine named series | `dataset.combine(names, ...)` | `combine_series(series, ...)` |
| Select the first available value | `dataset.coalesce(names, ...)` | `coalesce_series(series, ...)` |

## Continue by task

- [Select coefficients and read results](../estimation/linear-models.md#select-coefficients-without-a-regression-declaration).
- [Declare a sample and supply data](#set-the-sample-and-data-explicitly).
- [Check forecast inputs and choose error states](../forecasting/forecasts.md).
- [Combine and exchange observations](../time-series/data-preparation.md#combine-and-transport-observations).
