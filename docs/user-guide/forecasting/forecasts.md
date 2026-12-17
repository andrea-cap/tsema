# Check inputs and forecast from fitted models

<!-- executable-example -->

Fit a linear regression, read its coefficient estimates and R², and check the
inputs before forecasting. A second example shows which observations to keep
when the forecast equation uses a lagged response.

## Estimate and display the results

```python
from tsema import Dataset, Model, Series

model = Model.from_equations(
    "y = a + b*x", inputs=("x",),
    parameters={"a": None, "b": None},
    data=Dataset({
        "x": Series([-3, -1, 1, 3], start=(2010, 1), freq="Y"),
        "y": Series([-4, -1, 3, 8], start=(2010, 1), freq="Y"),
    }),
)
estimated = model.fit(
    start=(2010, 1), end=(2013, 1), estimate=("a", "b"),
)
summary = estimated.summary(centered=True)
print(summary)
assert abs(estimated.parameters["a"] - 1.5) < 1e-12
assert abs(estimated.parameters["b"] - 2) < 1e-12
```

The estimated intercept `a` is 1.5 and the slope `b` is 2.
The fitted line is `y = 1.5 + 2*x`. The printed summary identifies the sample,
coefficient uncertainty and the statistical convention being used. Exact
classical OLS intervals based on Student's t require, conditional on the design,
independent Gaussian errors with zero mean and a common variance. The four
observations here make the arithmetic easy to verify.

`centered=True` requests R² using the total variation around the response mean.
Read it directly from the equation summary.

```python
equation = summary.equations["y"]
assert equation.effective_observations == 4
assert equation.sample_start.label == (2010, 1)
assert abs(equation.diagnostics["r_squared"] - 80/81) < 1e-12
```

## Check and calculate a forecast

```python
future = {"x": Series([2, 3], start=(2014, 1), freq="Y")}
check = model.check_data(
    start=(2014, 1), end=(2015, 1), data=future,
    fit_result=estimated,
)
assert check.ready
forecast = model.forecast(
    start=(2014, 1), end=(2015, 1), data=future, fit_result=estimated,
)
assert abs(forecast.trajectory["y"][0] - 5.5) < 1e-8
assert abs(forecast.trajectory["y"][1] - 7.5) < 1e-8
assert model.data["y"].values.tolist() == [-4, -1, 3, 8]
```

The [coverage flags](#interpret-coverage-checks) distinguish inputs always
required from those needed only in a possible branch.

For a regression with AR errors, a forecast also needs a disturbance history.
Use the [disturbance conditioning instructions](#condition-a-forecast-on-disturbances)
when the estimation sample does not contain the latest observations.
For robust or joint coefficient uncertainty, see
[parameter inference](../../concepts-and-methods/parameter-inference.md).

## Condition a forecast on disturbances

For `psi(y) = f + adjustment + disturbance`, recover the historical disturbance
as `psi(y) - f - adjustment`. Use `ErrorState.from_observations()` with the
observations, fitted parameter mapping, AR coefficients and historical index.
If the historical equation includes known deterministic adjustments, pass them
as `adjustments`. Each supplied adjustment path must cover the historical index.

`model.forecast(..., fit_result=fitted)` uses the fit's sample disturbance
histories. With newer conditioning observations, pass reconstructed `error_state`
and `parameters=fitted.parameters` instead. Zero future innovations define a
deterministic path; in nonlinear models it need not equal expected output.

Use either `fit_result=fitted` or explicit `parameters` and `error_state`.

## Interpret coverage checks

`check.ready` is true when the check finds no unconditional input issues.
`check.complete` is true when there are no issues of either kind, including
potential requirements from conditional branches. `check.issues` lists the
names, periods and reasons. The check covers data for possible branches
without evaluating a candidate trajectory.

Unknown parameter names, incompatible calendars, supplied values outside their
declared parameter bounds and coefficient equalities violated by known values
raise validation errors. Missing parameter values appear as coverage issues.
The solver checks expression domains and convergence separately.

## Keep observed history when adding future inputs

A dynamic forecast uses observed lagged responses before the forecast starts
and solved responses within the horizon. Here only the 2023 Q4 value of `y`
and the two future values of `x` are required.

```python
history = Dataset({
    "x": Series([1, 2, 3], start=(2023, 2), freq="Q"),
    "y": Series([2, 3, 4], start=(2023, 2), freq="Q"),
})
dynamic = Model.from_equations("y = 0.5*lag(y, 1) + x", inputs=("x",), data=history)
forecast_data = Dataset({
    "y": history["y"].between((2023, 4), (2023, 4)),
    "x": Series([3, 3], start=(2024, 1), freq="Q"),
})
check = dynamic.check_data(start=(2024, 1), end=(2024, 2), data=forecast_data, mode="forecast")
assert check.ready
prediction = dynamic.forecast(start=(2024, 1), end=(2024, 2), data=forecast_data)
assert prediction.trajectory["y"].values.tolist() == [5, 5.5]
```

`data` replaces the whole stored mapping for that call. The forecast dataset
therefore includes both the required historical value of `y` and the future
values of `x`. If an equation also uses lagged inputs, include the required
historical input values in the same dataset.

With fitted AR errors, `check_data(fit_result=fitted)` checks exactly the same
parameters and sample disturbance histories as `forecast(fit_result=fitted)`.
Issues with `source="error_state"` identify the equation, missing period and
reason. If the forecast needs more recent disturbances, reconstruct them before
calling either method with `error_state=...` and `parameters=fitted.parameters`.
An equation without a supplied or fitted AR state has no inherited AR
disturbance.

Continue with [quarterly backtesting](backtesting.md) and the
[two-equation economy with an accounting identity](../scenario-analysis/small-economy.md).
