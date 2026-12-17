# Estimate coefficients and forecast

<!-- executable-example -->

We will estimate `activity = a + b * driver`, then forecast two quarters.
`a` is the intercept, i.e. level of activity when the driver is zero. `b` is the slope, i.e. change in activity per unit increase in the driver. The six observations
follow the exact relation `activity = 1 + 2*driver`, making the estimates easy to check.

Here, observations of `activity` are needed to estimate the coefficients, while the later forecast supplies only future `driver` values and future `activity` is calculated.

## Define what to estimate

```python
from tsema import Dataset, Model, Series

data = Dataset({
    "driver": Series([0, 1, 2, 3, 4, 5], start=(2021, 1), freq="Q"),
    "activity": Series([1, 3, 5, 7, 9, 11], start=(2021, 1), freq="Q"),
})
model = Model.from_equations(
    "activity = a + b * driver", inputs=("driver",),
    parameters={"a": None, "b": None}, data=data,
)
estimated = model.fit(
    start=(2021, 1), end=(2022, 2), estimate=("a", "b"),
)
assert abs(estimated.parameters["a"] - 1) < 1e-12
assert abs(estimated.parameters["b"] - 2) < 1e-12
```

The `parameters` mapping declares each coefficient. `estimate` says which coefficients
to estimate in the activity equation. The default method is ordinary least
squares (OLS). The intercept is included because `a` appears explicitly in the equation.

The start and end labels select the estimation sample, including both endpoints.
The estimates are returned in `estimated`; fitting does not change `model.spec`.

## Supply future inputs

```python
future = {"driver": Series([6, 7], start=(2022, 3), freq="Q")}
forecast = model.forecast(
    start=(2022, 3), end=(2022, 4), data=future, fit_result=estimated,
)
values = forecast.trajectory["activity"].values
assert abs(values[0] - 13) < 1e-9
assert abs(values[1] - 15) < 1e-9
```

`fit_result` explicitly selects the estimated coefficients. The future driver
values 6 and 7 therefore imply activity 13 and 15. This forecast is a deterministic
path, not a prediction interval. Future inputs replace the data mapping for this
call but they do not overwrite the historical dataset.

Next, [read estimates and check forecast inputs](../forecasting/forecasts.md).
For instruments, restrictions and AR errors, see
[estimation and simulation](../estimation/linear-models.md).
