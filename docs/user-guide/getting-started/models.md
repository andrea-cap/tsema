# Solve a simple dynamic model

<!-- executable-example -->

Consider a quarterly activity, driven by an external input:

`activity[t] = 0.25 * activity[t-1] + driver[t]`.

With initial `activity` zero and a `driver` of 3 each quarter, substitution gives
3, 3.75 and 3.9375. We will calculate that path with TSEMA.

## Declare the equation

An **endogenous** variable is determined by the model, an **exogenous** variable
is supplied as an input. `lag(activity, 1)` means activity one period earlier.
You can also shift a complete expression: `lag(income - taxes, 2)` uses both
inputs two periods earlier. `lead(expression, periods)` reads later periods.

```python
from tsema import Dataset, Model, Series

equation = "activity = 0.25 * lag(activity, 1) + driver"
```

The left-hand side declares the endogenous output. We will list `driver`
as an input when constructing the model.

## Supply history and future inputs

The solution begins in 2021 Q1. Supply the initial `activity` observation for
2020 Q4 and the three `driver` values for 2021 Q1–Q3.
Future values are supplied only for `driver`; the model calculates `activity`
inside the solution horizon.

```python
data = Dataset({
    "activity": Series([0], start=(2020, 4), freq="Q"),
    "driver": Series([3, 3, 3], start=(2021, 1), freq="Q"),
})
model = Model.from_equations(equation, inputs=("driver",), data=data)
result = model.solve(start=(2021, 1), end=(2021, 3))
print(result.trajectory["activity"].values.tolist())
# [3.0, 3.75, 3.9375]
assert result.success
assert result.trajectory["activity"].values.tolist() == [3, 3.75, 3.9375]
```

`trajectory` contains the solved series. Inside the solution horizon, the
dynamic calculation uses activity from the preceding solved quarter. The first
quarter uses the historical value; later quarters use the calculated values.

The function parameter `data` replaces the full mapping for a call; it does not merge with stored
observations. When overriding it, keep the required historical activity alongside
the future input values.

## Compare with a static calculation

Static mode answers a different question: what does the equation predict using
observed activity from the preceding quarter? Suppose activity was observed to
be 2 in 2021 Q1 and 4 in Q2. Supply those observations explicitly for this call:

```python
static_data = Dataset({
    "activity": Series([0, 2, 4], start=(2020, 4), freq="Q"),
    "driver": data["driver"],
})
static = model.solve(
    start=(2021, 1), end=(2021, 3), mode="static", data=static_data,
)
assert static.trajectory["activity"].values.tolist() == [3, 3.5, 4]
assert model.data["activity"].values.tolist() == [0]
```

The static predictions use lagged observations 0, 2 and 4, giving 3, 3.5 and 4.
They do not feed previous predictions back into the equation. Function parameter `data`
replaces the complete observation mapping for this call, so it includes the driver too.
Passing `data=static_data` uses these observations for this calculation only and
does not modify `model.data`.

Next, [estimate coefficients and forecast](estimation.md). Solver settings
and explicit preparation are available in the [User Guide](../README.md).
