# Estimate and simulate a small quarterly economy

<!-- executable-example -->

Two behavioral equations determine consumption and investment. An accounting
identity adds them to government expenditure to determine income. Every flow is
measured in billions of constant-price currency units per quarter. We supply
government expenditure as an exogenous input. Use the two files below or copy
them from [examples/models/small-economy](../../../examples/models/small-economy).

**`model.toml`**:

```toml
name = "small-quarterly-economy"
equation_files = ["economy.eq"]

[[variables]]
name = "government"
role = "exo"
unit = "billion constant-price currency units per quarter"

[[variables]]
name = "consumption"
unit = "billion constant-price currency units per quarter"

[[variables]]
name = "investment"
unit = "billion constant-price currency units per quarter"

[[variables]]
name = "income"
unit = "billion constant-price currency units per quarter"

[[parameters]]
name = "c0"
[[parameters]]
name = "persistence"
[[parameters]]
name = "propensity"
[[parameters]]
name = "i0"
[[parameters]]
name = "accelerator"
```

**`economy.eq`**:

```text
consumption = c0 + persistence*lag(consumption, 1) + propensity*lag(income, 1)
investment = i0 + accelerator*lag(income - lag(income, 1), 1)
income = consumption + investment + government
```

## Estimate only the behavioral equations

Generate synthetic history with independent shocks to consumption and
investment. Each behavioral regression uses variables from earlier quarters,
so its regressors are uncorrelated with the current shock in this example.
That property supports equation-by-equation OLS here.

```python
import numpy as np
from tsema import Dataset, Model, Series, compare_scenarios

rng = np.random.default_rng(42)
n = 80
consumption = np.zeros(n)
investment = np.zeros(n)
income = np.zeros(n)
government = np.full(n, 30.0)
consumption[:2], investment[:2], income[:2] = [50, 51], [20, 20], [100, 101]
for t in range(2, n):
    consumption[t] = 2 + 0.2*consumption[t-1] + 0.5*income[t-1] + rng.normal(scale=0.2)
    investment[t] = 5 + 0.15*(income[t-1]-income[t-2]) + rng.normal(scale=0.2)
    income[t] = consumption[t] + investment[t] + government[t]
history = Dataset({name: Series(values, start=(2000, 1), freq="Q") for name, values in {
    "consumption": consumption, "investment": investment,
    "income": income, "government": government,
}.items()})
model = Model.from_file("model.toml")
fitted = model.fit(
    start=(2000, 3), end=(2019, 4), data=history,
    estimate={"consumption": ("c0", "persistence", "propensity"),
              "investment": ("i0", "accelerator")},
)
assert set(fitted.equations) == {"consumption", "investment"}
print(fitted.summary())
```

Estimate the consumption and investment equations. The income identity defines
income exactly and has no coefficients to estimate. The first fitted quarter,
2000 Q3, uses income from Q1 and Q2 and consumption from Q2.

## Preserve history and supply future paths explicitly

```python
recent_consumption = history["consumption"].between((2019, 4), (2019, 4))
recent_income = history["income"].between((2019, 3), (2019, 4))
baseline_data = Dataset({
    "consumption": recent_consumption,
    "income": recent_income,
    "government": Series([30, 30, 30, 30], start=(2020, 1), freq="Q"),
})
check = model.check_data(
    start=(2020, 1), end=(2020, 4), data=baseline_data, fit_result=fitted,
)
assert check.ready
baseline = model.forecast(
    start=(2020, 1), end=(2020, 4), data=baseline_data, fit_result=fitted,
)
shock_data = Dataset({
    "consumption": recent_consumption,
    "income": recent_income,
    "government": Series([35, 30, 30, 30], start=(2020, 1), freq="Q"),
})
shock = model.forecast(
    start=(2020, 1), end=(2020, 4), data=shock_data, fit_result=fitted,
)
comparison = compare_scenarios(baseline, {"baseline": baseline, "government_shock": shock})
assert comparison.columns[-3:] == ("value", "baseline", "difference")
assert abs(shock.trajectory["income"][0] - baseline.trajectory["income"][0] - 5) < 1e-8
```

`data` supplies the complete mapping for each forecast. It contains the same
required consumption and income history in both cases and only the future
values of government expenditure. In the first forecast quarter, consumption
and investment still depend on the same history, so a government increase of 5
raises income by 5 through the identity. Later effects propagate through the
lagged behavioral equations.

`compare_scenarios()` reports differences in the original units. With the optional
pandas adapter, `to_frame(comparison, include_calendar=True).to_csv(path, index=False)`
exports a report with explicit calendar identifiers.

## Distinguish adjustments from an imposed path

The consumption add-factor adds one billion constant-price currency units to the
right-hand side in every forecast quarter. It leaves the estimated coefficients
in the equation and feeds through later lags. To preserve the accounting identity,
apply adjustments to the behavioral equations.

```python
adjusted = model.forecast(
    start=(2020, 1), end=(2020, 4), data=baseline_data, fit_result=fitted,
    adjustments={"consumption": 1.0},
)
np.testing.assert_allclose(
    adjusted.trajectory["consumption"][0] - baseline.trajectory["consumption"][0],
    1.0, atol=1e-8,
)
imposed_consumption = baseline.trajectory["consumption"] + 2.0
conditional = model.forecast(
    start=(2020, 1), end=(2020, 4), data=baseline_data, fit_result=fitted,
    exogenized={"consumption": imposed_consumption},
)
np.testing.assert_allclose(conditional.trajectory["consumption"].values, imposed_consumption.values)
np.testing.assert_allclose(
    conditional.trajectory["income"].values,
    conditional.trajectory["consumption"].values + conditional.trajectory["investment"].values + 30,
)
```

Imposing consumption replaces its behavioral equation on the covered dates.
Income still follows the identity, and investment responds to lagged income.
Imposing income would instead replace the accounting identity on those dates.
This changes which equations determine the solution, a change in model closure.

## Interpret the experiment

The behavioral equations respond through the specified lags. The forecasts
are deterministic and take the model and future government expenditure as given.
A causal policy interpretation requires an admissible external intervention and
behavioral equations that remain valid under it. Changes in expectations,
financing or the policy regime can invalidate those assumptions.

See [policy targets](targets-and-policy.md), [stochastic experiments](stochastic-experiments.md)
and [out-of-sample evaluation](../forecasting/backtesting.md) for distinct questions.
