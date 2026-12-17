# Compare a baseline with what-if scenarios

<!-- executable-example -->

Compare a one-quarter input increase, an increase sustained over the forecast
horizon and a change to a calibrated coefficient. Each case measures the full
change in the model solution relative to the baseline.

## Save a reusable dynamic model

Save the four files below in your working directory or copy them from
[examples/models/scenarios](../../../examples/models/scenarios). The guides on
stochastic experiments, targeting and imposed paths use the same baseline.

**`macro.toml`**:

```toml
name = "dynamic-response"
equation_files = ["macro.eq"]

[[variables]]
name = "in"
role = "exo"

[[parameters]]
name = "a"
value = 1.0

[[parameters]]
name = "persistence"
value = 0.5

[[data.series]]
name = "out"
file = "history.csv"
calendar = { kind = "fixed", freq = "Q" }

[[data.series]]
name = "in"
file = "inputs.csv"
calendar = { kind = "fixed", freq = "Q" }
```

**`macro.eq`**:

```text
out = a + persistence * lag(out, 1) + in
```

**`history.csv`**:

```csv
year,Q,out
2023,4,2.0
```

**`inputs.csv`**:

```csv
year,Q,in
2024,1,2.0
2024,2,2.0
2024,3,2.0
2024,4,2.0
```

`history.csv` supplies `out` in 2023 Q4, the initial lag. The model calculates
the four quarterly values of `out` in 2024 from that history and the inputs.

## Define independent scenarios

```python
import numpy as np
from tsema import Model, Scenario, Update, solve, solve_scenarios

model = Model.from_file("macro.toml")
problem = model.prepare(start=(2024, 1), end=(2024, 4))
baseline = solve(problem)
np.testing.assert_allclose(baseline.trajectory["out"].values, [4, 5, 5.5, 5.75])

scenarios = {
    "temporary": Scenario((Update("in", (2024, 1), (2024, 1), values=1, action="add"),)),
    "sustained": Scenario((Update("in", (2024, 1), (2024, 4), values=1, action="add"),)),
}
results = solve_scenarios(problem, scenarios)
temporary_effect = results["temporary"].trajectory["out"] - baseline.trajectory["out"]
sustained_effect = results["sustained"].trajectory["out"] - baseline.trajectory["out"]
np.testing.assert_allclose(temporary_effect.values, [1, 0.5, 0.25, 0.125], atol=1e-10)
np.testing.assert_allclose(sustained_effect.values, [1, 1.5, 1.75, 1.875], atol=1e-10)
```

Both changes add 1 to `out` in the first quarter. In the temporary case, only
half of the previous quarter's effect carries forward. In the sustained case,
the input adds 1 again in each quarter through 2024 Q4. `solve_scenarios()`
requires `Series` values in the prepared data and applies each scenario to the
original observations. By default, each solve also starts from an independent
numerical guess.

## Change a coefficient without re-estimating

```python
alternative = model.solve(
    start=(2024, 1), end=(2024, 4), parameters={"persistence": 0.25},
)
np.testing.assert_allclose(
    alternative.trajectory["out"].values, [3.5, 3.875, 3.96875, 3.9921875], atol=1e-10,
)
assert model.data["out"].values.tolist() == [2.0]
assert model.data["in"].values.tolist() == [2.0, 2.0, 2.0, 2.0]
assert model.spec.parameters[1].value == 0.5
```

The call uses `persistence = 0.25` and retains the calibrated intercept. You can
compare this path with the baseline to measure the effect of that specific change.
For a sensitivity at the baseline, calculate a [local response](responses.md).
To follow a root through a sequence of parameter values, use
[continuation](../simulation/solver-settings.md#solve-a-parameter-continuation-path).

## Choose a different analysis

A finite change is different from a [local or one-sided response](responses.md).
For distributions of paths, use [stochastic experiments](stochastic-experiments.md).
To choose inputs that attain an output or improve a feasible policy, use
[targets and policy search](targets-and-policy.md).

## Economic assumptions behind a policy comparison

In the input scenarios, we keep the equations and coefficients fixed. The
calibration scenario deliberately replaces one coefficient. This model uses
past output through its lag. In a model with deterministic leads, the solution
is conditional on the specified future paths and terminal conditions. To
interpret a scenario as a causal policy effect, justify the
identification strategy and why the behavioral equations would remain valid
under the intervention. Financing, policy reactions and changes in expectations
can alter the result. A welfare claim also requires an objective with a welfare
interpretation.

## Export scenario comparisons by period

```python
from tsema import compare_scenarios

comparison = compare_scenarios(baseline, results, variables="out")
assert comparison.columns == ("period", "variable", "scenario", "value", "baseline", "difference")
np.testing.assert_allclose(
    [row[-1] for row in comparison.rows if row[2] == "temporary"],
    temporary_effect.values,
)
```

Pass accepted scenario solutions or datasets whose selected series have the
same indices as the baseline. The `difference` column is the scenario value
minus the baseline in the original variable units. With optional pandas,
`to_frame(comparison, include_calendar=True).to_csv("comparison.csv", index=False)`
exports labels with explicit calendar identifiers. `to_frame(comparison)` preserves
the original six columns and keeps calendar information in DataFrame attrs.
See [tabular report conventions](../../api-reference/conventions.md#tabular-reports).
