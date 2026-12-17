# Impose an endogenous path and reconstruct equation adjustments

<!-- executable-example -->

Use the complete files from the [what-if example](../scenario-analysis/what-if.md#save-a-reusable-dynamic-model),
bundled in [examples/models/scenarios](../../../examples/models/scenarios).
We will impose output 10 in the second quarter, then calculate the additional
equation adjustment that reproduces the same path without an imposed value.

## Fix one endogenous coordinate explicitly

```python
import numpy as np
from tsema import Model, Series

model = Model.from_file("macro.toml")
imposed = Series([10.0], start=(2024, 2), freq="Q")
conditional = model.solve(
    start=(2024, 1), end=(2024, 4), exogenized={"out": imposed},
)
np.testing.assert_allclose(conditional.trajectory["out"].values, [4, 10, 8, 7], atol=1e-10)
assert model.data["out"].values.tolist() == [2.0]
```

Only Q2 is fixed. Q1, Q3 and Q4 remain model-determined; Q3 uses the imposed Q2
level as its lag. An ordinary observation in `data` does not impose a path:
`exogenized` states that instruction explicitly. It differs from choosing an
exogenous input to attain a target, as in the [targeting example](../scenario-analysis/targets-and-policy.md).

## Inspect the original equation discrepancy

```python
from tsema import evaluate_residuals, tracking_adjustments

problem = model.prepare(start=(2024, 1), end=(2024, 4))
residuals = evaluate_residuals(problem, conditional.trajectory)
np.testing.assert_allclose(residuals["out"].values, [0, 5, 0, 0], atol=1e-10)
```

At Q2 the original equation predicts 5 from Q1 output 4 and input 2. Imposing
10 therefore creates a discrepancy of 5. We prepared `problem` without
`exogenized` to measure the discrepancy against the original equation.
With `exogenized` in the prepared problem, the Q2 residual would measure the
gap to the imposed value and would be zero for this path.

## Reproduce the path with an additive equation term

```python
adjustments = tracking_adjustments(problem, conditional.trajectory)
np.testing.assert_allclose(adjustments["out"].values, [0, 5, 0, 0], atol=1e-10)
reproduced = model.solve(
    start=(2024, 1), end=(2024, 4), adjustments={"out": adjustments["out"]},
)
np.testing.assert_allclose(
    reproduced.trajectory["out"].values, conditional.trajectory["out"].values, atol=1e-10,
)
```

This time all four outputs are solved. The Q2 additive term makes the equation
reproduce the chosen path; it is not a re-estimated coefficient or evidence of
a causal shock. Adjustments use equation units, including response-transform
units when applicable. Tracking returns additional terms relative to the
problem's current adjustments and disturbance policy.

## Evaluate or reproduce a supplied path

`evaluate_residuals(problem, trajectory)` evaluates the prepared equations on
the supplied path without solving. Active equations use equation units,
including any observation transformation. For imposed or fallback coordinates,
the residual is the gap between the supplied level and the fixed level.
`tracking_adjustments(problem, trajectory)` computes additional add-factors
in equation units. `outputs` restricts the inspected outputs in either call.

By default, tracking rejects selected outputs with an imposed path or a
declared `fallback="observed"`, even if that fallback never activates on the
supplied path. With `fixed="zero"`, active equations receive their usual
adjustments. Fixed or fallback coordinates receive zero adjustment and the
supplied path must already match their fixed levels within tolerance.

## Check inputs for the chosen closure

Pass the same `exogenized` mapping to `check_data` and `forecast`. At covered
dates, coverage checks the imposed value and skips observations needed only by
the replaced equation. A missing imposed value remains an issue; it does not
reactivate the original equation. Partial paths leave other dates active, and
shared inputs are still required by other active equations. Path names, Series
representation and calendars follow the same validation as the solver.

```python
from tsema import Model, Series

simple = Model.from_equations("y = x", inputs=("x",))
imposed = Series([4, 5], start=(2024, 1), freq="Q")
check = simple.check_data(index=imposed.index, exogenized={"y": imposed})
assert check.ready  # x is unused because the equation is replaced at both dates.
fixed = simple.forecast(index=imposed.index, exogenized={"y": imposed})
assert fixed.trajectory["y"].values.tolist() == [4, 5]
```

Structural checks do not certify solvability. Explicit parameters, AR states
and innovations retain the preparation contracts: in particular supplied AR
recursion histories are checked even when an output is imposed.
