# Solve a forward-looking model with a terminal condition

<!-- executable-example -->

A forward-looking equation can depend on endogenous values in later periods.
Consider a simple asset price:

`price[t] = dividend[t] + discount * price[t+1]`.

We will solve four quarters with dividend 1, discount 0.5 and a terminal price
of 4 in the following quarter. These are illustrative numbers, not estimated
financial parameters. The equation is deterministic: `lead()` reads a later
model period; it is not a conditional-expectation operator.

## Define the model and its data

Save the following four files in the same directory. They are also bundled in
[examples/models/forward-looking](../../../examples/models/forward-looking).

**`price.toml`**:

```toml
name = "forward-looking-price"
equation_files = ["price.eq"]

[[variables]]
name = "dividend"
role = "exo"

[[parameters]]
name = "discount"
value = 0.5

[[data.series]]
name = "dividend"
file = "dividends.csv"
calendar = { kind = "fixed", freq = "Q" }

[[data.series]]
name = "price"
file = "terminal.csv"
calendar = { kind = "fixed", freq = "Q" }
```

**`price.eq`**:

```text
price = dividend + discount * lead(price, 1)
```

**`dividends.csv`**:

```csv
year,Q,dividend
2024,1,1.0
2024,2,1.0
2024,3,1.0
2024,4,1.0
```

**`terminal.csv`**:

```csv
year,Q,price
2025,1,4.0
```

Only the terminal price is supplied. Prices inside 2024 are unknown and will
be calculated. No historical price is needed because this model has no lags.

## Load and solve the whole horizon

```python
import numpy as np
from tsema import Model

model = Model.from_file("price.toml")
result = model.solve(start=(2024, 1), end=(2024, 4))
assert result.success
print(result.trajectory["price"].values.round(6).tolist())
# [2.125, 2.25, 2.5, 3.0]
np.testing.assert_allclose(
    result.trajectory["price"].values, [2.125, 2.25, 2.5, 3.0], atol=1e-10,
)
assert model.data["price"].start == model.data["price"].end == (2025, 1)
```

TSEMA solves the equations for all periods in the horizon jointly. Leads
within 2024 refer to unknown prices in that same solution. The lead from 2024 Q4
uses the supplied terminal price in 2025 Q1.

For this particular equation, backward substitution gives a simple independent
check: Q4 is `1 + 0.5*4 = 3`, Q3 is `1 + 0.5*3 = 2.5`, and so on. This is a
check of the answer, not a requirement to implement a backward loop in Python.

## Change the terminal assumption

Suppose the terminal price is 8 instead. Replace the input mapping for one call,
including the unchanged dividends:

```python
from tsema import Series

alternative = model.solve(
    start=(2024, 1), end=(2024, 4),
    data={
        "dividend": model.data["dividend"],
        "price": Series([8.0], start=(2025, 1), freq="Q"),
    },
)
np.testing.assert_allclose(
    alternative.trajectory["price"].values, [2.375, 2.75, 3.5, 5.0], atol=1e-10,
)
assert model.data["price"].at((2025, 1)) == 4.0
```

Changing the terminal assumption changes earlier prices too. A terminal value
is a boundary condition, not a numerical `initial` guess. Removing it leaves
the final equation without a required input; TSEMA does not supply an implicit
zero or extrapolate it. Static mode does not accept leads.

See [model files](../model-specification/files.md) for file layouts and
[simulation modes](../model-specification/models.md#prepare-a-model-for-repeated-analysis) for
the distinction between observations, boundary conditions and computed paths.

## Extend the horizon and move the terminal date

Extend the solution through 2025 Q4 and return to the baseline terminal price
of 4. That price now applies in 2026 Q1, the quarter after the new horizon.
Supply dividends for all eight quarters.

```python
longer = model.solve(
    start=(2024, 1), end=(2025, 4),
    data={"dividend": Series(np.ones(8), start=(2024, 1), freq="Q"),
          "price": Series([4.0], start=(2026, 1), freq="Q")},
)
# price[t] = 2 + (terminal_price - 2)*discount**remaining_periods.
np.testing.assert_allclose(longer.trajectory["price"].values,
                           2 + 2*0.5**np.arange(8, 0, -1), atol=1e-10)
assert longer.trajectory["price"][0] < result.trajectory["price"][0]
```

With a constant dividend of 1 and a discount factor of 0.5, the constant-price
solution satisfies `price = 1 + 0.5*price`, so `price = 2`. The terminal price
of 4 is two units above that level. Each step backward halves the deviation,
so moving the terminal date farther away reduces its effect on the earlier
prices in this example. Deterministic leads are solved with perfect
foresight about the supplied dividend path and terminal value. They are not an
estimated expectations mechanism or a rational-expectations distribution. In an
ex-ante forecast, future inputs and boundary assumptions must be justifiable
from the information available at the origin.
