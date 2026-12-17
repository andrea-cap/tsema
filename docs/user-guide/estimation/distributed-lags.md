# Estimate a polynomial distributed lag

<!-- executable-example -->

A distributed lag gives the current input and its past values separate weights.
An Almon lag uses a low-degree polynomial to describe how those weights change
with the lag. Here we recover three weights, 1, 0.75 and 0.5, from two polynomial
coefficients.

Save the following files, also bundled in
[examples/models/distributed-lags](../../../examples/models/distributed-lags).

**`pdl.toml`**:

```toml
name = "distributed-response"
equation_files = ["pdl.eq"]

[[variables]]
name = "in"
role = "exo"

[[parameters]]
name = "b0"

[[parameters]]
name = "b1"
```

**`pdl.eq`**:

```text
out = poly_lag(in, 3, b0, b1)
```

The expression uses the current input and two earlier periods, which correspond
to the normalized lag positions 0, 0.5 and 1. The weights are `b0`,
`b0 + 0.5*b1` and `b0 + b1`. The coefficient `b0` is the constant term of the
weight polynomial and the weight on the current input.

## Supply observations and the required input history

```python
import numpy as np
from tsema import Dataset, Model, Series

rng = np.random.default_rng(23)
x = rng.normal(size=66)
observations = Dataset({
    "in": Series(x, start=(2000, 1), freq="Q"),
    "out": Series(np.convolve(x, [1.0, 0.75, 0.5], mode="valid"),
                  start=(2000, 3), freq="Q"),
})
model = Model.from_file("pdl.toml")
fitted = model.fit(
    data=observations, index=observations["out"].index, estimate=("b0", "b1"),
)
np.testing.assert_allclose(
    [fitted.parameters["b0"], fitted.parameters["b1"]], [1.0, -0.5], atol=1e-12,
)
```

The first fitted response is in 2000 Q3, so its regressors include the input in
Q3 and the two earlier input quarters. The equation uses no lagged responses,
so the response series can start in Q3. We generated it exactly from the three
weights, which makes the fitted coefficients checkable to numerical precision.

## Read ordinary lag weights and their covariance

```python
from tsema import LagBasis

weights, covariance = fitted.equations["out"].expanded_lag(
    LagBasis(("b0", "b1"), 3), parameters=("b0", "b1"),
)
np.testing.assert_allclose(weights, [1.0, 0.75, 0.5], atol=1e-12)
assert covariance.shape == (3, 3)
assert abs(weights.sum() - 2.25) < 1e-12
```

The weights are ordered from the current input to the longest lag. A one-period
unit increase contributes 1 in that period, 0.75 one period later and 0.5 two
periods later. A sustained unit increase adds 2.25 per period once all three
input terms reflect the change. These responses follow directly from the
weights because this equation has no lagged endogenous feedback.

Pass the names of all fitted coefficients to `expanded_lag()` in fitted order,
including any coefficients outside the lag basis. It applies the polynomial
basis to both estimates and covariance. Here, all three weights depend on two
estimated coefficients, and the noiseless data make their estimated uncertainty
near zero.

See [distributed-lag formulas](../../concepts-and-methods/estimation.md#polynomial-distributed-lags)
for the basis and [estimation options](linear-models.md)
for restrictions and autoregressive errors.
