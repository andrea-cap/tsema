# Measure marginal sensitivities and one-sided responses

<!-- executable-example -->

A time-series difference compares observations at two dates. A model
sensitivity measures how a solution changes near a baseline when an input or
coefficient changes. We calculate both, then use a production floor to show how
a response at a threshold can depend on the direction of the change.

## Measure a propensity and parameter sensitivities

```python
import numpy as np
from tsema import (
    Control, Dataset, Model, Output, Series, SolverOptions,
    differentiate, differentiate_parameters,
)

income = Series([10, 12, 14], start=(2024, 1), freq="Q")
np.testing.assert_allclose(income.difference().values, [2, 2])
options = SolverOptions(jacobian="analytic", input_derivatives="analytic")
model = Model.from_equations(
    "consumption = autonomous + propensity*income", inputs="income",
    parameters={"autonomous": 2.0, "propensity": 0.8},
    data=Dataset({"income": income}),
)
problem = model.prepare(start=(2024, 1), end=(2024, 3))
outputs = [Output("consumption", problem.index.last)]
response = differentiate(
    problem, outputs=outputs,
    controls=[Control("income", problem.index.last)], solver=options,
)
np.testing.assert_allclose(response.values, [[0.8]], atol=1e-13)

parameters = differentiate_parameters(
    problem, outputs=outputs, parameters=["propensity", "autonomous"],
    response_method="adjoint", batch_size=1, solver=options,
)
np.testing.assert_allclose(parameters.values, [[14, 1]], atol=1e-13)
assert parameters.response_method == "adjoint"
assert not parameters.values.flags.writeable
```

The income derivative is 0.8 units of consumption per unit of income, the
marginal propensity to consume. At the final date, the derivatives with respect
to the propensity and autonomous consumption are 14 and 1. They measure changes
in the model solution while holding the income path fixed.

The explicit analytic/adjoint settings above avoid numerical differencing.
For method choices and their eligibility conditions, see
[response methods](#compute-ordinary-or-directional-responses).

## Choose a direction at a production floor

```python
from tsema import Calendar, PeriodIndex, directional_response

index = PeriodIndex(Calendar.fixed(4), (2024, 3), 1)
floor = Model.from_equations(
    "production = 0.5*(demand + abs(demand))", inputs="demand",
)
problem = floor.prepare(index=index, data={"demand": 0.0})
for direction, expected in [(1.0, 1.0), (-1.0, 0.0)]:
    result = directional_response(
        problem, outputs=[Output("production", index.first)],
        controls=[Control("demand", index.first)], direction=[direction],
        step=1e-3, atol=1e-8, rtol=1e-6,
    )
    assert result.success
    np.testing.assert_allclose(result.values, [expected], atol=1e-12)
    assert len(result.steps) >= 3
```

Each probe moves demand by `epsilon * direction` with `epsilon > 0`. TSEMA
divides the change in production by `epsilon` and uses the direction as supplied.
Production rises along direction `1` and stays at zero along direction `-1`,
so the ordinary derivative at zero is undefined. Agreement across finite
probes provides a numerical estimate of the one-sided limit.

Use `failure="return"` to inspect `result.steps`, `result.estimates` and
`result.error` when the one-sided estimate fails to stabilize. A failed model
solve at a probe still raises an exception. The model solve tolerances and the
derivative stabilization tolerances control different checks. See
[numerical methods](../../concepts-and-methods/numerical-methods.md) for the assumptions.

## Scalar parameters affect the whole horizon

`differentiate_parameters(problem, parameters=(...), outputs=(...))` returns
one row per selected output and one column per selected parameter. Each parameter
change applies everywhere that parameter appears in the model.

Two-sided probes must stay within the parameter bounds. The perturbed solutions
must keep the same active branches as the baseline.
To take independent derivatives under coefficient equalities, express the
equations in free parameters. For a one-sided estimate, you can instead supply
a joint parameter direction that respects the equalities. Data, supplied
terminal observations and AR histories stay fixed during differentiation.

## Compute ordinary or directional responses

Use `differentiate` for inputs at specified periods and
`differentiate_parameters` for scalar parameters. `method="implicit"` uses the
Jacobian factorization at the accepted solution. `method="central"` solves the model at perturbations on both sides
of the baseline.
Inputs, boundaries and histories remain fixed unless that coordinate is selected.

`batch_size=32` bounds input-column workspaces; the planner may reduce the width
further. The returned response matrix must still fit the memory budget.
For many inputs and few outputs, `response_method="adjoint"` uses transposed
factors. It requires fully analytic ordinary state/input derivatives; central,
mixed numerical and one-sided configurations reject it. `"forward"` is the default.

At a threshold, call `directional_response` with a positive `step` and a
`direction` over either controls at specified periods or scalar parameters.
Three successive quotients at halved steps must agree within `atol` and `rtol`
in the same probe regime. Finite parameter probes must obey coefficient equalities and bounds.
See [the worked response example](#measure-a-propensity-and-parameter-sensitivities).
