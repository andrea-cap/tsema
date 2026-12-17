# Achieve model targets and compare feasible policies

<!-- executable-example -->

Use the complete model files from the [what-if example](what-if.md#save-a-reusable-dynamic-model),
bundled in [examples/models/scenarios](../../../examples/models/scenarios).
The baseline first-quarter output is 4. We will choose a first-quarter input
to reach output 6, then search a finite set of policies under an input budget.

## Solve an inverse target

```python
import numpy as np
from tsema import Control, Model, Output, target

model = Model.from_file("macro.toml")
problem = model.prepare(start=(2024, 1), end=(2024, 4))
first = problem.index.first
controls = [Control("in", first)]
desired = target(
    problem, outputs=[Output("out", first)], desired=[6.0],
    controls=controls, bounds=([0.0], [5.0]),
)
assert desired.success
np.testing.assert_allclose(desired.values, [4.0], atol=1e-8)
np.testing.assert_allclose(desired.achieved, [6.0], atol=1e-8)
np.testing.assert_allclose(desired.changes, [2.0], atol=1e-8)
```

In Q1, the lagged output is 2. Substituting it gives `out = 1 + 0.5*2 + in`,
so an input of 4 attains output 6. The `Control` selects only the Q1 input.
The inputs in Q2–Q4 retain their baseline values. Success requires an accepted
model solution and a target discrepancy within tolerance.

## Search a finite set of admissible policies

Suppose first-quarter input must not exceed 3. Among the supplied candidates,
maximize final-quarter output:

```python
from tsema import PathConstraint, parse_expression, search_policy

budget = PathConstraint(
    "input_budget", parse_expression("in - 3"), relation="le", scope="controls",
)
policy = search_policy(
    problem, controls=controls, bounds=([0.0], [5.0]),
    objective=parse_expression("out"), aggregation="terminal",
    candidates=[[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]],
    constraints=(budget,), refine=False,
)
assert policy.success
np.testing.assert_allclose(policy.values, [3.0], atol=1e-10)
assert abs(policy.objective - 5.875) < 1e-9
assert model.data["in"].at((2024, 1)) == 2.0
```

For `relation="le"`, the expression must be at most zero. Use `scope="controls"`
for restrictions on the controls and `scope="trajectory"` for restrictions on
the resulting paths. Input 3 gives the highest objective among the feasible
candidates supplied here.

With independent starts and an expression objective, the scalar evaluation
can screen a candidate against control constraints before solving it. The
`evaluations` count includes candidates screened this way. Candidates outside
the declared bounds are skipped. `failed_candidates` records failures during
candidate preparation or solution. `refine=True` can improve the best sampled
policy through local constrained optimization. For uniform sampling, omit
`candidates` and supply `samples` and an explicit random generator.

See [targets and policy](../../concepts-and-methods/experiments.md#targets-and-policy-search)
for identification and feasibility, and [target methods](#choose-a-target-method)
for inverse algorithms and numerical work limits.

## Choose a target method

| Setting | Requirement |
|---|---|
| `target(method="least_squares")` | At least as many targets as controls, with optional control bounds |
| `target(method="simultaneous")` | Same number of targets and controls, with no control bounds. Solves states and controls together. |
| `target(method="auto")` | Selects the simultaneous method for square unbounded problems with at least eight controls and `linear_solver="sparse"`. Otherwise uses least squares. |

Target methods require a full-column-rank control sensitivity matrix. They
check the original model and every target discrepancy, even when weights guide
the optimizer. `max_evaluations` caps counted work events for the chosen method.
These events include model solves and derivative work, and the simultaneous
method also charges residual evaluations for trial steps. A local minimum can
still miss one or more targets.

For experiment and policy execution, see [scalar and batched execution](stochastic-experiments.md#choose-scalar-or-batched-execution).

## Economic assumptions behind a policy comparison

A feasible target or an improved objective does not establish a causal or welfare
effect. The [policy-comparison assumptions](what-if.md#economic-assumptions-behind-a-policy-comparison)
cover expectations, identification and invariance of the declared equations.
