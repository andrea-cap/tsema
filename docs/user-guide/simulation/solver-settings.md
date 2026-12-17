# Configure solvers, initial guesses and continuation

<!-- executable-example -->

Start with `model.solve(...)`. The options below show how to diagnose failures
and adjust a solver for an existing model. The continuation example builds its
own model and runs the complete sequence.

## Diagnose a failed solve

Start with the input and mathematical problem before increasing iteration limits.

1. Use `model.check_data()` on the intended horizon to find required observations
   and lag or lead boundaries that are missing. Use `analyze_model(model.spec)`
   to inspect structural dependencies and offsets across all branches.
2. Verify parameter bounds, coefficient equalities, imposed paths and active
   branch conditions.
3. Use `evaluate_residuals()` on a candidate trajectory to inspect discrepancies
   in equation units. At imposed or observed fallback values, it reports the
   discrepancy from the fixed level. Use `tracking_adjustments()` to compute
   the extra equation terms that reproduce a supplied path.
4. Declare representative equation/variable scales and separate residual from
   step tolerances. A smaller threshold does not fix rank loss or a wrong unit.
5. To compare factorization costs, select a dense or sparse backend within the
   memory budget. To change how the solver limits trial steps, try
   `method="trust_region"`.
6. Read the exception and its message to distinguish missing observations,
   invalid function arguments, overlapping branches, rank deficiency and
   exhausted iteration limits.

For a difficult nonlinear path, choose admissible initial guesses and consider
the [parameter continuation example](#solve-a-parameter-continuation-path).

Use [the API reference](../../api-reference/api.md) for actual solver fields and
[the numerical explanation](../../concepts-and-methods/numerical-methods.md) for acceptance
and differentiation assumptions.

## Choose a root solver and scales

```python
from tsema import SolverOptions

options = SolverOptions(
    method="trust_region", linear_solver="auto",
    residual_atol=1e-9, residual_rtol=1e-8,
    variable_scales={"income": 1000.0}, equation_scales={"income": 1000.0},
)
```

Pass `solver=options` to a model or explicit solve. Scale keys must refer to your
model variables/equations; adapt `income` to your declaration.

| Choice | Use and limitation |
|---|---|
| `method="newton"` | Default Newton steps with backtracking |
| `"trust_region"` | Dogleg steps when a different local step control helps |
| `"gauss_seidel"` | Sequential updates with explicit `relaxation` |
| `linear_solver="auto"` | Choose a dense or sparse factorization within the planned buffer budget |
| `"dense"` / `"sparse"` | Explicit backend for a controlled comparison |

All root methods check the residuals and the last step. Conditional models also
require a stable active branch assignment. The dogleg trust radius limits the
length of the trial step after dividing each state component by its variable
scale. Set `trust_radius` and `trust_radius_max` for the initial and maximum
radius. `trust_acceptance` and `trust_max_trials` control trial acceptance and
the trial budget. The memory budget covers planned buffers. Process overhead
and sparse factor fill-in can require additional memory.

## Choose state and input derivatives

```python
options = SolverOptions(
    jacobian="analytic", input_derivatives="analytic",
    derivative_boundary_atol=0.0, linear_solver="sparse",
)
```

`jacobian` selects derivatives with respect to endogenous states:

- `"finite_difference"` is the default numerical policy.
- `"analytic"` uses chain rules for the canonical expressions and requires
  certified ordinary derivatives.
- `"hybrid"` allows numerical root-step derivatives on uncertified rows.
  Inspect `diagnostics["nonsmooth_jacobian_rows"]` when present.

`input_derivatives` independently selects `"finite_difference"` or `"analytic"`
for fixed-state parameter/control partials. Adjustment partials are exact.
`derivative_boundary_atol` is an exclusion margin in argument/comparison units;
it neither smooths a kink nor relaxes root acceptance. Root convergence with
hybrid derivatives does not certify an ordinary response at a threshold.
Fully analytic responses reject explicit finite probe steps instead of ignoring
them. See [derivative assumptions](../../concepts-and-methods/numerical-methods.md).

## Compare timings

When measuring, keep data, explicit draws/candidates, tolerances, retention and
BLAS thread count fixed. Include loading/preparation and output construction
if the application pays those costs. Separate these from repeated solve time;
a fast result on one model does not establish a universal best method.

## Choose sparse ordering

Sparse LU uses `sparse_ordering="colamd"`. Alternatives are `"natural"`,
`"minimum_degree_ata"` and `"minimum_degree_at_plus_a"`. They reorder the same
matrix; they do not form a normal-equation problem or assume symmetry.
For a backward-looking model, `natural` retains the chronological state order
and can reduce factorization work. Compare it with `colamd` on the actual model;
neither ordering is uniformly faster. `jacobian="hybrid"` can reduce derivative
work on large models while retaining numerical fallback at nonsmooth rows.
These are explicit choices; the numerical Jacobian and `colamd` defaults remain.

See [numerical work reuse](../../concepts-and-methods/architecture.md#reuse-numerical-work-without-changing-the-problem)
for the scope and safeguards of internal caches.

## Solve a parameter continuation path

Suppose an equilibrium satisfies `y*y = p`, with a positive value of `y`.
We solve at `p = 1`, `4` and `9`, obtaining `y = 1`, `2` and `3`.

### Set up the starting equilibrium

TSEMA equations are written as `out = expression`. The equivalent equation
`y = y - y*y + p` expresses the same equilibrium condition. The positive domain
selects the positive root as part of the mathematical problem.

```python
import numpy as np

from tsema import (
    Equation, Model, ModelSpec, Parameter, SolverOptions, Variable,
    parse_expression, solve_path,
)

spec = ModelSpec(
    variables=(Variable("y", "endo", domain=(0.1, 10.0)),),
    parameters=(Parameter("p", value=1.0, bounds=(0.01, 100.0)),),
    equations=(Equation("y", parse_expression("y - y*y + p")),),
)
model = Model(spec)
options = SolverOptions(method="trust_region")
simple = model.solve(
    start=(2000, 1), end=(2000, 1), freq="Y",
    initial={"y": 1.0}, solver=options,
)
assert simple.success
np.testing.assert_allclose(simple.trajectory["y"].values, [1.0])
```

### Solve the sequence

`solve_path` uses each successful solution as the initial guess for the next
parameter configuration. Supply the complete parameter mapping at every stage.
Each stage must satisfy the original equations at its own parameter values.

```python
problem = model.prepare(start=(2000, 1), end=(2000, 1), freq="Y")
result = solve_path(
    problem, [{"p": 1.0}, {"p": 4.0}, {"p": 9.0}],
    initial={"y": 1.0}, solver=options,
)
assert result.success
np.testing.assert_allclose(
    [stage.trajectory["y"].values[0] for stage in result.stages],
    [1.0, 2.0, 3.0], atol=1e-8,
)
assert problem.parameters["p"] == 1.0
assert model.spec.parameters[0].value == 1.0
for stage in result.stages:
    y = stage.trajectory["y"].values[0]
    assert abs(y*y - stage.parameters["p"]) < 1.1e-8
```

This example declares a positive domain to select a root branch. A different
initial guess/domain or continuation path can select another root in general.

For independent finite-change scenarios, see [what-if comparisons](../scenario-analysis/what-if.md).

### Set initial guesses, warm starts or a continuation path

`initial={"variable": ...}` supplies numerical guesses separately from observed
data and terminal conditions. Scenario, experiment and policy services use the
same guess independently by default.

With `warm_start=True`, each subsequent case starts from the last successful
root. The first experiment draw starts from the baseline root. During policy
refinement after a warm-started search, every local probe starts from the best
sampled root. Case order can change which equilibrium is found.

Initial guesses and warm starts select scalar execution; explicit batch mode
rejects them. For a parameter sequence, use `solve_path` with complete parameter
mappings in the intended order. Every stage must pass the same root criteria.
It adds no intermediate configurations and stops at a returned unsuccessful
stage. See the [worked continuation example](#solve-the-sequence).
