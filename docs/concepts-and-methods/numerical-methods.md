# Numerical methods: residuals, solvers and derivatives

A simulation solves `F(z, u) = 0` over a declared horizon. The vector `z` contains
endogenous levels. The vector `u` contains supplied inputs and controls. Lags need history.
Leads inside the horizon couple its periods; leads outside it need terminal
observations. Extending the horizon is a separate modelling choice.

## Original equations define success

For an equation `psi(y) = f + a + disturbance`, the residual is
`psi(y) - f - a - disturbance`, in equation units. Evaluating this residual does
not require the inverse map. For example, `exp(y) = 1-y` has a finite residual
at `y = 2` even though the implied update `log(1-y)` is undefined. Newton may evaluate
that starting point; Gauss-Seidel and `evaluate_equation` also need the inverse
domain because they calculate a level update.

Let `s` be positive equation scales and `v` positive variable scales. Acceptance
requires, componentwise:

- `abs(F[i]) <= residual_atol + residual_rtol * s[i]`;
- `abs(delta[j]) <= step_atol + step_rtol * max(v[j], abs(z[j]))`;
- finite required values, valid domains and imposed paths;
- stable unperturbed branch assignments at the final accepted iterations.

`SolverOptions` defaults to `residual_atol=1e-9`, `residual_rtol=1e-8`,
`step_atol=1e-10`, `step_rtol=1e-8` and `max_iterations=500`. Equation scales
default to one. Variable scales default to `Variable.scale`, normally one.
Supply meaningful scales for heterogeneous units.
A small step with a large residual is stagnation, not success. Optimizer stopping
conditions are separate from root and target acceptance.

## Root methods and linear backends

Newton solves a Jacobian system and backtracks to reduce the scaled residual.
Gauss-Seidel performs sequential relaxed updates. Dogleg trust region combines
a steepest-descent step and a full Newton step within a radius. Each is a local
method; none guarantees a globally unique or economically preferred equilibrium.

For dogleg, with variable-scale matrix `D` and residual-tolerance matrix `T`, the
local problem uses `r = T^-1 F`, `A = T^-1 J D` and `delta_z = D*s`.
Actual versus predicted decrease controls the radius: ratios below 0.25 shrink
it by four; ratios above 0.75 at its boundary double it up to the declared maximum.
A domain-invalid trial shrinks the radius. `trust_acceptance=0.1` and
`trust_max_trials=26` are defaults. A least-squares stationary point qualifies
as a root only if it meets the residual, step and regime criteria.

Dense/sparse LU are factorization backends, not additional nonlinear solvers.
Auto uses dense for at most 64 unknowns when its conservative buffer estimate
fits; otherwise it uses sparse. This is a heuristic, not a universal speed ranking.
When Newton or dogleg needs a linear step, the square Jacobian must be
numerically nonsingular. Root acceptance itself checks the residuals, step
and regime. It can accept a suitable starting point before forming a Jacobian.

`solve_path` solves complete caller-declared parameter configurations in order,
using successful preceding roots as guesses. It neither inserts intermediate
stages nor reuses a nonlinear Jacobian as though the next problem were identical.
The path can affect equilibrium selection.

## State Jacobian choices

`SolverOptions.jacobian` selects `finite_difference`, `analytic` or `hybrid`.
Numerical differences are the default. Analytic chain rules cover arithmetic,
elementary functions, offsets, windows, polynomial lags and observation maps.
Fixed/fallback rows contribute identity derivatives. Exogenous observations,
parameters and supplied histories are fixed in state differentiation.

Analytic mode conservatively rejects uncertified kinks, domain endpoints and
switching equalities. It does not prove differentiability by cancelling matching
nonsmooth expressions. `derivative_boundary_atol=0` tests exact boundaries;
a positive value excludes an absolute band in local argument/comparison units.
That band is not a smoothing or residual tolerance.

Hybrid root steps use numerical derivatives only on uncertified rows. Invalid
original domains and nonfinite derivatives still fail. The counter
`nonsmooth_jacobian_rows` counts affected row assemblies, including repetitions.
A converged hybrid root does not establish an ordinary derivative at a kink.

Numerical column coloring groups only disjoint structural row supports, including
all branches and conditions. A domain-invalid group retries independently.
Array and scalar evaluation preserve the same branch, calendar and arithmetic
rules. A cached topology or state-independent expression does not justify
reusing candidate-dependent numerical derivatives.

## Ordinary input and parameter responses

At a regular fixed regime, implicit differentiation gives
`F_z * dz/du = -F_u`. `input_derivatives` independently chooses numerical or
analytic fixed-state input partials; additive adjustment columns are exact.
Output rows and input columns follow the caller's explicit coordinate order.
A control changes an input or adjustment at its selected period. A scalar
parameter affects all its occurrences, including polynomial-lag weights.
Histories and external boundary observations stay fixed unless explicitly selected.

The implicit response reuses the accepted-state factorization. Central responses
instead solve the model at finite input perturbations. Numerical probes must
fit their bounds and retain the required regime. Analytic ordinary responses
certify local state/input regularity; active unconstrained state-domain endpoints
are rejected conservatively. Individual parameter columns cannot violate a
coefficient equality: use feasible coordinates or a joint directional response.

For a central estimate with actual positive offsets `hp` and `hm`, use
`hm/(hp+hm)*(f(x+hp)-f(x))/hp + hp/(hp+hm)*(f(x)-f(x-hm))/hm`.
Representable offsets may differ from nominal steps. Invalid or unresolved
probes fail rather than becoming zero derivatives.

Analytic Jacobian callbacks are available for array nonlinear regression. These
response services do not expose a matrix-free Jacobian-vector-product interface.

## One-sided responses

`directional_response` estimates
`lim(epsilon -> 0+) [Y(u + epsilon*d) - Y(u)] / epsilon`.
The literal direction `d` is not normalized. Three successive halved-step
quotients must stabilize in the same positive-probe regime; each probe starts
from the accepted baseline solution. Steps, estimates, regimes and roots remain
available for inspection. Finite agreement is not proof that a mathematical
limit exists or that a smaller feature is absent.

At `Y = abs(u)` and `u = 0`, directions `+1` and `-1` both give response `+1`, while an
ordinary derivative does not exist. Negative direction components do not mean
negative `epsilon`. A jump or divergent slope should not be read as a finite
ordinary response. Parameter directions must be tangent to coefficient
equalities; every finite probe must also satisfy actual bounds and equalities.

## Forward, adjoint and memory choices

Let `C` select outputs and `B` contain fixed-state input partials. Forward responses
solve `J*S = -B` and return `C*S`. Adjoint responses solve
`J.T*Lambda = C.T` and return `-Lambda.T*B`. Both use factors of the same original
system, without forming an inverse or normal equations.

Forward is the default. Adjoint requires fully analytic ordinary state/input
derivatives and can help with many inputs and few outputs. Central, mixed
numerical and one-sided configurations reject it. `batch_size` caps input
columns per workspace; the planner may reduce that width. The full requested
result matrix still needs storage.

Planned numerical buffers obey `memory_budget_bytes`. Python overhead and native
sparse factor fill-in are not hard-capped process memory. Column ordering may
reduce fill-in: `colamd` is the default, with `natural`, `minimum_degree_ata` and
`minimum_degree_at_plus_a` alternatives. The latter use patterns for ordering,
not a replacement normal-equation solve. See the official
[sparse LU](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html)
and [transposed dense solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_solve.html)
documentation.

For settings, see [numerical strategies](../user-guide/simulation/solver-settings.md).
For equation units and boundaries, see [simulation and forecasting](simulation-and-forecasting.md).
