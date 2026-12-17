# Simulation experiments, sampling and policy analysis

A stochastic simulation experiment needs a definition of what is perturbed.
Supplied inputs, equation adjustments and AR innovations have different roles. The same
numeric draw can produce a different experiment when assigned to another role.

## Explicit draws and Gaussian generation

`run_experiment` accepts explicit draws with shape
`(samples, periods, channels)`. They can encode a chosen distribution and
temporal dependence. To use antithetic or Sobol draws, generate them first with
`sample_shocks()` and pass the result's `values` array as `draws`.

When `run_experiment` generates shocks internally, it uses an explicit NumPy
`Generator` and multivariate normal draws with the supplied covariance across
channels and independence across periods.
Uniform, empirical or correlated-time experiments can be constructed outside
the engine as explicit arrays; they are not additional hidden generator modes.

Matching seeds between different random generators does not establish identical
inputs. Shared draws and channel/period ordering do. If failures stop a batch,
a generator can already have advanced to its end; explicit arrays make the full
input experiment reproducible independently of that consumption detail.

## Random, antithetic and Sobol draws

Sobol uses a balanced power-of-two set in a dimension equal to
`periods * channels`. Normal Sobol draws apply an inverse-normal transformation.
Antithetic normal pairs are `z` and `-z`. Uniform pairs are `u` and `1-u`.
Within a paired or Sobol design, the draws are dependent. Standard errors for the
mean that assume independent and identically distributed draws do not apply.
See
[SciPy's QMC discussion](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html).

## Results and memory

Streaming moments avoid retaining all trajectories. Full covariance is quadratic
in output dimension; diagonal covariance stores only pointwise variances.
`failure="collect"` records failed replications explicitly, so accepted counts
are part of interpreting any moment estimate. A generated parameter-uncertainty
bootstrap is a separate parameter-inference service, not a mode of `run_experiment`.

Eligible globally affine systems can share an exact operator and factorization.
Every realization still checks its own original residuals. Nonlinear or
conditional systems use independent solves.

Both covariance modes use divisor `successes-1`. With fewer than two successes,
the variance is unavailable.

## Pointwise simulated quantiles

Empirical quantiles require retained successful paths. TSEMA uses linear
interpolation separately at each variable/date and reports the number of
successes and failures, alongside the perturbed channels. They condition on the
model, parameter values, initial history, boundaries and the specified shock
distribution. They are neither simultaneous confidence bands nor automatically
calibrated prediction intervals. Failure collection can select a different
population; increasing replications does not correct a misspecified experiment.

## Targets and policy search

A target specifies desired endogenous values and controllable policy instruments.
TSEMA requires a full-column-rank sensitivity matrix with respect to the controls;
bounds, residual tolerances and instrument scales are explicit. Every unweighted
target residual must meet its declared tolerance. Underdetermined
control problems are rejected rather than assigned a minimum-norm solution.

Policy search evaluates supplied candidates or an explicitly generated sample,
then can perform local constrained refinement. Candidate-best and locally
refined solutions do not establish a global optimum. Objective aggregation and
constraints on inputs versus trajectories must be declared.

The [API reference](../api-reference/api.md) and
[scenario workflows](../user-guide/scenario-analysis/what-if.md) describe supported
options. [Numerical methods](numerical-methods.md#ordinary-input-and-parameter-responses)
define local responses and their regularity conditions.

Use `sample_shocks` for explicit paired or Sobol arrays. Coefficient uncertainty
has a different sampling design; see [parametric bootstrap](parameter-inference.md#parametric-bootstrap).
