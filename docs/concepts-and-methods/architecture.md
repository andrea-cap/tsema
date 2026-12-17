# Model architecture and numerical services

A model has three separate parts: mathematical declarations, supplied observations
and a numerical task. Files describe those parts, do not run an estimator or solver by themselves.

```mermaid
flowchart LR
    Files[TOML, equations, CSV] --> Model[Model declarations and data]
    Model --> Fit[Parameter estimation]
    Model --> Prepared[Prepared solution horizon]
    Fit --> Parameters[Fitted parameters and error states]
    Parameters --> Prepared
    Prepared --> Solve[Accepted solution path]
    Solve --> Analysis[Responses, targets and experiments]
```

## Immutable inputs and explicit tasks

`ModelSpec` holds variables, parameters, equations, restrictions and regression
settings. `Series` and `Dataset` hold observations with labels and metadata.
`Model` combines these with solver settings. Fitting returns estimates; it does
not update the declarations or the stored data. Preparing a problem binds one
horizon, data mapping, parameter configuration and scenario settings.

`model.fit()`, `model.prepare()` and `model.solve()` use the same services as
the corresponding standalone functions. `model.forecast()` resolves the
parameters and disturbance history, then calls `model.solve()` in forecast mode.
Inference, summaries and dataset combination also share services with their
standalone functions. The estimation service converts tuple or map coefficient
selections into regression declarations. Each call uses the assumptions and
numerical options of the selected estimator.

## One expression representation

Text equations are parsed into immutable expression nodes. Programmatically
constructed equations use those same nodes. Evaluation, regression matrix
construction,
residuals and derivatives consume that representation, with shared calendar,
branch and domain rules. Conditional expressions are evaluated only where their
branches are active, while structural analysis includes all possible branches.

Regression results retain the dependent variable, regressor and instrument
matrices, coefficient restrictions and estimation sample actually used.
Inference reads that sample rather than selecting another
estimator or rebuilding expressions. Text summaries display structured results;
they do not calculate alternative statistical formulas.

## Formats stay outside the numerical engine

Persistence modules validate TOML and CSV and convert them to canonical objects.
The model and numerical layers do not depend on an input format. Relative paths,
file limits and serialization are adapter responsibilities. Pandas exchange is
optional and loaded when requested. A saved model does not contain executable
callbacks or solver workspaces.

## Reuse numerical work without changing the problem

**Between prepared problems**, TSEMA can share the immutable dependency
structure when the model object, horizon and mode match. Each calculation
allocates its own numerical workspace.

**Within one solve**, TSEMA can cache expression values that are independent of
the candidate solution. **Within one numerical Jacobian assembly**, it can
also reuse unperturbed values of subexpressions unaffected by a perturbation.
It discards that second cache before assembling the next Jacobian. When a
dependency set is large, a conservative representation limits metadata growth
and may rule out reuse. Each calculation applies the usual derivative steps,
branch evaluation, domain checks and root acceptance criteria.

When simulation equations are linear jointly in the endogenous values and
perturbed inputs, with an optional constant term (an affine system), experiments
can share an exact operator/factorization across
multiple right-hand sides. Each realization still checks its original residuals
and domains. Ordinary responses share factors at one accepted solution; they do
not assume that a factor remains valid at another nonlinear state.

The [API reference](../api-reference/api.md) lists supported entry points.
