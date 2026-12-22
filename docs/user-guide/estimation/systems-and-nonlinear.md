# Estimate systems of equations and nonlinear models

<!-- executable-example -->

The first example estimates a slope shared by two equations. The second
estimates a parameter that enters an equation nonlinearly. Both use synthetic
responses generated from known parameters, so you can check the fitted values
against the values used to generate the data.

The equations and model declarations live in files; Python prepares the
observations and selects the estimation task. Save each file below in your
working directory. The same files are bundled in
[examples/models/estimation](../../../examples/models/estimation).

## Share a slope across two equations

**`system.toml`**:

```toml
name = "shared-slope"
equation_files = ["system.eq"]

[[variables]]
name = "x"
role = "exo"

[[variables]]
name = "w"
role = "exo"

[estimate]
y = ["a", "b"]
z = ["c", "b"]
```

**`system.eq`**:

```text
y = a + b*x
z = c + b*w
```

The outputs `y` and `z` are declared by the equations. The `[estimate]` table
declares three coefficients. Both equations use the same slope `b`. Load the model and supply observed data:

```python
import numpy as np
from tsema import Dataset, Model, Output, Series, differentiate_parameters

x = np.arange(8.0)
w = x[::-1].copy()
data = Dataset({
    n: Series(v, start=(2000, 1), freq="Q")
    for n, v in {"x": x, "w": w, "y": 1+2*x, "z": 3+2*w}.items()
})
model = Model.from_file("system.toml")
joint = model.fit_system(
    data=data, index=data["x"].index,
    error_covariance=[[2, 0.5], [0.5, 1]],
)
assert joint.names == ("a", "b", "c")
np.testing.assert_allclose(joint.coefficients, [1, 2, 3], atol=1e-12)
assert "GLS" in str(joint.summary())
assert model.spec.parameters[0].value is None
```

The intercepts are `a = 1` and `c = 3`, and the common slope is `b = 2`. The
returned vector follows `joint.names`, which is `("a", "b", "c")`. We supply
the error covariance explicitly, so the fit uses generalized least squares
(GLS). Feasible seemingly unrelated regressions (SUR) would instead estimate
that covariance from residuals. Both methods assume exogenous regressors.

## Estimate a nonlinear parameter and inspect its effect

In `y = exp(p*x)`, the parameter `p` is the derivative of `log(y)` with respect
to `x`. It is a semi-elasticity when `x` is measured in levels. We generate
observations with `p = 0.4` and then estimate it by nonlinear least squares in
the original units of `y`.

**`nonlinear.toml`**:

```toml
name = "nonlinear-response"
equation_files = ["nonlinear.eq"]

[[variables]]
name = "x"
role = "exo"

[estimate]
y = ["p"]

[[parameters]]
name = "p"
bounds = [-2.0, 2.0]
```

**`nonlinear.eq`**:

```text
y = exp(p*x)
```

Load this second model and supply its observations:

```python
grid = np.linspace(-1, 1, 12)
nonlinear = Model.from_file("nonlinear.toml")
observations = Dataset({
    "x": Series(grid, start=(2000, 1), freq="Q"),
    "y": Series(np.exp(0.4*grid), start=(2000, 1), freq="Q"),
})
estimated = nonlinear.fit_nonlinear(
    data=observations, index=observations["x"].index,
    initial={"p": 0.1},
)
np.testing.assert_allclose(estimated.coefficients, [0.4], atol=1e-9)
problem = nonlinear.prepare(
    start=(2003, 1), end=(2003, 1), data={"x": 1.0}, freq="Q",
    parameters=estimated.parameters,
)
response = differentiate_parameters(
    problem, parameters=("p",), outputs=(Output("y", problem.index.first),),
)
np.testing.assert_allclose(response.values, [[np.exp(0.4)]], rtol=1e-7)
```

At `x = 1`, the response is `exp(p)`. The example differentiates that response
at the fitted parameter while holding `x` and the boundary data fixed.

For estimator restrictions, covariance assumptions and alternatives, see
[advanced estimation options](#joint-linear-estimation).
Continue with [parameter uncertainty and simulation draws](bootstrap.md)
when you need repeated samples.

## Joint linear estimation

For a model without stored regressions, use
`model.fit_system(estimate={"y": ("a", "b"), "z": ("c", "b")}, ...)`.
A tuple is also accepted for a single-equation model. Alternatively, declare
ordinary OLS regressions without AR errors, or pass explicit `regressions` for
one call. Repeated names represent a single shared coefficient. Every equation
must list all estimated parameters it uses. `estimate` cannot replace stored
regression settings or be combined with `regressions`; omitting both uses the
stored declarations. Global coefficient equalities remain effective.

```python
from tsema import SystemOptions

options = SystemOptions(iterate=True, max_iterations=100, atol=1e-10, rtol=1e-8)
# fitted = model.fit_system(start=(2000, 1), end=(2020, 4), options=options)
# print(fitted.summary())
```

The default `iterate=False` performs two-step feasible SUR. Supply
`error_covariance` for known-covariance GLS. Its rows and columns follow the
order of the regression declarations or of the equation keys in `estimate`.
Iteration requires an estimated covariance. A covariance must be
positive definite at the selected rank tolerance; no ridge is added.
Rank is checked on the correlation matrix so equation units do not manufacture
singularity. `covariance_rtol` controls the symmetry check explicitly.

The sample must have exactly the same selected periods in every equation.
Different masks are rejected rather than intersected or filled. All global
parameter equalities involving estimated coefficients are enforced jointly;
parameter bounds are checked after the linear fit and violations raise. Use an
explicit reparameterization when a different constraint geometry is needed.
SUR assumes valid regressors: correlated equation errors do not make endogenous
regressors exogenous, and this service is not 3SLS or a joint AR estimator.

`fit_linear_system` accepts response and design mappings directly. `coefficient_names`
provides local column names; repeating a name across equations shares it. If
omitted, coefficients get distinct equation-qualified labels. No intercept is
added. Array rows must already represent the same observations.

## Nonlinear parameters

Pass starting values in `initial`. If you omit both `estimate` and `equations`,
TSEMA uses the model's default selection when available. Otherwise, without
an explicit selection, the names in `initial` determine which coefficients to
estimate. Starting values must match the selected names exactly. Calibrate every other parameter. Supply the observed paths, including
any lagged responses required by the equation transformations.

```python
from tsema import NonlinearOptions

options = NonlinearOptions(method="trf", max_evaluations=10000)
# fitted = model.fit_nonlinear(
#     start=(2000, 1), end=(2020, 4), initial={"elasticity": 0.5}, options=options,
# )
```

To select coefficients and equations, pass `estimate=("a", "b")` with
`equations=("y", "z")`. Alternatively, pass a map such as
`estimate={"y": ("a", "b"), "z": ("a", "b")}` and omit `equations`. The map's
keys set equation order, and the first occurrence of each coefficient sets its
position in the result. List each estimated coefficient in every selected
equation that uses it.

Use smooth equations without branches and supply observations for the full
sample. TSEMA rejects declarations that add IV, AR errors or equation-specific
sample bounds or masks to the selected equations. Express coefficient
equalities involving fitted parameters through a reparameterization. The
objective is the sum of squared residuals in equation units.

`trf` is the bounded default. `dogbox` is an explicit alternative. `lm` requires
unbounded parameters. Stopping tolerances, derivative step scale, rank tolerance and
evaluation/memory budgets are in `NonlinearOptions`. All prediction calls,
including finite-difference probes, count toward `max_evaluations`. Callback
derivatives are supported by `fit_nonlinear_arrays(response, predict, initial, jacobian=...)`.
`predict` and `jacobian` must be deterministic and side-effect free.
Callbacks are Python API arguments, never loaded from model files.

Least squares minimizes the unweighted sum of squared equation-unit residuals.
If equations have different variances or units, explicitly transform the array
response/prediction before fitting; do not interpret equal weighting as an
estimated statistical covariance. The local homoskedastic covariance is
withheld at active box bounds. A tiny residual is not required for statistical
regression, while local identification is. Local optimizer convergence does
not guarantee a global minimum.

## Inspect and use results

The model methods return a `JointFit` with a complete parameter mapping,
named coefficients, covariance, per-equation fitted values and residuals,
sample periods, settings and diagnostics. `fitted.infer()` gives labelled
marginal inference using a normal approximation under the stated conditional
and local assumptions.
`infer_parameters(fitted)` calls the same service. Sandwich options apply to
`LinearFit` only.
`fitted.summary()` and `summarize_fit(fitted)` use the same reporting service;
active bounds are reported with unavailable uncertainty. A joint summary does
not invent one global R-squared across equations with different units.

Pass `fit_result=fitted` to `model.forecast()` or use the fitted parameter mapping
when preparing a problem. The forecast checks the source model for compatibility.
Fitted values and residuals use the equation's units, including any response
transformation. These joint methods use the stored model-based covariance.
For robust or HAC inference on a separately fitted linear equation, see the
[assumptions for parameter inference](../../concepts-and-methods/parameter-inference.md).

See [SUR/GLS](../../concepts-and-methods/estimation.md#balanced-sur-and-shared-coefficients),
[nonlinear least squares](../../concepts-and-methods/estimation.md#nonlinear-least-squares) and
[the worked example](#share-a-slope-across-two-equations).
