# Estimate and interpret an error-correction model

<!-- executable-example -->

An error-correction model combines short-run differences with a lagged long-run
disequilibrium. Here `x` and `y` are log indices, so their differences approximate
growth rates. We set the long-run coefficient to 1.5 and estimate the speed of
adjustment and the short-run response.

Save these files, bundled in
[examples/models/error-correction](../../../examples/models/error-correction).

**`model.toml`**:

```toml
name = "conditional-error-correction"
equation_files = ["model.eq"]
[[variables]]
name = "x"
role = "exo"
[[parameters]]
name = "long_run"
value = 1.5
[[parameters]]
name = "adjustment"
[[parameters]]
name = "short_run"
```

**`model.eq`**:

```text
y = lag(y, 1) + adjustment*(lag(y, 1) - long_run*lag(x, 1)) + short_run*(x - lag(x, 1))
```

Subtracting `lag(y, 1)` gives
`Δy[t] = adjustment*(y[t-1] - 1.5*x[t-1]) + short_run*Δx[t] + error[t]`.
The lagged levels measure the previous quarter's gap from the long-run relation.
A regression of differences alone would omit that gap. A regression of levels
can be spurious when the variables are integrated and lack a stationary linear
combination. The ECM specifies a candidate long-run relation whose validity must
be assessed with the data.

## Generate a cointegrated synthetic example

```python
import numpy as np
from tsema import Dataset, Model, Series

rng = np.random.default_rng(27)
n = 240
x = np.cumsum(rng.normal(scale=0.02, size=n))
y = np.zeros(n)
y[0] = 1.5*x[0]
for t in range(1, n):
    y[t] = y[t-1] - 0.25*(y[t-1]-1.5*x[t-1]) + 0.4*(x[t]-x[t-1]) + rng.normal(scale=0.005)
data = Dataset({"x": Series(x, start=(1960, 1), freq="Q"),
                "y": Series(y, start=(1960, 1), freq="Q")})
model = Model.from_file("model.toml")
fitted = model.fit(
    start=(1960, 2), end=(2019, 4), data=data,
    estimate=("adjustment", "short_run"),
)
assert abs(fitted.parameters["adjustment"] + 0.25) < 0.05
assert abs(fitted.parameters["short_run"] - 0.4) < 0.05
summary = fitted.summary()
print(summary)
diagnostics = summary.equations["y"].diagnostics
assert np.isfinite(diagnostics["durbin_watson"])
assert 1.4 < diagnostics["durbin_watson"] < 2.6
residuals = fitted.equations["y"].residuals
assert np.isfinite(residuals).all()
```

With `x` fixed and no new disturbance, an adjustment coefficient of −0.25
removes one quarter of the previous quarter's gap. The multiplier on the gap is
`1 + adjustment = 0.75`. In this scalar example the gap decays if
`abs(1 + adjustment) < 1`. The coefficient on `Δx` measures the immediate
response to a change in `x`. The calibrated value 1.5 describes the long-run
relation between their levels.

## Interpret diagnostics and assumptions

Inspect residual plots, serial dependence, heteroskedasticity and parameter
stability before using an empirical specification. Here Durbin–Watson is
descriptive because the equation includes a lagged dependent variable. The
standard statistic also requires consecutive periods. If the time-indexed
sample contains gaps, TSEMA reports it as unavailable. See the
[Durbin–Watson discussion](../../concepts-and-methods/estimation.md#durbinwatson-and-gaps-in-the-estimation-sample).

In the synthetic example, `x` is a random walk and `y - 1.5*x` follows a stable
AR(1) recursion with coefficient 0.75, initialized at zero. The spread therefore
has stationary dynamics after the effect of initialization dies out. For real
data, choose deterministic terms, lag orders and integration and cointegration
procedures appropriate to the economic system. TSEMA does not currently provide
unit-root tests, Engle–Granger critical values, Johansen estimation or a full VECM
estimator. Ordinary regression t statistics must not be used as residual-based
cointegration tests. Estimating the long-run vector first also changes inference;
the conditional covariance here treats 1.5 as fixed. Weak exogeneity of x and
valid conditional dynamics remain assumptions, not outputs of OLS.

See [linear-regression diagnostics](linear-models.md),
[forecast evaluation](../forecasting/backtesting.md) and
[error-correction methodology](../../concepts-and-methods/estimation.md#error-correction-models).

## US consumption: assess the long-run hypothesis

Use the [fixed US consumption bundle](../../../examples/models/us-consumption)
from the backtest. Keep `data.csv` alongside the two model files below. The
long-run regression and cointegration test use 1959 Q1 through 1990 Q4. The
short-run fit starts one quarter later because it uses lagged levels. The
proposed long-run relation uses natural logs of real consumption and disposable
personal income.

**`ecm.toml`**:

```toml
name = "us-consumption-conditional-ecm"
equation_files = ["ecm.eq"]
[[variables]]
name = "income"
role = "exo"
[[parameters]]
name = "long_run_intercept"
[[parameters]]
name = "long_run"
[[parameters]]
name = "a"
[[parameters]]
name = "adjustment"
[[parameters]]
name = "short_run"
```

**`ecm.eq`**:

```text
consumption = lag(consumption, 1) + a + adjustment*(lag(consumption, 1) - long_run_intercept - long_run*lag(income, 1)) + short_run*(income - lag(income, 1))
```

```python
from dataclasses import replace
from tsema import fit_linear, read_csv

real_levels = read_csv("data.csv")
logs = Dataset({name: Series(np.log(s.values), index=s.index) for name, s in real_levels.items()})
train_y = logs["consumption"].between((1959, 1), (1990, 4))
train_x = logs["income"].between((1959, 1), (1990, 4))
long_run_design = np.column_stack([np.ones(len(train_x)), train_x.values])
long_run = fit_linear(train_y.values, long_run_design)
calibrated = {"long_run_intercept": float(long_run.coefficients[0]),
              "long_run": float(long_run.coefficients[1])}
empirical_model = Model.from_file("ecm.toml")
empirical_model = replace(empirical_model, spec=replace(empirical_model.spec,
    parameters=tuple(replace(p, value=calibrated.get(p.name, p.value))
                     for p in empirical_model.spec.parameters)))
empirical_fit = empirical_model.fit(
    start=(1959, 2), end=(1990, 4), data=logs,
    estimate=("a", "adjustment", "short_run"),
)
print(empirical_fit.summary())
empirical_equation = empirical_fit.equations["consumption"]
assert empirical_equation.residuals.shape == (127,)
```

`replace` builds a model with the estimated long-run intercept and slope as
calibrated parameters. The long-run slope is about 0.9855 and the conditional
adjustment estimate is −0.1066. The coefficient `a` is the short-run intercept.

## Use optional statistical tools and inspect residuals

Install `python -m pip install -r examples/requirements.txt` from the project
directory for statsmodels 0.15.0 and its example-only requirements. It is not a
TSEMA runtime dependency. The following optional block runs when installed;
`python examples/us_consumption.py --ecm` runs the full empirical calculation.

```python
try:
    from statsmodels.tsa.stattools import adfuller, coint
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
    from statsmodels.regression.linear_model import OLS
except ImportError:
    print("Install examples/requirements.txt to run the optional empirical tests.")
else:
    for name, values in (("consumption", train_y.values), ("income", train_x.values)):
        levels_adf = adfuller(values, maxlag=4, regression="ct", autolag=None, result_object=True)
        differences_adf = adfuller(np.diff(values), maxlag=4, regression="c", autolag=None, result_object=True)
        print(name, "ADF level/difference p-values:", levels_adf.pvalue, differences_adf.pvalue)
    long_run_test = coint(train_y.values, train_x.values, trend="c", maxlag=4, autolag=None)
    sample = empirical_equation.sample
    residual_model = OLS(sample.response, sample.design, hasconst=True).fit()
    np.testing.assert_allclose(residual_model.resid, empirical_equation.residuals, atol=1e-10)
    bg = acorr_breusch_godfrey(residual_model, nlags=4, result_object=True)
    bp = het_breuschpagan(empirical_equation.residuals, sample.design, robust=True)
    print("Engle-Granger statistic/p-value:", (long_run_test.coint_t, long_run_test.pvalue))
    print("Breusch-Godfrey LM statistic/p-value:", (bg.lm, bg.lmpval))
    print("Koenker–Breusch–Pagan LM statistic/p-value:", bp[:2])
```

For the ADF tests, the p-values in levels are about 0.569 for consumption and
0.868 for income. Both first-difference p-values are below 0.001. This pattern
is consistent with unit roots in levels, although the tests cannot establish
their presence. The Engle–Granger test uses a constant and four augmentation
lags. It gives a statistic of about −2.382 and `p = 0.333`, so we fail to reject
the null of no cointegration. The residual-based test uses critical values that
account for estimating the long-run relation. See the
[statsmodels documentation for `coint`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html).

Breusch–Godfrey at four lags gives a p-value of about 0.0098 under its
auxiliary-regression assumptions, suggesting remaining serial dependence. The
Koenker–Breusch–Pagan test gives a nominal p-value of about 0.00033. Its
`robust=True` option relaxes the normality assumption but still relies on
independent errors. The evidence of serial dependence makes the usual
chi-square reference questionable for this test. Inspect the residual
autocorrelations and conditional mean before interpreting variance diagnostics.

The OLS summary treats the estimated first-stage intercept and slope as fixed,
so its short-run standard errors omit their estimation uncertainty. The
coefficient p-values use conventional OLS covariance and a Student's t reference.
Serial dependence, heteroskedasticity and lagged responses complicate that
interpretation. The adjustment coefficient's nominal p-value of about 0.00986
concerns the short-run fit conditional on the long-run estimates. The
Engle–Granger result addresses the separate question of cointegration.

The sample and specification are retained to make these limitations reproducible.
Reconsider lag structure, deterministic terms, breaks and the long-run
specification, then evaluate on a separately reserved sample. Robust or HAC
standard errors alone do not repair a wrong conditional mean, propagate the
first-stage uncertainty automatically or prove cointegration. BG is preferable
to applying ordinary Durbin–Watson critical values to lagged dependent
regressions. Optional residual plots and stability tests complement this review;
see [statsmodels regression diagnostics](https://www.statsmodels.org/stable/diagnostic.html).

The bundled observations are pinned independently of the optional tools version;
see the [dataset source information](../../../examples/models/us-consumption/README.md).
