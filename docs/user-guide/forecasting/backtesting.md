# Evaluate quarterly forecasts at rolling origins

<!-- executable-example -->

This guide measures forecast errors on observations after each forecast origin.
The first example uses synthetic quarterly data to explain the procedure. The
second uses a fixed US consumption dataset. Both refit at each origin and
compare horizons one to four with naive and seasonal-naive forecasts.

## Declare the information available at each origin

| Evaluation | Future exogenous inputs | Interpretation |
|---|---|---|
| `ex_ante` | Forecasts or known plans supplied at the origin | Conditional forecast evaluation; a provider must not read future observations |
| `ex_post` | Subsequently observed regressors | Conditional ex-post simulation; not an operational ex-ante forecast |
| `scenario` | Deliberately imposed paths | Scenario evaluation under those paths; errors are not general forecast skill |

```python
import numpy as np
from tsema import Dataset, Model, Series, backtest

rng = np.random.default_rng(42)
n = 72
x = rng.normal(size=n)
y = np.zeros(n)
for t in range(1, n):
    y[t] = 1 + 0.5*y[t-1] + 0.8*x[t] + rng.normal(scale=0.2)
data = Dataset({"x": Series(x, start=(2000, 1), freq="Q"),
                "y": Series(y, start=(2000, 1), freq="Q")})
model = Model.from_equations(
    "y = a + persistence*lag(y, 1) + effect*x", inputs=("x",),
    parameters={"a": None, "persistence": None, "effect": None},
)
origins = tuple(data["y"].index.at(t) for t in range(39, 68))
fit_options = {"estimate": ("a", "persistence", "effect")}

# An origin-available zero-mean input forecast for this synthetic x process.
def input_forecast(history, index):
    assert history["y"].index.last.ordinal < index.first.ordinal
    return Dataset({"x": Series(np.zeros(len(index)), index=index)})

ex_ante = backtest(
    model, data, target="y", origins=origins, horizon=4,
    information="ex_ante", future_inputs=input_forecast,
    fit_options=fit_options, estimation_start=(2000, 2),
)
ex_post = backtest(
    model, data, target="y", origins=origins, horizon=4,
    information="ex_post", fit_options=fit_options, estimation_start=(2000, 2),
)
assert len(ex_ante.parameters) == len(origins)
assert len(ex_ante.accuracy.rows) == 12  # 3 methods x 4 horizons
assert len(ex_ante.errors.rows) == len(origins)*4*3
```

Print the model's mean absolute error (MAE) and root mean squared error (RMSE).
The benchmark rows use the same origins and horizons.

```python
print("horizon    MAE   RMSE")
for method, variable, horizon, n, bias, mae, rmse in ex_ante.accuracy.rows:
    if method == "model":
        print(f"{horizon:7d} {mae:6.4f} {rmse:6.4f}")
```

| Horizon | Model MAE | Model RMSE |
|---|---:|---:|
| 1 | 0.4924 | 0.6277 |
| 2 | 0.5334 | 0.6331 |
| 3 | 0.5840 | 0.6761 |
| 4 | 0.6251 | 0.7497 |

For these synthetic data, model error rises with horizon. This is a result of
this experiment, not a monotonicity guarantee for other models or samples.

`errors` records the origin, target period, horizon, variable, method, forecast,
actual and forecast-minus-actual error. `accuracy` reports count, mean error,
MAE and RMSE by variable, horizon and method. Zero is a valid observation.
Set `window=24` to fit on the most recent 24 quarters at each origin. This
replaces the expanding sample defined by `estimation_start` while keeping
earlier observations available for lag evaluation. A failed origin stops the
backtest. Errors from overlapping horizons can share shocks, so the table is a
descriptive comparison of model accuracy.

## Separate input assumptions from predictive skill

```python
def planned_input(history, index):
    return Dataset({"x": Series(np.ones(len(index)), index=index)})

scenario = backtest(
    model, data, target="y", origins=origins[:2], horizon=4,
    information="scenario", future_inputs=planned_input,
    fit_options=fit_options, estimation_start=(2000, 2),
)
assert scenario.information == "scenario"
assert ex_ante.errors.metadata["vintages"].startswith("latest vintage")
```

At origin `T`, `backtest()` refits on observations with reference periods up to
and including `T`, then forecasts from `T+1` onward. It reserves later target
observations for scoring. `ex_post` uses future regressors from `data`. A smaller error under
that conditioning gives no evidence that those inputs were forecastable.
When writing `future_inputs`, also check any external datasets it reads for
observations that would have been unavailable at the origin.

An exogenous `lead()` can require forecasts beyond the last scored period. A
lead inside the estimation equation can also make the final estimation rows
depend on data after the origin. `backtest()` raises an error when the required
observations are unavailable. Use separate fitting and forecast calls if you
need a custom estimation cutoff or terminal conditions.

## Account for releases and revisions

Supply `vintages(origin)` returning the dataset actually available at that
origin, respecting publication lags and historical revisions. An observation
for a period before `T` may have been published later or revised. Without the
callback, the history comes from the same data snapshot at every origin. Scoring
uses actuals from `data` in either case. State whether they are first releases or
revised observations.

With optional pandas support, convert the result tables using `to_frame()`.
For example, `to_frame(ex_ante.errors, include_calendar=True).to_csv(path, index=False)`
keeps explicit calendar columns in the exported errors. See the
[forecast evaluation assumptions](../../concepts-and-methods/simulation-and-forecasting.md#rolling-origin-evaluation).

## Choose benchmarks and state their data requirements

The `naive` benchmark repeats the target value observed at the origin. The
`seasonal_naive` benchmark repeats the latest observed value for the same
quarter of the year. For horizons 5–8, it repeats the same four-quarter pattern
used for horizons 1–4, using observations available at the origin. The default
includes both benchmarks. Use `benchmarks=("naive",)` to select only the first
or `benchmarks=()` to score only the model. Each selected benchmark has its own
history requirements, in addition to those of the fit.

A missing benchmark observation produces an error identifying the origin, the
benchmark and the required period. If an actual used for scoring is missing
or outside the observed range, the error identifies the origin, target,
period and horizon. Benchmark names must be supported, unique strings.

## US real consumption: a fixed public-data snapshot

The shared [US consumption bundle](../../../examples/models/us-consumption)
contains `data.csv` (1959 Q1–2009 Q3), its source and SHA-256 checksums. These are
public-domain statsmodels `macrodata` observations sourced from FRED and accessed
December 15, 2009, as recorded in the
[dataset description](https://github.com/statsmodels/statsmodels/blob/v0.14.6/statsmodels/datasets/macrodata/data.py).
Consumption and disposable personal income are in billions of chained 2005 US
dollars, seasonally adjusted annual rates. We use quarterly `100*Δlog(level)`;
we do not annualize growth or seasonally adjust the already adjusted data.

Save the model files below, or use those in the bundle, with `data.csv`:

**`growth.toml`**:

```toml
name = "us-consumption-growth"
equation_files = ["growth.eq"]
[[variables]]
name = "income_growth"
role = "exo"
[[parameters]]
name = "a"
[[parameters]]
name = "persistence"
[[parameters]]
name = "income_effect"
```

**`growth.eq`**:

```text
consumption_growth = a + persistence*lag(consumption_growth, 1) + income_effect*income_growth
```

```python
from tsema import read_csv

us_levels = read_csv("data.csv")
us_growth = Dataset({f"{name}_growth": 100*Series(np.log(s.values), index=s.index).difference()
                     for name, s in us_levels.items()})
us_model = Model.from_file("growth.toml")
us_origins = tuple(p for p in us_growth["consumption_growth"].index
                   if (1990, 4) <= p.label <= (2008, 3))

def income_forecast(history, index):
    # Random-walk income level: future income log growth is zero.
    return Dataset({"income_growth": Series(np.zeros(len(index)), index=index)})

us_options = dict(target="consumption_growth", origins=us_origins, horizon=4,
                  fit_options={"estimate": ("a", "persistence", "income_effect")},
                  estimation_start=(1959, 3))
us_ex_ante = backtest(us_model, us_growth, **us_options,
                      information="ex_ante", future_inputs=income_forecast)
us_ex_post = backtest(us_model, us_growth, **us_options, information="ex_post")
assert len(us_origins) == 72
print("evaluation method          h    MAE   RMSE")
for evaluation, report in (("ex_ante", us_ex_ante), ("ex_post", us_ex_post)):
    for method, variable, horizon, n, bias, mae, rmse in report.accuracy.rows:
        print(f"{evaluation:10s} {method:15s} {horizon} {mae:6.4f} {rmse:6.4f}")
        assert n == 72
```

Selected ex-ante comparisons, in quarterly log percentage points:

| Horizon | Model MAE | Naive MAE | Model RMSE | Naive RMSE |
|---|---:|---:|---:|---:|
| 1 | 0.4304 | 0.4252 | 0.5368 | 0.5435 |
| 2 | 0.4497 | 0.4471 | 0.5640 | 0.5514 |
| 3 | 0.4606 | 0.3778 | 0.5754 | 0.4912 |
| 4 | 0.4637 | 0.5017 | 0.5782 | 0.6555 |

The naive forecast wins both measures at horizons two and three; at horizon one
it wins MAE but not RMSE. The fitted model is not uniformly better, and a
benchmark win is evidence against assuming that more estimated structure improves
forecast skill. Compare the same origin set and loss function before choosing a
method; do not select a favorable horizon after inspecting results. No test of
statistical superiority is supplied for these overlapping errors.

At horizon one the ex-post model RMSE is 0.4893 versus 0.5368 ex ante, but it uses
observed future income growth. That is privileged information, not an operational
forecast improvement. The ex-ante zero-growth income assumption must be assessed
separately. These predictive regressions do not identify a causal consumption
response to income interventions.

This is one December-2009 historical data snapshot: it does not reproduce release
lags or revisions actually available at the 72 origins. Even the ex-ante-labelled
exercise is therefore **pseudo-real-time**, ex ante only with respect to future
input paths. Origins end at 2008 Q3 so all four outcomes exist through 2009 Q3;
no failed origin is removed. Reproduce the full tables offline with
`python examples/us_consumption.py` from the project directory. For an assessment
of the long-run relation, see [the empirical ECM example](../estimation/error-correction.md#us-consumption-assess-the-long-run-hypothesis).
