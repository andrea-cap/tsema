# TSEMA

[![CI](https://github.com/andrea-cap/tsema/actions/workflows/ci.yml/badge.svg)](https://github.com/andrea-cap/tsema/actions/workflows/ci.yml)
[![Python ≥ 3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python)](#install)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue)](https://github.com/andrea-cap/tsema/blob/master/LICENSE)
[![Total PyPI downloads](https://img.shields.io/pepy/dt/tsema?label=PyPI%20downloads)](https://pypi.org/project/tsema/)

TSEMA (**Time Series and Econometric Modeling and Analysis**) is a Python library
for time series analysis, econometric estimation and model simulation. Its main
capabilities are:

- **[Time series and datasets](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/time-series/data-preparation.md):**
  year/period indexing, metadata, missing values, alignment, transformations,
  moving windows, aggregation, resampling and CSV exchange.
- **[Model specification](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/model-specification/models.md):**
  behavioral equations, accounting identities, conditional equations, lags and
  leads; models defined in Python or TOML with optional `.eq` and CSV files.
- **[Estimation](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/estimation/linear-models.md):** OLS and 2SLS with
  coefficient restrictions, polynomial distributed lags and AR errors;
  SUR/GLS systems with shared coefficients and bounded nonlinear least squares.
- **[Diagnostics and inference](https://github.com/andrea-cap/tsema/blob/master/docs/concepts-and-methods/parameter-inference.md):**
  residual and stability tests, instrument relevance and Anderson–Rubin joint
  tests, coefficient intervals and HC0/HAC covariance estimates.
- **[Simulation and forecasting](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/model-specification/models.md#choose-simulation-modes-and-supply-the-required-data):**
  nonlinear simultaneous and forward-looking models, static/dynamic/forecast
  modes, Newton, Gauss–Seidel and trust-region solvers, and parameter continuation.
- **[Scenarios and policy](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/scenario-analysis/what-if.md):**
  baseline/shock comparisons, imposed endogenous paths, equation adjustments,
  input/parameter sensitivities, one-sided responses, target solving and policy search.
- **[Uncertainty](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/scenario-analysis/stochastic-experiments.md):**
  coefficient bootstrap, stochastic simulations with correlated or paired shocks,
  and pointwise empirical quantiles of simulated paths.
- **[Forecast evaluation](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/forecasting/backtesting.md):** quarterly
  rolling-origin backtests with re-estimation, selectable naive/seasonal benchmarks
  and MAE/RMSE by forecast horizon.

See [capabilities and limits](https://github.com/andrea-cap/tsema/blob/master/docs/concepts-and-methods/scope.md) for method
applicability and statistical assumptions.

TSEMA requires **only NumPy and SciPy**. Optionally, **pandas** enables data exchange between TSEMA objects and pandas DataFrames.

Models, data and results are immutable objects: experiments return new results while
preserving their inputs. Estimation samples and numerical options are explicit.

[User Guide](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/README.md) ·
[API reference](https://github.com/andrea-cap/tsema/blob/master/docs/api-reference/api.md)

## Install

With Python 3.12 or newer, install TSEMA from PyPI.

```bash
python -m pip install tsema
# With the optional pandas adapter:
python -m pip install 'tsema[pandas]'
```

From a local checkout, run `python -m pip install .` or
`python -m pip install '.[pandas]'` from the project directory.

## Time series and datasets

```python
from tsema import Dataset, Series

activity = Series([3, 5, 7, 9], start=(2023, 2), freq="Q", metadata={"unit": "index"})
assert activity.at((2023, 3)) == 5
assert activity.difference().values.tolist() == [2, 2, 2]
data = Dataset({"activity": activity})
```

Each series has its own `year,frequency,name` triplet, for example `year,Q,gdp,year,M,prices`.

Use `read_csv`/`write_csv` to exchange self-contained datasets. Exchange with *pandas*
is optional through `to_frame`/`from_frame`.

See [series basics](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/getting-started/series.md),
[data preparation](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/time-series/data-preparation.md) and
[supported frequencies](https://github.com/andrea-cap/tsema/blob/master/docs/concepts-and-methods/time-and-data.md#supported-frequencies).

## Dates and periods

Series use `(year, period)` labels: `(2024, 2)` means Q2 with `freq="Q"`, or February
with `freq="M"`. Array positions remain zero-based. `freq="D"` uses 366 annual
slots and `freq="W"` uses 53; actual civil dates and ISO weeks require explicit
`Calendar.gregorian_day()` and `Calendar.iso_week()` calendars.

See [time indices and calendar semantics](https://github.com/andrea-cap/tsema/blob/master/docs/concepts-and-methods/time-and-data.md).

## Equation models

In this example, two behavioral equations and an accounting identity describe a small quarterly economy. Flows are in billions of constant-price currency units per quarter.

This example uses given coefficient values (i.e. parameters are calibrated). The linked guide estimates `consumption` and `investment` from observations; the `income` identity requires no estimation.

```python
from tsema import Dataset, Model, Series, compare_scenarios

model = Model.from_equations(
    """
    consumption = c0 + persistence*lag(consumption, 1) + propensity*lag(income, 1)
    investment = i0 + accelerator*lag(income - lag(income, 1), 1)
    income = consumption + investment + government
    """,
    inputs=("government",),
    parameters={"c0": 2.0, "persistence": 0.2, "propensity": 0.5,
                "i0": 5.0, "accelerator": 0.15},
)
data = Dataset({
    "consumption": Series([51], start=(2023, 4), freq="Q"),
    "income": Series([100, 101], start=(2023, 3), freq="Q"),
    "government": Series([30, 30, 30, 30], start=(2024, 1), freq="Q"),
})
baseline = model.solve(start=(2024, 1), end=(2024, 4), data=data)
shock = model.solve(
    start=(2024, 1), end=(2024, 4),
    data=Dataset({**data, "government": Series([35, 30, 30, 30], start=(2024, 1), freq="Q")}),
)
comparison = compare_scenarios(baseline, {"baseline": baseline, "shock": shock})
assert comparison.columns == ("period", "variable", "scenario", "value", "baseline", "difference")
```

The function parameter `data` replaces the whole mapping: preserve required history when adding future
inputs. `adjustments` are additive equation-unit terms; `exogenized` imposes an
endogenous path and replaces its equation on those dates, changing model closure.
A conditional policy simulation does not establish a causal effect.

See the [complete economy example](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/scenario-analysis/small-economy.md),
[explicit prepare/solve workflow](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/model-specification/models.md#prepare-a-model-for-repeated-analysis)
and [solver settings](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/simulation/solver-settings.md).

## Run a model from a TOML file

**`model.toml`**:

```toml
name = "simple-response"
equations = ["out = 2 + 3 * in"]
[[variables]]
name = "in"
role = "exo"
```

```python
from tsema import Model

model = Model.from_file("model.toml")
result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y", data={"in": 4.0})
assert abs(result.trajectory["out"][0] - 14) < 1e-9
```

One TOML format supports declarations, optional data and solver settings.
Equations can live in `.eq` and observations in CSV; `model.to_file(...,
layout="split")` writes the separate files. File paths resolve relative to TOML.

See the [TOML/.eq/CSV guide](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/model-specification/files.md) and
[format reference](https://github.com/andrea-cap/tsema/blob/master/docs/api-reference/model-format.md).

## Estimation, forecasting and uncertainty

Start with [estimating coefficients](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/getting-started/estimation.md),
then [preserve history and check forecast inputs](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/forecasting/forecasts.md).
A forecast uses supplied input paths and conditioned disturbances; it is not
automatically a prediction interval.

- [Quarterly rolling-origin backtests](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/forecasting/backtesting.md):
  refit at each origin, compare simple benchmarks and report errors by horizon.
- [IV, restrictions, AR errors and instrument diagnostics](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/estimation/linear-models.md).
- [Error-correction models](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/estimation/error-correction.md):
  short-run differences, long-run disequilibrium and residual diagnostics.
- [Joint and nonlinear estimation](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/estimation/systems-and-nonlinear.md).
- [Coefficient bootstrap](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/estimation/bootstrap.md) and
  [simulation quantiles](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/scenario-analysis/stochastic-experiments.md#summarize-pointwise-trajectory-quantiles):
  different uncertainty sources and conditional interpretations.

## Documentation

- [User Guide](https://github.com/andrea-cap/tsema/blob/master/docs/user-guide/README.md): three introductory lessons, then
  operational workflows by econometric task.
- [API Reference](https://github.com/andrea-cap/tsema/blob/master/docs/api-reference/README.md): public contracts and navigation
  by topic.
- [Concepts and Methods](https://github.com/andrea-cap/tsema/blob/master/docs/concepts-and-methods/README.md): assumptions,
  mathematical conventions, numerical methods and limitations.

## Contributing

The development of this library has been supported by AI-assisted software engineering tools.

Architectural decisions, methodological choices, and responsibility for the correctness and quality of the software remain with the author.

See [CONTRIBUTING.md](https://github.com/andrea-cap/tsema/blob/master/CONTRIBUTING.md) for environment setup, documentation style
and checks.

## License

Original contributions are copyright 2026 **Andrea Capitanelli** (email: `andrea.cap.dev@icloud.com`), licensed under
[GPL-3.0-only](https://github.com/andrea-cap/tsema/blob/master/LICENSE).

Dependency and third-party rights retain their own terms.
See [COPYRIGHT](https://github.com/andrea-cap/tsema/blob/master/COPYRIGHT) for the copyright notice.
