# Runnable examples

Run the scripts with TSEMA installed. From the project directory, for example,
use `.venv/bin/python examples/scenarios.py`. Most scripts check their results
against calculations with synthetic data. The US consumption script uses a
bundled historical dataset.

| Script | What it demonstrates |
|---|---|
| [`time_series.py`](time_series.py) | Replace observations in a scenario dataset and calculate first differences. |
| [`model_persistence.py`](model_persistence.py) | Solve the same recurrence from inline and split files, then save and reload it in a different directory. |
| [`equations/evaluate.py`](equations/evaluate.py) | Load the model declarations, evaluate one equation at a specified date and inspect its lags and leads. |
| [`econometrics.py`](econometrics.py) | Estimate a regression by OLS, simulate it, measure input sensitivity and solve an inverse target. |
| [`scenarios.py`](scenarios.py) | Combine input shocks and equation adjustments, keep pointwise variances, meet two targets simultaneously and screen policy candidates with a control constraint. |
| [`observation_models.py`](observation_models.py) | Estimate a mean percentage change and convert it to a forecast in level units using the previous observed level. |
| [`responses.py`](responses.py) | Measure analytic input and parameter responses, then calculate one-sided responses at a production floor. |
| [`calendars.py`](calendars.py) | Sum leap-February daily flows into within-month partitions and verify the calendar survives CSV exchange. |
| [`us_consumption.py`](us_consumption.py) | Backtest quarterly US consumption growth offline. Add `--ecm` for long-run and residual diagnostics after installing the [optional requirements](requirements.txt). |

## Model files for the User Guide

Use the model and data files below with the corresponding chapters of the
[User Guide](../docs/user-guide/README.md). Some guides generate their observations in Python.

- [Shared-slope GLS and bounded nonlinear fitting](models/estimation) use separate
  TOML and equation files.
- The [forward-looking asset-price model](models/forward-looking) uses an
  endogenous lead, dividend inputs and a terminal price.
- The [baseline dynamic model](models/scenarios) supports the what-if, stochastic,
  targeting and imposed-path examples.
- [Advanced regressions](models/advanced-regression) cover IV and restricted AR fitting.
- [Data preparation](models/data-preparation) uses monthly flows, stocks and a fallback source.
- [Distributed lags](models/distributed-lags) use polynomial input-response weights.
- The [small economy](models/small-economy) has two estimated behavioral equations
  and an accounting identity. Generate the data and run the forecasts in the
  [guide](../docs/user-guide/scenario-analysis/small-economy.md).
- The [error-correction model](models/error-correction) has a calibrated long-run
  relation and an estimated adjustment coefficient. Generate synthetic observations in the
  [guide](../docs/user-guide/estimation/error-correction.md).
- The [US consumption bundle](models/us-consumption/README.md) provides fixed
  historical data, source information and checksums for the growth backtest and the ECM.

## Example data

The synthetic observations, shock draws and policy candidates are defined in the
scripts or model files. The US consumption example uses the bundled public-domain
observations. Every example can run with local inputs once its dependencies are
installed. See [LICENSE](../LICENSE) and [COPYRIGHT](../COPYRIGHT) for project notices.
