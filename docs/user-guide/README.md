# User Guide

Examples need Python 3.12 or later, NumPy and TSEMA. The optional empirical ECM diagnostics use statsmodels (installation is explained in that chapter).

No data downloads are required, public-domain US data are bundled with source information.

See [econometric terminology](../concepts-and-methods/terminology.md) for the
distinction between model roles and statistical assumptions.

## Getting Started

Follow these three lessons in order. Together they cover time-indexed observations,
model inputs and boundaries, coefficient estimation and a deterministic forecast.

1. [Create a series and calculate changes](getting-started/series.md).
2. [Solve a simple dynamic model](getting-started/models.md).
3. [Estimate coefficients and forecast](getting-started/estimation.md).

After these lessons, choose a task below. Each example starts a fresh
calculation and pages with model files state which files to save or download.

Configuration recipes assume that a model already exists and identify advanced options
separately from the complete workflow.

## Choose a task

| Domain | Worked examples and operational instructions |
|---|---|
| Time Series | [Data preparation, aggregation and CSV exchange](time-series/data-preparation.md) |
| Model Specification | [Model specification, modes and interfaces](model-specification/models.md), [TOML, .eq and CSV](model-specification/files.md), [reuse conditions](model-specification/files.md#reuse-externally-sourced-models-and-data) |
| Model Estimation | [OLS, IV, restrictions, AR and diagnostics](estimation/linear-models.md), [systems of equations and nonlinear estimation](estimation/systems-and-nonlinear.md), [distributed lags](estimation/distributed-lags.md), [error correction](estimation/error-correction.md), [coefficient bootstrap intervals](estimation/bootstrap.md) |
| Model Simulation | [Simulation modes and data requirements](model-specification/models.md#choose-simulation-modes-and-supply-the-required-data), [solver settings and failures](simulation/solver-settings.md), [forward-looking equations](simulation/forward-looking.md), [imposed paths and adjustments](simulation/conditional-paths.md), [parameter continuation](simulation/solver-settings.md#solve-a-parameter-continuation-path) |
| Forecasting | [Forecasts, input checks and disturbance conditioning](forecasting/forecasts.md), [rolling-origin backtesting](forecasting/backtesting.md) |
| Scenario Analysis | [Small quarterly economy](scenario-analysis/small-economy.md), [what-if comparisons](scenario-analysis/what-if.md), [input/parameter sensitivities and one-sided responses](scenario-analysis/responses.md), [stochastic experiments and sampling designs](scenario-analysis/stochastic-experiments.md), [targets and policy search](scenario-analysis/targets-and-policy.md) |

A forecast here is a conditional deterministic path, not automatically a
prediction interval. Bootstrap coefficient uncertainty, input-shock experiments
and local responses answer different questions; choose the workflow for the
quantity you want to interpret.
