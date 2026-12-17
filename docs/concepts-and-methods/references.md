# Scientific references

These papers, textbooks and technical references provide background on the
methods and numerical tools used throughout the documentation. For TSEMA's
options and defaults, see the [API Reference](../api-reference/README.md).

| Topic | Reference |
|---|---|
| Civil dates and ISO weeks | [Python datetime](https://docs.python.org/3/library/datetime.html) |
| Array shapes and scalar broadcasting | [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) |
| Rank-revealing least squares | [SciPy least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html) |
| Equality-restricted parameter spaces | [SciPy null space](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.null_space.html) |
| Polynomial distributed lags | Almon, S. (1965), *The Distributed Lag Between Capital Appropriations and Expenditures*, Econometrica 33(1), 178–196, [DOI](https://doi.org/10.2307/1911894) |
| Ordinary and generalized least squares | [statsmodels linear regression](https://www.statsmodels.org/stable/regression.html) |
| Instrumental-variable regression | [statsmodels 2SLS](https://www.statsmodels.org/stable/generated/statsmodels.sandbox.regression.gmm.IV2SLS.html) |
| Weak-instrument-robust inference | Andrews and Stock (2005), [Inference with Weak Instruments](https://stock.scholars.harvard.edu/publications/inference-weak-instruments). Andrews, Stock and Sun (2019), [Weak Instruments in Instrumental Variables Regression: Theory and Practice](https://doi.org/10.1146/annurev-economics-080218-025643). |
| Error correction and cointegration | Engle and Granger (1987), [Representation, Estimation, and Testing](https://doi.org/10.2307/1913236) |
| Autoregressive regression errors | [statsmodels GLSAR](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.GLSAR.html) |
| System regression | [linearmodels mathematical formulas](https://bashtage.github.io/linearmodels/system/mathematical-formula.html) |
| Nonlinear least squares | [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) |
| Sparse factorization | [SciPy sparse LU](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html) |
| Estimating equations and HAC | [statsmodels GMM](https://www.statsmodels.org/stable/gmm.html), [HAC covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) |
| Forecast distributions and prediction intervals | Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, [Section 5.5](https://otexts.com/fpp3/toolbox.html#distributional-forecasts-and-prediction-intervals) |
| Rolling-origin forecast evaluation | Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, [Section 5.10](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation) |
| Explicit random generation | [NumPy Generator](https://numpy.org/doc/stable/reference/random/generator.html) |
| Quasi-Monte Carlo | [SciPy QMC](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html) |
| TOML syntax | [TOML 1.0](https://toml.io/en/v1.0.0), [Python tomllib](https://docs.python.org/3/library/tomllib.html) |

When checking numerical equivalence between implementations, compare the
selected observations, weights, AR filters, covariance conventions and stopping
rules. Defaults can differ even when an estimator or solver has the same name.
