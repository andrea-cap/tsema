# Test suite

After setting up the environment, run the suite with doctests and coverage.
See [CONTRIBUTING.md](../CONTRIBUTING.md) for the full check sequence.

```bash
.venv/bin/python -m pytest tests --doctest-modules src/tsema --cov=tsema --cov-fail-under=90
```

The suite uses analytical answers, independently constructed matrix problems,
systems with known solutions, seeded synthetic observations and checks of
invariants under transformations. Some tests use the bundled US consumption
snapshot. The test data are available locally. Install the optional pandas
and statsmodels dependencies to include the tests that require them.

Coverage measures which statements the tests execute. Analytical checks and
case-specific assertions verify the numerical results.

| Area | Checks |
|---|---|
| Time series and datasets | Calendar coordinates, immutable values and metadata, support and missing masks, rolling arithmetic, stock/flow conversion and exchange |
| Equations and models | Safe bounded parsing, symbol and dependency validation, branch/domain rules, immutable overrides and application/service parity |
| Estimation and inference | OLS/IV, equalities, polynomial lags, conditional AR samples, SUR/GLS, nonlinear fitting, covariance, diagnostics and bootstrap assumptions |
| Simulation and analysis | Simultaneous systems and leads, solver acceptance, dense and sparse backends, continuation, imposed paths, tracking, ordinary and one-sided responses, targets and constrained policies |
| Forecast evaluation | Refits at rolling origins, input information sets, naive benchmarks and errors by horizon |
| Experiments | Explicit shock roles, paired/Sobol draws, analytical moments, covariance storage, failure policies and memory/work limits |
| Persistence | TOML, `.eq` and CSV round-trips, public exports and dependency boundaries |
| Documentation | Isolated README, User Guide and standalone examples, bundled inputs, docstring contracts and link validation |

Documentation tests use the checkout or source distribution. They stage model
and data files in temporary directories and run examples in fresh Python
processes. They also compare documented parameters with public signatures.
The documentation build regenerates the API reference from Python declarations
and docstrings. The artifact checker inspects built distributions and tests the
wheel in isolation. See the [project checks](../scripts/README.md).
