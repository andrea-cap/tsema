# Capabilities and limits

Choose a method for the mathematical and statistical question: not every estimator or solver applies to every model.

| Area | Available | Main limits |
|---|---|---|
| Regular observations | Labelled immutable series/datasets, transformations, windows, resampling, metadata and exchange | Frequency conversion and missing-value policies must be explicit |
| Equation-by-equation estimation | OLS, 2SLS, linear equalities, polynomial lags, conditional AR errors | OLS requires exogenous regressors. 2SLS can handle endogenous regressors with valid instruments. Missing rows are never dropped automatically. |
| IV diagnostics | First-stage fits, partial R², classical F or HC0/HAC relevance tests; Anderson–Rubin for a specified joint null | Unrestricted 2SLS without AR errors only; numerical perfect prediction makes relevance unavailable; no confidence-set inversion or joint-rank strength statistic |
| Linear system estimation | Balanced SUR/known-covariance GLS, shared coefficients and equalities | No joint AR/IV system or 3SLS; common selected periods required |
| Nonlinear estimation | Nonlinear least squares on observed data with parameter bounds | No nonlinear IV or full-information likelihood; local identification required |
| Parameter uncertainty | Conditional covariance, joint beta/AR HC0/HAC, fixed-design/callback bootstrap | No automatic predictive bands or BCa intervals; assumptions differ by method |
| Dynamic simulation | Newton, Gauss-Seidel, dogleg trust region, leads, imposed paths and explicit continuation | No global uniqueness/convergence guarantee; boundaries must be supplied |
| Forecast evaluation | Quarterly rolling-origin refits, selectable naive/seasonal-naive benchmarks, horizon-specific MAE/RMSE; explicit ex-ante/ex-post/scenario inputs and origin vintages | No automatic information-set audit, release archive or independent-error test for overlapping horizons |
| Simulation quantiles | Pointwise empirical quantiles of retained successful paths, perturbation sources and success/failure counts | Not simultaneous bands or automatically calibrated predictive intervals; failures can select the reported distribution |
| Responses | Input and scalar-parameter derivatives, forward/adjoint implicit responses, one-sided directional estimates | Ordinary derivatives require local regularity; numerical directional stabilization is not a limit proof |
| Control and experiments | Target solving with rank checks, sampled/local policy optimisation, scenarios, explicit/random/paired/Sobol draws | No global optimum guarantee; failed samples affect interpretation |
| Persistence | TOML model/data/solver envelope, `.eq`, CSV and dataset exchange | Fitted-result objects are not serialized as model fields |

For conditional AR inference, TSEMA treats the fitted AR coefficients as fixed.
For SUR, parameter uncertainty is conditional on the fitted weighting covariance.
Nonlinear least-squares covariance relies on a local approximation and
homoskedastic errors. Joint sandwich inference is asymptotic. See the
[estimation methods](estimation.md) and [inference assumptions](parameter-inference.md).

In a nonlinear model, the path at zero future innovations can differ from the
expected path. See [conditional forecasts](simulation-and-forecasting.md#conditional-deterministic-forecasts)
and [what solver convergence establishes](simulation-and-forecasting.md#what-solver-convergence-establishes).

A confidence set based on Anderson–Rubin requires inverting the test over
candidate values of the full vector of endogenous coefficients. The resulting
set can be unbounded or disconnected.

For choices and defaults, see [the API](../api-reference/api.md). For assumptions,
see [estimation](estimation.md), [inference](parameter-inference.md),
[numerical methods](numerical-methods.md) and [experiments](experiments.md).
The [User Guide task index](../user-guide/README.md#choose-a-task) maps each
main problem family to a complete runnable example.
