# Parameter inference and coefficient bootstrap

Estimation and inference answer separate questions. `fit` estimates the regression
coefficients `beta` and any autoregressive (AR) error coefficients `phi` using the
declared OLS/IV estimating equations. `infer_parameters` uses those estimates
and the estimation sample; it does not refit the model.

## Conditional default

`method="conditional"` returns the fitted regression covariance. Classical OLS
uses Student's t reference distribution with the fitted residual degrees of freedom;
IV/AR uses a normal asymptotic reference distribution. AR coefficients are not included
in this result, since the conditional covariance treats `phi` as fixed.

## Joint estimating-equation covariance

Write `beta = b0 + N theta` for the same orthonormal restriction basis used in `fit`.
Let `W_phi` be the AR filter of order `p`. It subtracts the fitted AR terms and
retains rows `t = p, ..., n-1`. For `p = 0`, it is the identity. Define the
residual `u = y - X beta`, the innovation `e = W_phi u` and the filtered design
for the free coefficients `A = W_phi X N`. For OLS, the score row for the free
coefficients is `A_t e_t`.
For IV, let `Z_c` be `W_phi Z` under `filtered` or `Z[p:]` under `levels`.
Its orthonormal basis `Q` gives the projected design `Ahat = Q Q' A` and the
score `Ahat_t e_t` for the free coefficients. The AR score row is
`(u[t-1], ..., u[t-p]) e_t`.
Stack these rows as `g_t(theta, phi)`. These are the estimating equations of the
chosen estimator, not an assumed maximum-likelihood Hessian.

Let `B` be the derivative of the mean score at the fitted point and `m = n-p`.
The heteroskedasticity-consistent HC0 score covariance (the sandwich
"meat") is `S = (1/m) sum((g_t-gbar)(g_t-gbar)')`. For heteroskedasticity and
autocorrelation consistent (HAC) covariance with a Bartlett kernel and `L` lags,
add `1-l/(L+1)` times each lag-`l` cross-covariance and its transpose,
for `l = 1, ..., L`, using divisor `m` throughout. Then

`Cov(theta, phi) = B^-1 S B^-T / m`.

Map back to `beta` and `phi` with the block transform `diag(N, I)`. The covariance
includes the cross block between them. Fixed coefficient directions retain zero
variance. The score Jacobian `B` uses central differences with a step of
`derivative_rtol * max(1, abs(parameter))`. The score includes filtered instruments
and projections that depend on `phi`.
Rank checks use column scaling; both sides are solved without explicit inversion.
A rank-deficient score Jacobian raises `IdentificationError` instead of using a
pseudoinverse. This is a local numerical rank check, not proof of valid moments.

The optional finite-sample factor is `m/(m-free_beta-p)`. It is a declared
correction, not a claim of exact finite-sample inference. Positive HAC bandwidth
requires contiguous labelled samples; unlabelled arrays declare consecutive
rows. `lags=0` does not silently select a bandwidth.

## Interpretation and limits

This is regular asymptotic inference under valid moments, an interior stationary
AR process, identification and appropriate moment/dependence assumptions. Numerical
convergence must be sufficiently accurate relative to sampling uncertainty.
HAC also requires an appropriate bandwidth; a large sample is not a substitute
for valid instruments. Changing `instrument_policy` changes the moment problem.
Weak instruments, near-unit roots, active inequality boundaries, nonstationary
processes or high-dimensional asymptotics require additional theory.

Sandwich intervals are marginal normal approximations and can cross
parameter-space boundaries. Classical conditional OLS intervals use Student's
t, as described above. These intervals quantify uncertainty for individual
coefficients. In nonlinear models, the forecast at zero innovations can differ
from the expected stochastic path. Use the bootstrap service to obtain
coefficient intervals by resampling under its stated assumptions.

`RegressionSample` retains response/design/instruments in fitted equation units,
coefficient names, conditioning/selected periods and restrictions. This makes
post-estimation calculations reproducible and consumes memory proportional to
the retained design. Model offsets are removed in `sample.response` as in fitting;
fitted values retain the original equation units. Results and sample arrays
are immutable. Summaries expose which covariance was actually used.

Further reading:
[statsmodels GMM](https://www.statsmodels.org/stable/gmm.html) for explicit moment
conditions, and [HAC covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)
for the role of bandwidth/kernel choices. These references explain moment and bandwidth choices; the joint IV-AR
formula above states the convention used here.

## Parametric bootstrap

The default generates `e_t*` from the fitted Gaussian innovation variance,
recurses `u_t* = sum(phi_j*u_(t-j)*) + e_t*` conditional on the initial `p`
disturbances, and sets `y* = X*beta_hat + u*`. Every sample is refitted with the same linear services
and restrictions. This is a conditional fixed-design bootstrap. With lagged
dependent variables, simultaneous endogeneity or IV, regenerating only `y` and
holding `X` fixed generally asks a different statistical question. Supply an
explicit data-generating/refit callback for those designs.

Percentile intervals use empirical quantiles; basic intervals reflect those
quantiles about the original estimate. Neither policy supplies BCa, coverage
refinement or prediction uncertainty. Failure collection is reported, without
retries or conditioning disguised as unconditional coverage.

For the runnable workflow and custom refit callbacks, see
[bootstrap intervals](../user-guide/estimation/bootstrap.md).
