"""Compute labelled parameter uncertainty for regression results.

Conditional inference retains the fitted regression covariance. Joint sandwich
inference includes autoregressive coefficients and offers HC0 or Bartlett HAC
under the stated moment, stationarity and regularity assumptions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t

from .errors import IdentificationError, ModelValidationError
from .estimation import LinearFit
from .joint_estimation import JointFit
from .numerics import FloatArray, ar_filter, frozen_array, instrument_basis, rank


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Labelled parameter uncertainty with an explicit inferential reference.

    Attributes
    ----------
    names : tuple[str, ...]
        Ordered selected names; duplicates are rejected.
    estimates : ndarray
        Point estimates in the same order as the labelled coefficient names.
    covariance : ndarray
        Covariance matrix in the declared coordinate order.
    standard_errors : ndarray
        Marginal coefficient standard errors in original parameter units.
    statistics : ndarray
        Marginal coefficient test ratios in coefficient order.
    pvalues : ndarray
        Marginal tail probabilities in coefficient order.
    intervals : ndarray
        Lower and upper marginal parameter bounds, in parameter order.
    method : str
        Recorded inference convention: "conditional" or "sandwich".
    distribution : str
        Reference distribution or shock family, as described in Notes.
    confidence_level : float
        Coverage level for marginal parameter intervals, strictly between zero
        and one.
    lags : int
        Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
        covariance where supported.
    correction : bool
        Apply the documented finite-sample degrees-of-freedom correction.
    derivative_rtol : float | None
        Relative finite-difference step for numerical derivatives.
    rank_rtol : float | None
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon.

    Notes
    -----
    `conditional` covers regression coefficients only. `sandwich` covers `beta` and
    `phi` jointly, using HC0 at `lags=0` or Bartlett HAC for positive `lags`. It is
    asymptotic and requires valid moment, stationarity and regularity assumptions.
    """

    names: tuple[str, ...]
    estimates: FloatArray
    covariance: FloatArray
    standard_errors: FloatArray
    statistics: FloatArray
    pvalues: FloatArray
    intervals: FloatArray
    method: str
    distribution: str
    confidence_level: float
    lags: int = 0
    correction: bool = False
    derivative_rtol: float | None = None
    rank_rtol: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        for name in (
            "estimates",
            "covariance",
            "standard_errors",
            "statistics",
            "pvalues",
            "intervals",
        ):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        n = len(self.names)
        if (
            len(set(self.names)) != n
            or self.estimates.shape != (n,)
            or self.covariance.shape != (n, n)
            or self.intervals.shape != (n, 2)
        ):
            raise ModelValidationError(
                "inference requires unique names and matching parameter/covariance dimensions"
            )
        if any(
            getattr(self, name).shape != (n,)
            for name in ("standard_errors", "statistics", "pvalues")
        ):
            raise ModelValidationError(
                "inference statistic dimensions do not match parameters"
            )
        if not np.all(np.isfinite(self.estimates)) or not np.all(
            np.isfinite(self.covariance)
        ):
            raise ModelValidationError("inference estimates/covariance must be finite")


def _result(
    result: LinearFit,
    covariance: FloatArray,
    *,
    joint: bool,
    method: str,
    confidence_level: float,
    lags: int,
    correction: bool,
    derivative_rtol: float | None = None,
    rank_rtol: float | None = None,
) -> InferenceResult:
    names = (
        result.sample.names
        if result.sample is not None
        else tuple(f"coefficient_{j + 1}" for j in range(len(result.coefficients)))
    )
    values = result.coefficients
    if joint:
        names += tuple(f"ar[{j + 1}]" for j in range(len(result.ar)))
        values = np.r_[values, result.ar]
    classical = (
        method == "conditional" and result.method == "ols" and not len(result.ar)
    )
    return _inference_arrays(
        names,
        values,
        covariance,
        method=method,
        confidence_level=confidence_level,
        df=result.df if classical else None,
        lags=lags,
        correction=correction,
        derivative_rtol=derivative_rtol,
        rank_rtol=rank_rtol,
    )


def _inference_arrays(
    names: tuple[str, ...],
    values: FloatArray,
    covariance: FloatArray,
    *,
    method: str,
    confidence_level: float,
    df: int | None = None,
    lags: int = 0,
    correction: bool = False,
    derivative_rtol: float | None = None,
    rank_rtol: float | None = None,
) -> InferenceResult:
    """Build marginal inference consistently for all supported estimators."""
    if (
        isinstance(confidence_level, bool)
        or not math.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ModelValidationError("confidence_level must lie in (0,1)")
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    ratios = np.divide(values, se, out=np.full_like(values, np.nan), where=se > 0)
    reference = t(df) if df is not None else norm()
    quantile = float(reference.isf((1 - confidence_level) / 2))
    return InferenceResult(
        names,
        values,
        covariance,
        se,
        ratios,
        2 * reference.sf(abs(ratios)),
        np.column_stack([values - quantile * se, values + quantile * se]),
        method,
        f"student_t(df={df})" if df is not None else "asymptotic_normal",
        confidence_level,
        lags,
        correction,
        derivative_rtol,
        rank_rtol,
    )


def infer_parameters(
    result: LinearFit | JointFit,
    *,
    method: str = "conditional",
    confidence_level: float = 0.95,
    lags: int = 0,
    correction: bool = False,
    derivative_rtol: float = 1e-5,
    rank_rtol: float | None = None,
) -> InferenceResult:
    """Infer parameters without refitting or changing the chosen estimator.

    Parameters
    ----------
    result : LinearFit | JointFit
        Fitted regression or system result; point estimates are not changed by
        this operation.
    method : str, optional
        Inference convention: "conditional" or joint beta/AR "sandwich".
        Default is 'conditional'.
    confidence_level : float, optional
        Coverage level for marginal parameter intervals, strictly between zero
        and one. Default is 0.95.
    lags : int, optional
        Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
        covariance where supported. Default is 0.
    correction : bool, optional
        Apply the documented finite-sample degrees-of-freedom correction.
        Default is False.
    derivative_rtol : float, optional
        Relative finite-difference step for numerical derivatives. Default is
        1e-05.
    rank_rtol : float | None, optional
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon. Default is None.

    Returns
    -------
    InferenceResult
        Labelled covariance, reference distribution, marginal tests and
        confidence intervals.

    Notes
    -----
    `conditional` retains the existing covariance for `beta` and excludes
    uncertainty in `phi`. `sandwich` stacks IV/OLS normal-equation scores
    for the free regression coefficients and
    AR auxiliary-regression scores. A central numerical bread includes the
    effect of `phi` on the design and, for filtered IV, on the instruments.
    `lags` selects the Bartlett HAC bandwidth. Zero gives HC0. `correction`
    multiplies the score covariance by `n/(n-free_beta-p)`. No exogeneity or small-sample
    validity is inferred from a numerical rank check.
    """
    if not isinstance(method, str) or method not in {"conditional", "sandwich"}:
        raise ModelValidationError("inference method must be conditional or sandwich")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ModelValidationError(
            "confidence_level must lie strictly between zero and one"
        )
    if type(lags) is not int or lags < 0 or type(correction) is not bool:
        raise ModelValidationError(
            "lags must be a nonnegative integer and correction boolean"
        )
    if (
        isinstance(derivative_rtol, bool)
        or not isinstance(derivative_rtol, (int, float))
        or not math.isfinite(derivative_rtol)
        or derivative_rtol <= 0
    ):
        raise ModelValidationError("derivative_rtol must be finite and positive")
    if rank_rtol is not None and (
        isinstance(rank_rtol, bool) or not math.isfinite(rank_rtol) or rank_rtol <= 0
    ):
        raise ModelValidationError("rank_rtol must be finite and positive")
    if not isinstance(result, (LinearFit, JointFit)):
        raise ModelValidationError("inference requires LinearFit or JointFit")
    if isinstance(result, JointFit):
        if (
            method != "conditional"
            or lags
            or correction
            or derivative_rtol != 1e-5
            or rank_rtol is not None
        ):
            raise ModelValidationError(
                "JointFit uses its stored conditional/local covariance; sandwich options are unavailable"
            )
        if result.covariance is None:
            raise ModelValidationError(
                "inference unavailable at active parameter bounds"
            )
        return _inference_arrays(
            result.names,
            result.coefficients,
            result.covariance,
            method=result.method,
            confidence_level=confidence_level,
        )
    if method == "conditional":
        if lags or correction or derivative_rtol != 1e-5 or rank_rtol is not None:
            raise ModelValidationError(
                "HAC/correction/derivative options require sandwich inference"
            )
        return _result(
            result,
            result.covariance,
            joint=False,
            method=method,
            confidence_level=confidence_level,
            lags=0,
            correction=False,
        )
    sample = result.sample
    if sample is None:
        raise ModelValidationError(
            "joint inference requires the numerical regression sample"
        )
    y, x, z = sample.response, sample.design, sample.instruments
    b0, null = sample.particular, sample.null_space
    p, d = len(result.ar), null.shape[1]
    n, k = len(y) - p, d + p
    if not 0 <= lags < n:
        raise ModelValidationError(
            "lags must be smaller than the effective sample size"
        )
    if n <= k:
        raise IdentificationError(
            "positive joint-inference residual degrees of freedom required"
        )
    if (
        p
        and (len(sample.periods) > 1)
        and any(
            b.ordinal - a.ordinal != 1
            for a, b in zip(sample.periods, sample.periods[1:])
        )
    ):
        raise ModelValidationError(
            "joint AR/HAC inference requires contiguous observations"
        )
    if (
        lags
        and sample.periods
        and any(
            b.ordinal - a.ordinal != 1
            for a, b in zip(sample.periods, sample.periods[1:])
        )
    ):
        raise ModelValidationError("HAC requires contiguous observations")
    if p and result.method == "iv" and result.instrument_policy is None:
        raise ModelValidationError(
            "joint IV-AR inference requires an effective instrument_policy"
        )
    point = np.r_[null.T @ (result.coefficients - b0), result.ar]

    def scores(v: FloatArray) -> FloatArray:
        beta, phi = b0 + null @ v[:d], v[d:]

        def whiten(a: FloatArray) -> FloatArray:
            return ar_filter(a, phi)

        residual = y - x @ beta
        innovation = whiten(residual)
        design = whiten(x) @ null
        if z is not None:
            instruments = whiten(z) if result.instrument_policy != "levels" else z[p:]
            q = instrument_basis(instruments, rank_rtol)
            design = q @ (q.T @ design)
        parts = [design * innovation[:, None]]
        if p:
            lagged = np.column_stack(
                [residual[p - j : len(y) - j] for j in range(1, p + 1)]
            )
            parts.append(lagged * innovation[:, None])
        return np.column_stack(parts)

    base = scores(point)
    if not np.all(np.isfinite(base)):
        raise ModelValidationError("non-finite estimating equations")
    if not k:
        cov = np.zeros((len(result.coefficients), len(result.coefficients)))
    else:
        bread = np.empty((k, k))
        for j in range(k):
            step = derivative_rtol * max(1.0, abs(point[j]))
            upper, lower = point.copy(), point.copy()
            upper[j] += step
            lower[j] -= step
            bread[:, j] = (scores(upper).mean(axis=0) - scores(lower).mean(axis=0)) / (
                2 * step
            )
        scale = np.linalg.norm(bread, axis=0)
        if np.any(scale == 0) or rank(bread / scale, rank_rtol) != k:
            raise IdentificationError(
                "joint estimating equations are locally unidentified"
            )
        centered = base - base.mean(axis=0)
        meat = centered.T @ centered / n
        for lag in range(1, lags + 1):
            cross = centered[lag:].T @ centered[:-lag] / n
            meat += (1 - lag / (lags + 1)) * (cross + cross.T)
        if correction:
            meat *= n / (n - k)
        # Solve both sides without a normal-equation inverse; restore units.
        left = np.linalg.solve(bread / scale, meat) / scale[:, None]
        free_cov = (np.linalg.solve(bread / scale, left.T) / scale[:, None]).T / n
        transform = np.zeros((len(result.coefficients) + p, k))
        transform[: len(result.coefficients), :d] = null
        transform[len(result.coefficients) :, d:] = np.eye(p)
        cov = transform @ free_cov @ transform.T
        cov = (cov + cov.T) / 2
    return _result(
        result,
        cov,
        joint=True,
        method=method,
        confidence_level=confidence_level,
        lags=lags,
        correction=correction,
        derivative_rtol=derivative_rtol,
        rank_rtol=rank_rtol,
    )
