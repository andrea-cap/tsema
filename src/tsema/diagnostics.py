"""Inspect regression fit and test coefficient or predictive stability.

The functions report statistics with their reference distributions and degrees
of freedom. Select tests according to their statistical assumptions; numerical
identification does not establish instrument validity or model adequacy."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2, f

from .errors import IdentificationError, ModelValidationError
from .estimation import LinearFit, fit_linear
from .numerics import (
    FloatArray,
    TestStatistic,
    ar_filter,
    finite_array,
    rank,
)


def coefficient_tests(result: LinearFit) -> tuple[FloatArray, FloatArray]:
    """Return coefficient test ratios and p values in coefficient order.

    Parameters
    ----------
    result : LinearFit
        Fitted regression or system result; point estimates are not changed by
        this operation.

    Returns
    -------
    tuple[ndarray, ndarray]
        Coefficient test ratios and p-value arrays, both in fitted coefficient
        order.

    Notes
    -----
    Classical OLS uses Student t; IV/AR uses an asymptotic normal reference.

    Zero standard errors produce NaN, not an infinite significance claim.
    """
    from .inference import infer_parameters

    inference = infer_parameters(result)
    return inference.statistics, inference.pvalues


def goodness_of_fit(
    result: LinearFit,
    y: ArrayLike,
    *,
    centered: bool,
    observation_history: ArrayLike | None = None,
    transformed: bool = False,
) -> dict[str, float | str]:
    """Report R² using declared observation transforms and centering.

    Parameters
    ----------
    result : LinearFit
        Fitted regression or system result; point estimates are not changed by
        this operation.
    y : array_like
        Observed response vector with shape (observations,).
    centered : bool
        Use deviations from the response mean when True, or the uncentered
        response sum of squares when False. Supply a boolean explicitly.
    observation_history : array_like | None, optional
        Observed levels preceding a temporally transformed response. Default is
        None.
    transformed : bool, optional
        Whether the supplied response is already in equation units; AR
        whitening still applies. Default is False.

    Returns
    -------
    dict[str, float | str]
        R-squared, adjusted R-squared and their explicit centering convention.

    Notes
    -----
    AR fits compare the whitened response with conditional innovations.
    transformed=True accepts an already observation-transformed response;
    AR whitening is still applied. Otherwise raw history is required for
    temporal response transforms. The response must match the fitted sample.
    """
    if type(centered) is not bool:
        raise ModelValidationError("centered must be explicitly True or False")
    original = (
        finite_array(y, ndim=1)
        if transformed
        else result.observation_transform.observations(y, history=observation_history)
    )
    values = ar_filter(original, result.ar)
    if len(values) != len(result.innovations):
        raise ModelValidationError("response length does not match regression sample")
    total = float(
        np.sum((values - values.mean()) ** 2) if centered else values @ values
    )
    r2 = 1 - result.sse / total if total else math.nan
    adjusted = (
        1 - (result.sse / result.df) / (total / (len(values) - 1))
        if centered and total and len(values) > 1
        else math.nan
    )
    return {
        "r_squared": r2,
        "adjusted_r_squared": adjusted,
        "convention": "centered" if centered else "uncentered",
    }


def nested_model_test(full: LinearFit, restricted: LinearFit) -> TestStatistic:
    """Compare explicitly supplied nested classical OLS fits on identical samples.

    Parameters
    ----------
    full : LinearFit
        Unrestricted fit on the same observations as the restricted fit.
    restricted : LinearFit
        Restricted fit on the same observations as the full fit.

    Returns
    -------
    TestStatistic
        Classical F statistic under the caller-specified nesting and Gaussian
        OLS assumptions.

    Notes
    -----
    The caller owns scientific nesting; this function checks dimensions and SSE.
    """
    if any(r.method != "ols" or len(r.ar) for r in (full, restricted)):
        raise ModelValidationError(
            "exact F requires classical independent Gaussian OLS"
        )
    q = full.free_dimension - restricted.free_dimension
    if (
        q <= 0
        or len(full.residuals) != len(restricted.residuals)
        or restricted.sse < full.sse - 1e-10
        or full.variance <= 0
    ):
        raise ModelValidationError("invalid nested comparison or degenerate variance")
    statistic = max(0, restricted.sse - full.sse) / q / full.variance
    return TestStatistic(
        statistic,
        float(f.sf(statistic, q, full.df)),
        "F; caller-verified nested Gaussian OLS",
        (q, full.df),
    )


def chow_test(
    y: ArrayLike,
    x: ArrayLike,
    *,
    split: int,
    restrictions: tuple[ArrayLike, ArrayLike] | None = None,
) -> TestStatistic:
    """Test a declared sample split using the classical Chow F statistic.

    Parameters
    ----------
    y : array_like
        Observed response vector with shape (observations,).
    x : array_like
        Regressor matrix with shape (observations, coefficients). No intercept
        is added.
    split : int
        Zero-based row boundary separating the two estimation segments.
    restrictions : tuple[array_like, array_like] | None, optional
        Declared coefficient equalities or matrix/vector `(R, r)` defining
        `R @ beta = r`. Default is None.

    Returns
    -------
    TestStatistic
        Classical Chow F statistic and its Gaussian OLS reference degrees of
        freedom.

    Notes
    -----
    The pooled and segment fits use the supplied restrictions and a common
    independent Gaussian error variance. split is a zero-based row boundary.
    """
    yv, xv = finite_array(y, ndim=1), finite_array(x, ndim=2)
    if type(split) is not int or not 0 < split < len(yv):
        raise ModelValidationError("split must lie strictly within sample")
    pooled = fit_linear(yv, xv, restrictions=restrictions)
    left = fit_linear(yv[:split], xv[:split], restrictions=restrictions)
    right = fit_linear(yv[split:], xv[split:], restrictions=restrictions)
    d, df = pooled.free_dimension, left.df + right.df
    separate = left.sse + right.sse
    if not d or separate <= 0:
        raise ModelValidationError("degenerate Chow comparison")
    statistic = max(0, pooled.sse - separate) / d / (separate / df)
    return TestStatistic(
        statistic, float(f.sf(statistic, d, df)), "classical Chow F", (d, df)
    )


def predictive_stability_test(
    result: LinearFit,
    y: ArrayLike,
    x: ArrayLike,
    *,
    inference: str = "classical",
    history: tuple[ArrayLike, ArrayLike] | None = None,
    observation_history: ArrayLike | None = None,
    transformed: bool = False,
) -> TestStatistic:
    """Held-out stability with explicit classical or conditional/asymptotic
    inference.

    Parameters
    ----------
    result : LinearFit
        Fitted regression or system result; point estimates are not changed by
        this operation.
    y : array_like
        Observed response vector with shape (observations,).
    x : array_like
        Regressor matrix with shape (observations, coefficients). No intercept
        is added.
    inference : str, optional
        Reference convention: "classical" Gaussian OLS F or
        "conditional_asymptotic" chi-square. Default is 'classical'.
    history : tuple[array_like, array_like] | None, optional
        Pair (response, design) of p preceding observed equation-unit rows for
        conditional AR prediction.
    observation_history : array_like | None, optional
        Observed levels preceding a temporally transformed response. Default is
        None.
    transformed : bool, optional
        Whether the supplied response is already in equation units; AR
        whitening still applies. Default is False.

    Returns
    -------
    TestStatistic
        Predictive stability statistic under the explicitly selected reference
        convention.

    Notes
    -----
    observation_history contains raw levels needed by the observation map;
    transformed=True accepts already prepared equation-unit responses.
    For AR fits, history supplies p equation-unit responses/regressor rows immediately
    preceding the held-out sample. The conditional chi-square approximation
    treats fitted AR coefficients as fixed; it is not an exact Gaussian F test.
    """
    if inference not in {"classical", "conditional_asymptotic"}:
        raise ModelValidationError("unknown predictive inference convention")
    if inference == "classical" and (result.method != "ols" or len(result.ar)):
        raise ModelValidationError("predictive F requires classical OLS")
    if result.variance <= 0:
        raise ModelValidationError(
            "predictive inference requires positive residual variance"
        )
    yv = (
        finite_array(y, ndim=1)
        if transformed
        else result.observation_transform.observations(y, history=observation_history)
    )
    xv = finite_array(x, ndim=2)
    if len(yv) == 0 or xv.shape != (len(yv), len(result.coefficients)):
        raise ModelValidationError("invalid predictive sample")
    p = len(result.ar)
    if p:
        if history is None:
            raise ModelValidationError(
                "conditional AR prediction requires explicit observed history"
            )
        previous_y, previous_x = (
            finite_array(history[0], ndim=1),
            finite_array(history[1], ndim=2),
        )
        if previous_y.shape != (p,) or previous_x.shape != (p, xv.shape[1]):
            raise ModelValidationError(
                "AR prediction history dimensions must match error order"
            )
        combined_y, combined_x = np.r_[previous_y, yv], np.vstack([previous_x, xv])
        yv, xv = yv.copy(), xv.copy()
        for j, weight in enumerate(result.ar, 1):
            yv -= weight * combined_y[p - j : len(combined_y) - j]
            xv -= weight * combined_x[p - j : len(combined_x) - j]
    error = yv - xv @ result.coefficients
    if len(yv) <= len(result.coefficients):
        h = np.eye(len(yv)) * result.variance + xv @ result.covariance @ xv.T
        quadratic = float(error @ np.linalg.solve(h, error))
    else:
        # H = sigma^2 I + Z Z'. A small augmented least-squares problem
        # evaluates e'H^-1e without allocating a held-out-sample square matrix
        # or subtracting nearly equal Woodbury quadratic terms.
        eigenvalues, vectors = np.linalg.eigh(result.covariance)
        tolerance = (
            100
            * np.finfo(float).eps
            * max(float(np.max(abs(eigenvalues))), np.finfo(float).tiny)
        )
        if np.any(eigenvalues < -tolerance):
            raise ModelValidationError(
                "coefficient covariance must be positive semidefinite"
            )
        positive = eigenvalues > tolerance
        z = xv @ (vectors[:, positive] * np.sqrt(eigenvalues[positive]))
        sigma = np.sqrt(result.variance)
        design = np.vstack([z / sigma, np.eye(z.shape[1])])
        response = np.r_[error / sigma, np.zeros(z.shape[1])]
        correction = np.linalg.lstsq(design, response, rcond=None)[0]
        remainder = response - design @ correction
        quadratic = float(remainder @ remainder)
    if inference == "conditional_asymptotic":
        return TestStatistic(
            quadratic,
            float(chi2.sf(quadratic, len(yv))),
            "conditional/asymptotic predictive chi-square; AR coefficient uncertainty omitted",
            (len(yv),),
        )
    statistic = quadratic / len(yv)
    return TestStatistic(
        statistic,
        float(f.sf(statistic, len(yv), result.df)),
        "predictive Gaussian OLS F",
        (len(yv), result.df),
    )


def coefficient_stability_test(left: LinearFit, right: LinearFit) -> TestStatistic:
    """Asymptotic Wald stability on covariance-supported free directions.

    Parameters
    ----------
    left : LinearFit
        First operand; its role and support follow the selected operation.
    right : LinearFit
        Second operand; its role and support follow the selected operation.

    Returns
    -------
    TestStatistic
        Asymptotic Wald statistic on covariance-supported coefficient
        directions.

    Notes
    -----
    Assumes independent/appropriately separated segments; conditional AR
    covariance ignores uncertainty from estimating error coefficients.
    """
    if (
        len(left.coefficients) != len(right.coefficients)
        or left.observation_transform != right.observation_transform
    ):
        raise ModelValidationError("coefficient parameterizations must match")
    difference = left.coefficients - right.coefficients
    covariance = left.covariance + right.covariance
    r = rank(covariance)
    if not r:
        raise IdentificationError("no stochastic estimable directions")
    if not np.allclose(
        covariance @ np.linalg.pinv(covariance) @ difference,
        difference,
        atol=1e-10,
        rtol=1e-9,
    ):
        raise IdentificationError(
            "coefficient change lies outside estimable directions"
        )
    statistic = float(difference @ np.linalg.pinv(covariance) @ difference)
    return TestStatistic(
        statistic,
        float(chi2.sf(statistic, r)),
        "asymptotic coefficient stability chi-square",
        (r,),
    )
