"""Estimate parameter uncertainty by explicit parametric resampling.

The default generates Gaussian disturbances for a fixed exogenous regression
design, conditioning on the initial AR history. Other designs require an
explicit refit callback; dependent regressors are not regenerated implicitly.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .errors import ModelValidationError, TsemaError
from .estimation import LinearFit, fit_linear
from .numerics import FloatArray, frozen_array


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Successful draws, explicit failures and marginal bootstrap intervals.

    Attributes
    ----------
    names : tuple[str, ...]
        Ordered selected names; duplicates are rejected.
    estimates : ndarray
        One-sided response estimates for the recorded positive perturbations.
    draws : ndarray
        Successful coefficient draws with shape (successful samples,
        coefficients).
    intervals : ndarray
        Lower and upper marginal parameter bounds, in parameter order.
    standard_errors : ndarray
        Marginal coefficient standard errors in original parameter units.
    failures : Mapping[int, str]
        Failed sample indices and their diagnostic messages; failed samples are
        excluded from reported moments.
    requested_samples : int
        Number of requested bootstrap replications, including failures.
    confidence_level : float
        Coverage level for marginal parameter intervals, strictly between zero
        and one.
    interval_method : str
        Recorded bootstrap interval convention.
    rng_state_sha256 : str
        Digest of the generator state used to identify the random input.

    Notes
    -----
    Intervals describe individual parameters using successful refits. With
    fewer than two successes, intervals and standard errors are NaN. Collecting
    failures can change the distribution represented by the successful draws.
    """

    names: tuple[str, ...]
    estimates: FloatArray
    draws: FloatArray
    intervals: FloatArray
    standard_errors: FloatArray
    failures: Mapping[int, str]
    requested_samples: int
    confidence_level: float
    interval_method: str
    rng_state_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        for name in ("estimates", "draws", "intervals", "standard_errors"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        object.__setattr__(self, "failures", MappingProxyType(dict(self.failures)))


def bootstrap_parameters(
    result: LinearFit,
    *,
    samples: int = 1000,
    rng: np.random.Generator,
    confidence_level: float = 0.95,
    interval: str = "percentile",
    failure: str = "raise",
    refit: Callable[[np.random.Generator, LinearFit], LinearFit] | None = None,
    memory_budget_bytes: int = 256 * 1024**2,
) -> BootstrapResult:
    """Refit Gaussian fixed-design OLS/AR samples or a user-declared generator.

    Parameters
    ----------
    result : LinearFit
        Fitted linear regression with its retained estimation sample.
    samples : int, optional
        Number of bootstrap replications. Default is 1000.
    rng : numpy.random.Generator
        Explicit NumPy Generator. Its state advances when draws are generated.
    confidence_level : float, optional
        Coverage level for marginal parameter intervals, strictly between zero
        and one. Default is 0.95.
    interval : str, optional
        Bootstrap interval: "percentile" or "basic". Default is 'percentile'.
    failure : str, optional
        Use "raise" to stop at a failed refit or "collect" to retain explicit
        failure diagnostics. Default is "raise".
    refit : Callable[[numpy.random.Generator, LinearFit], LinearFit] | None, optional
        Explicit data-generation/refit callback. None selects the supported
        fixed-design parametric bootstrap. Default is None.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

    Returns
    -------
    BootstrapResult
        Successful coefficient draws, marginal intervals and explicit failed-
        refit diagnostics.

    Notes
    -----
    Default regressors must be fixed/exogenous: lagged responses, endogenous
    regressors and IV need refit(rng, result) to regenerate/refit their complete
    design. The caller asserts exogeneity by selecting this fixed-design API.
    Initial p residuals are held fixed; restrictions and AR policy are retained.
    The supplied Generator advances. Intervals are percentile or basic marginal
    intervals; neither studentization nor BCa correction is implicit.
    """
    if not isinstance(result, LinearFit) or result.sample is None:
        raise ModelValidationError(
            "bootstrap requires a LinearFit with its actual sample"
        )
    if (
        not isinstance(rng, np.random.Generator)
        or type(samples) is not int
        or samples < 2
    ):
        raise ModelValidationError("bootstrap requires a Generator and samples >= 2")
    if (
        isinstance(confidence_level, bool)
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ModelValidationError("confidence_level must lie in (0,1)")
    if interval not in {"percentile", "basic"} or failure not in {"raise", "collect"}:
        raise ModelValidationError("invalid bootstrap interval/failure policy")
    sample = result.sample
    k = len(result.coefficients) + len(result.ar)
    if (
        type(memory_budget_bytes) is not int
        or 16 * samples * k + 32 * len(result.coefficients) ** 2 > memory_budget_bytes
    ):
        raise ModelValidationError("bootstrap draws exceed memory budget")
    if refit is None and result.method != "ols":
        raise ModelValidationError(
            "IV bootstrap requires an explicit design-generating refit callback"
        )
    if (
        sample.periods
        and any(
            b.ordinal - a.ordinal != 1
            for a, b in zip(sample.periods, sample.periods[1:])
        )
        and len(result.ar)
    ):
        raise ModelValidationError("AR bootstrap requires contiguous observations")
    names = sample.names + tuple(f"ar[{j + 1}]" for j in range(len(result.ar)))
    estimates = np.r_[result.coefficients, result.ar]
    state = hashlib.sha256(repr(rng.bit_generator.state).encode()).hexdigest()
    # Orthogonal complement yields independent equality rows, avoiding roundoff
    # constraints from I-N*N.T in a fully unrestricted problem.
    free = sample.null_space.shape[1]
    complement = np.linalg.svd(sample.null_space, full_matrices=True)[0][:, free:].T
    restrictions = (
        (complement, complement @ sample.particular) if len(complement) else None
    )
    draws = []
    failures = {}
    for i in range(samples):
        try:
            if refit is not None:
                fitted = refit(rng, result)
            else:
                p = len(result.ar)
                u = np.empty(len(sample.response))
                u[:p] = result.residuals[:p]
                innovations = rng.normal(
                    scale=np.sqrt(result.variance), size=len(u) - p
                )
                for t in range(p, len(u)):
                    u[t] = innovations[t - p] + sum(
                        phi * u[t - j] for j, phi in enumerate(result.ar, 1)
                    )
                fitted = fit_linear(
                    sample.design @ result.coefficients + u,
                    sample.design,
                    restrictions=restrictions,
                    error=result.error_spec,
                    rank_rtol=result.rank_rtol,
                    restriction_atol=result.restriction_atol,
                    restriction_rtol=result.restriction_rtol,
                )
            if (
                not isinstance(fitted, LinearFit)
                or len(fitted.coefficients) != len(result.coefficients)
                or len(fitted.ar) != len(result.ar)
            ):
                raise ModelValidationError(
                    "bootstrap refit changed parameter dimensions"
                )
            draws.append(np.r_[fitted.coefficients, fitted.ar])
        except TsemaError as exc:
            if failure == "raise":
                raise
            failures[i] = str(exc)
    array = np.asarray(draws).reshape(-1, k)
    if len(array) >= 2:
        alpha = (1 - confidence_level) / 2
        bounds = np.quantile(array, [alpha, 1 - alpha], axis=0).T
        if interval == "basic":
            bounds = 2 * estimates[:, None] - bounds[:, ::-1]
        se = np.std(array, axis=0, ddof=1)
    else:
        bounds, se = np.full((k, 2), np.nan), np.full(k, np.nan)
    return BootstrapResult(
        names,
        estimates,
        array,
        bounds,
        se,
        failures,
        samples,
        confidence_level,
        interval,
        state,
    )
