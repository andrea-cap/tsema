"""Estimate linear econometric equations from arrays or observed model data.

OLS and instrumental-variable fits support coefficient equalities and
conditional autoregressive errors. Results retain the fitted sample, numerical
settings and immutable arrays for diagnostics and parameter inference."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ._array_evaluation import _ObservedEvaluator
from ._estimation_selection import fit_model
from .errors import (
    ConvergenceError,
    DomainError,
    IdentificationError,
    ModelValidationError,
)
from .evaluation import Value
from .expressions import LagBasis, Reference
from .model import ErrorSpec, ModelSpec, RegressionSpec
from .numerics import (
    FloatArray,
    ar_filter,
    finite_array,
    frozen_array,
    identified_lstsq,
    instrument_basis,
    stationary_ar,
)
from .time import Period, PeriodIndex
from .transforms import ObservationTransform

if TYPE_CHECKING:
    from .bootstrap import BootstrapResult
    from .inference import InferenceResult
    from .reporting import FitSummary
    from .simulation import ErrorState


@dataclass(frozen=True, slots=True)
class RegressionSample:
    """Immutable numerical sample actually fitted, in equation/design units.

    Attributes
    ----------
    response : ndarray
        Observed response in equation units, one value per row.
    design : ndarray
        Observed regressor matrix, with one row per response observation.
    instruments : ndarray | None
        Observed IV instrument matrix, or None for OLS.
    particular : ndarray
        One coefficient vector satisfying all equalities.
    null_space : ndarray
        Orthonormal columns spanning feasible free coefficient directions.
    names : tuple[str, ...]
        Ordered selected names; duplicates are rejected.
    periods : tuple[Period, ...]
        Estimation periods in sample order. Empty for array fits without period labels.
    exclusions : tuple[tuple[Period, str], ...]
        Periods omitted by explicit sample rules, paired with their reasons.

    Notes
    -----
    response excludes any calibrated deterministic offset. Names and periods
    are filled by model estimation; array fits use coefficient_1, ... labels.
    The restriction basis parameterizes `beta = particular + null_space @ theta`.
    """

    response: FloatArray
    design: FloatArray
    instruments: FloatArray | None
    particular: FloatArray
    null_space: FloatArray
    names: tuple[str, ...]
    periods: tuple[Period, ...] = ()
    exclusions: tuple[tuple[Period, str], ...] = ()

    def __post_init__(self) -> None:
        y = finite_array(self.response, ndim=1)
        x = finite_array(self.design, ndim=2)
        b0 = finite_array(self.particular, ndim=1)
        null = finite_array(self.null_space, ndim=2)
        if x.shape[0] != len(y) or x.shape[1] != len(b0) or null.shape[0] != len(b0):
            raise ModelValidationError("incompatible regression sample dimensions")
        if (
            len(self.names) != len(b0)
            or any(not isinstance(n, str) or not n for n in self.names)
            or len(set(self.names)) != len(b0)
        ):
            raise ModelValidationError(
                "regression sample requires unique coefficient names"
            )
        if self.periods and (
            len(self.periods) != len(y)
            or any(not isinstance(p, Period) for p in self.periods)
        ):
            raise ModelValidationError(
                "regression sample periods must match observations"
            )
        if self.periods and (
            any(p.calendar != self.periods[0].calendar for p in self.periods)
            or any(
                b.ordinal <= a.ordinal for a, b in zip(self.periods, self.periods[1:])
            )
        ):
            raise ModelValidationError(
                "regression sample periods must be increasing on one calendar"
            )
        if not np.allclose(null.T @ null, np.eye(null.shape[1]), atol=1e-10, rtol=1e-9):
            raise ModelValidationError(
                "regression null-space basis must be orthonormal"
            )
        for name in ("response", "design", "particular", "null_space"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        if self.instruments is not None:
            z = finite_array(self.instruments, ndim=2)
            if z.shape[0] != len(y):
                raise ModelValidationError("instrument sample length mismatch")
            object.__setattr__(self, "instruments", frozen_array(z))
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "periods", tuple(self.periods))
        object.__setattr__(
            self, "exclusions", tuple((p, reason) for p, reason in self.exclusions)
        )


@dataclass(frozen=True, slots=True)
class LinearFit:
    """Immutable regression result; covariance excludes estimated-AR uncertainty.

    Attributes
    ----------
    coefficients : ndarray
        Coefficient values in declared order.
    covariance : ndarray
        Covariance matrix in the declared coordinate order.
    fitted : ndarray
        Fitted equation response values on the estimation sample.
    residuals : ndarray
        Original equation residuals or structural regression residuals on the
        reported support.
    innovations : ndarray
        Conditional sample innovations after AR filtering and conditioning, in
        equation units; equal to structural residuals when no AR errors are fitted.
    ar : ndarray
        Estimated autoregressive error coefficients, in lag order.
    free_dimension : int
        Number of identifiable coefficient directions after equality
        restrictions.
    df : int
        Effective residual degrees of freedom after conditioning and
        restrictions.
    method : str
        Estimator used: "ols" or "iv".
    history : tuple[tuple[float, ...], ...]
        Accepted coefficient/AR update vectors, each ordered as regression
        coefficients followed by AR coefficients.
    singular_values : ndarray
        Singular values of the identified free design or local Jacobian.
    observation_transform : ObservationTransform
        Map from variable levels to the equation response and error units.
    instrument_policy : str | None
        IV-AR moment policy: "filtered" filters instruments; "levels" retains
        their levels after conditioning rows.
    error_spec : ErrorSpec
        Effective AR estimation and stationarity settings retained by the fit.
    sample : RegressionSample | None
        Response, design, restrictions and labels actually used for estimation.
    rank_rtol : float | None
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon.
    restriction_atol : float
        Absolute feasibility tolerance for coefficient equalities in their
        original units.
    restriction_rtol : float
        Relative feasibility tolerance for coefficient equalities.

    Notes
    -----
    Arrays use original coefficient units. Residuals/fitted refer to the complete
    input sample; innovations refer to the effective conditional sample.
    ar holds the fitted autoregressive error coefficients, df is the effective
    residual degrees of freedom, and sse is the sum of squared innovations.
    These conventional statistical abbreviations refer to this fitted sample,
    not to solver iteration statistics.
    instrument_policy records filtered/levels for IV-AR fits, or None when
    instrument conditioning is not applicable.
    """

    coefficients: FloatArray
    covariance: FloatArray
    fitted: FloatArray
    residuals: FloatArray
    innovations: FloatArray
    ar: FloatArray
    free_dimension: int
    df: int
    method: str
    history: tuple[tuple[float, ...], ...]
    singular_values: FloatArray
    observation_transform: ObservationTransform = ObservationTransform()
    instrument_policy: str | None = None
    error_spec: ErrorSpec = ErrorSpec()
    sample: RegressionSample | None = None
    rank_rtol: float | None = None
    restriction_atol: float = 1e-10
    restriction_rtol: float = 1e-9

    def infer(
        self,
        *,
        method: str = "conditional",
        confidence_level: float = 0.95,
        lags: int = 0,
        correction: bool = False,
        derivative_rtol: float = 1e-5,
        rank_rtol: float | None = None,
    ) -> InferenceResult:
        """Compute coefficient uncertainty under an explicit inference convention.

        Parameters
        ----------
        method : str, optional
            Use "conditional" covariance or joint beta/AR "sandwich" inference.
            Default is "conditional".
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
            Parameter uncertainty under the selected inference convention;
            estimates remain unchanged.
        """
        from .inference import infer_parameters

        return infer_parameters(
            self,
            method=method,
            confidence_level=confidence_level,
            lags=lags,
            correction=correction,
            derivative_rtol=derivative_rtol,
            rank_rtol=rank_rtol,
        )

    def bootstrap(
        self,
        *,
        samples: int = 1000,
        rng: np.random.Generator,
        confidence_level: float = 0.95,
        interval: str = "percentile",
        failure: str = "raise",
        refit: Callable[[np.random.Generator, LinearFit], LinearFit] | None = None,
        memory_budget_bytes: int = 256 * 1024**2,
    ) -> BootstrapResult:
        """Bootstrap coefficients with a fixed design or explicit refitting callback.

        Parameters
        ----------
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
        """
        from .bootstrap import bootstrap_parameters

        return bootstrap_parameters(
            self,
            samples=samples,
            rng=rng,
            confidence_level=confidence_level,
            interval=interval,
            failure=failure,
            refit=refit,
            memory_budget_bytes=memory_budget_bytes,
        )

    def summary(
        self, *, inference: InferenceResult | None = None, centered: bool | None = None
    ) -> FitSummary:
        """Summarize fitted coefficients, observations and uncertainty.

        Parameters
        ----------
        inference : InferenceResult | None, optional
            Parameter inference result to display. None uses the fitted result's default
            inference. Default is None.
        centered : bool | None, optional
            Whether R-squared uses deviations from the response mean. None omits
            R-squared when supported. Default is None.

        Returns
        -------
        FitSummary
            Structured coefficient and equation summaries suitable for printing or
            programmatic inspection.
        """
        from .reporting import summarize_fit

        return summarize_fit(self, inference=inference, centered=centered)

    def __post_init__(self) -> None:
        if self.instrument_policy is not None and (
            self.instrument_policy not in ("filtered", "levels")
            or self.method != "iv"
            or not len(self.ar)
        ):
            raise ModelValidationError(
                "instrument_policy on a result requires an IV-AR fit"
            )
        for field in (
            "coefficients",
            "covariance",
            "fitted",
            "residuals",
            "innovations",
            "ar",
            "singular_values",
        ):
            object.__setattr__(
                self, field, frozen_array(finite_array(getattr(self, field)))
            )

    @property
    def sse(self) -> float:
        """Sum of squared conditional innovations (structural residuals for IV)."""
        return float(self.innovations @ self.innovations)

    @property
    def variance(self) -> float:
        """Residual variance on effective degrees of freedom."""
        return self.sse / self.df

    @property
    def standard_errors(self) -> FloatArray:
        """Coefficient standard errors in original units."""
        return frozen_array(np.sqrt(np.maximum(0, np.diag(self.covariance))))

    def diagnostics(self) -> Mapping[str, float | str]:
        """Return scalar diagnostics, explicitly labelling inference assumptions.

        Returns
        -------
        Mapping[str, float | str]
            Scalar fit diagnostics with explicit statistical and AR stopping
            conventions.
        """
        n = len(self.innovations)
        e = self.innovations
        likelihood = (
            -n / 2 * (math.log(2 * math.pi) + 1 + math.log(self.sse / n))
            if self.sse > 0
            else math.nan
        )
        count = self.free_dimension + len(self.ar) + 1
        periods = self.sample.periods[len(self.ar) :] if self.sample is not None else ()
        contiguous = all(
            b.ordinal == a.ordinal + 1 for a, b in zip(periods, periods[1:])
        )
        dw_note = (
            "unavailable: dated sample is not contiguous; adjacent rows are not one-period lags"
            if not contiguous
            else "unavailable: zero residual sum of squares or fewer than two observations"
            if not self.sse or n < 2
            else "descriptive statistic; not a general test for dynamic regressions"
        )
        return MappingProxyType(
            {
                "n": float(n),
                "df": float(self.df),
                "sse": self.sse,
                "residual_std": math.sqrt(self.variance),
                "durbin_watson": float(np.diff(e) @ np.diff(e) / self.sse)
                if self.sse and n >= 2 and contiguous
                else math.nan,
                "durbin_watson_note": dw_note,
                "log_likelihood": likelihood,
                "aic": -2 * likelihood + 2 * count,
                "bic": -2 * likelihood + count * math.log(n),
                "inference": "classical OLS"
                if self.method == "ols" and not len(self.ar)
                else "asymptotic; conditional AR covariance ignores AR estimation"
                if len(self.ar)
                else "asymptotic IV",
                "likelihood_basis": "descriptive Gaussian pseudo-criterion"
                if self.method == "iv"
                else "Gaussian residual likelihood",
                "instrument_policy": self.instrument_policy or "not_applicable",
                "ar_convergence": self.error_spec.convergence
                if len(self.ar)
                else "not_applicable",
                "ar_iterations": float(len(self.history)),
            }
        )

    def expanded_lag(
        self, basis: LagBasis, *, parameters: tuple[str, ...]
    ) -> tuple[FloatArray, FloatArray]:
        """Expand polynomial coefficients and covariance into ordinary lag weights.

        Parameters
        ----------
        basis : LagBasis
            Polynomial lag basis defining the coefficient names and lag count.
        parameters : tuple[str, ...]
            Coefficient names matching the fitted vector order, including names
            outside the requested lag basis.

        Returns
        -------
        tuple[ndarray, ndarray]
            Expanded lag weights and covariance in lag order.

        Notes
        -----
        Parameters lists coefficient names in this result's column order. The
        returned weights and covariance are immutable snapshots.
        """
        if len(parameters) != len(self.coefficients) or len(set(parameters)) != len(
            parameters
        ):
            raise ModelValidationError("parameter names must match result columns")
        if not set(basis.coefficients) <= set(parameters):
            raise ModelValidationError("lag basis includes an unestimated coefficient")
        transform = np.zeros((basis.length, len(parameters)))
        for j in range(basis.length):
            coordinate = j / (basis.length - 1) if basis.length > 1 else 0.0
            for power, name in enumerate(basis.coefficients):
                transform[j, parameters.index(name)] = coordinate**power
        return frozen_array(transform @ self.coefficients), frozen_array(
            transform @ self.covariance @ transform.T
        )


def _restriction_basis(
    k: int,
    restrictions: tuple[ArrayLike, ArrayLike] | None,
    rtol: float | None = None,
    *,
    restriction_atol: float = 1e-10,
    restriction_rtol: float = 1e-9,
) -> tuple[FloatArray, FloatArray]:
    """Parameterize every feasible equality as b0 + N theta."""
    if restrictions is None:
        return np.zeros(k), np.eye(k)
    matrix, target = (
        finite_array(restrictions[0], ndim=2),
        finite_array(restrictions[1], ndim=1),
    )
    if matrix.shape != (len(target), k):
        raise ModelValidationError("restriction dimensions do not match coefficients")
    if not len(target):
        return np.zeros(k), np.eye(k)
    scale = np.max(np.abs(matrix), axis=1)
    if np.any((scale == 0) & (target != 0)):
        raise IdentificationError("inconsistent zero restriction")
    scale = np.where(scale == 0, 1, scale)
    matrix, target = matrix / scale[:, None], target / scale
    left, singular, right = np.linalg.svd(matrix, full_matrices=True)
    threshold = max(matrix.shape) * np.finfo(float).eps if rtol is None else rtol
    r = (
        int(np.count_nonzero(singular > threshold * singular[0]))
        if len(singular)
        else 0
    )
    particular = right[:r].T @ ((left[:, :r].T @ target) / singular[:r])
    if not np.allclose(
        matrix @ particular, target, atol=restriction_atol, rtol=restriction_rtol
    ):
        raise IdentificationError("inconsistent coefficient restrictions")
    return particular, right[r:].T


def _linear(
    y: FloatArray,
    x: FloatArray,
    z: FloatArray | None,
    basis: tuple[FloatArray, FloatArray],
    rtol: float | None,
) -> tuple[FloatArray, FloatArray, int, FloatArray]:
    """Solve an identified constrained OLS/2SLS problem with structural variance."""
    b0, null = basis
    design, response = x @ null, y - x @ b0
    if z is not None:
        q = instrument_basis(z, rtol)
        design, response = q.T @ design, q.T @ response
    d = null.shape[1]
    if len(y) <= d:
        raise IdentificationError("positive residual degrees of freedom required")
    theta = identified_lstsq(design, response, rtol) if d else np.empty(0)
    b = b0 + null @ theta
    residual = y - x @ b
    if d:
        _, s, vt = np.linalg.svd(design, full_matrices=False)
        factor = null @ (vt.T / s)
        covariance = (residual @ residual / (len(y) - d)) * (factor @ factor.T)
    else:
        s, covariance = np.empty(0), np.zeros((len(b), len(b)))
    return b, covariance, d, s


def fit_linear(
    y: ArrayLike,
    x: ArrayLike,
    *,
    instruments: ArrayLike | None = None,
    restrictions: tuple[ArrayLike, ArrayLike] | None = None,
    error: ErrorSpec = ErrorSpec(),
    rank_rtol: float | None = None,
    restriction_atol: float = 1e-10,
    restriction_rtol: float = 1e-9,
) -> LinearFit:
    """Fit an explicit OLS or 2SLS regression, optionally with conditional AR errors.

    Parameters
    ----------
    y : array_like, shape (n,)
        Finite observed response in equation units.
    x : array_like, shape (n, k)
        Finite regressors. Include an intercept column explicitly when wanted.
    instruments : array_like, shape (n, m), optional
        Instrument matrix selecting 2SLS; None selects OLS. Include any included
        exogenous regressors and intercept. Numerical rank does not establish
        instrument validity.
    restrictions : tuple of array_like, optional
        Matrix/vector pair `(R, r)` imposing `R @ beta = r`. None is unrestricted.
    error : ErrorSpec, optional
        Independent errors by default; positive order requests conditional feasible
        GLS with the declared AR, instrument and stopping policies.
    rank_rtol : float, optional
        Relative singular-value threshold. None uses max(shape) times float64 eps.
    restriction_atol : float, optional
        Absolute equality feasibility tolerance. Default is 1e-10.
    restriction_rtol : float, optional
        Relative equality feasibility tolerance. Default is 1e-9.

    Returns
    -------
    LinearFit
        Immutable coefficients, conditional covariance, fitted response, structural
        residuals, innovations, AR estimates and numerical sample/settings.

    Raises
    ------
    IdentificationError
        If the free design or instrument projection is rank deficient.
    ConvergenceError
        If conditional AR iteration fails its acceptance criteria.

    Notes
    -----
    No rows are silently removed. With AR order p, the initial unfiltered OLS/2SLS
    fit uses all observations; the first p observations then condition the AR
    recurrence and are excluded from innovations. Returned structural residuals
    retain all input rows. Conditional covariance excludes estimated-AR uncertainty.

    For IV-AR, instrument_policy="filtered" filters instruments; "levels" retains
    their levels on the same conditional sample. Levels requires IV and positive
    AR order. The default joint stopping rule checks regression and AR updates;
    convergence="ar" checks consecutive AR vectors only. ar_atol/ar_rtol may set
    AR update tolerances separately from regression coefficient units.

    Examples
    --------
    >>> result = fit_linear([1, 4, 5, 8], [[1, 0], [1, 1], [1, 2], [1, 3]])
    >>> result.coefficients.round(6).tolist()
    [1.2, 2.2]
    >>> result.df
    2
    """
    response, design = finite_array(y, ndim=1), finite_array(x, ndim=2)
    z = None if instruments is None else finite_array(instruments, ndim=2)
    if z is None and error.instrument_policy != "filtered":
        raise ModelValidationError("instrument_policy='levels' requires IV estimation")
    if (
        design.shape[0] != len(response)
        or not design.shape[1]
        or (z is not None and (z.shape[0] != len(response) or not z.shape[1]))
    ):
        raise ModelValidationError("incompatible or empty regression dimensions")
    if rank_rtol is not None and (not math.isfinite(rank_rtol) or rank_rtol <= 0):
        raise ModelValidationError("rank tolerance must be positive")
    if (
        not np.isfinite(restriction_atol + restriction_rtol)
        or min(restriction_atol, restriction_rtol) < 0
    ):
        raise ModelValidationError("invalid restriction tolerances")
    basis = _restriction_basis(
        design.shape[1],
        restrictions,
        rank_rtol,
        restriction_atol=restriction_atol,
        restriction_rtol=restriction_rtol,
    )
    b, covariance, d, singular = _linear(response, design, z, basis, rank_rtol)
    p = error.order
    phi = np.zeros(p)
    history = []
    if p and len(response) - p <= d:
        raise IdentificationError("insufficient conditional AR sample")
    for _ in range(error.max_iterations if p else 0):
        residual = response - design @ b
        lagged = np.column_stack(
            [residual[p - j : len(response) - j] for j in range(1, p + 1)]
        )
        updated_phi = identified_lstsq(lagged, residual[p:], rank_rtol)
        if not stationary_ar(updated_phi, error.stationarity_margin):
            raise ConvergenceError("conditional AR estimate is not stationary")

        def whiten(a: FloatArray) -> FloatArray:
            return ar_filter(a, updated_phi)

        conditioned_z = None
        if z is not None:
            conditioned_z = (
                whiten(z) if error.instrument_policy == "filtered" else z[p:]
            )
        updated, covariance, d, singular = _linear(
            whiten(response),
            whiten(design),
            conditioned_z,
            basis,
            rank_rtol,
        )
        history.append(tuple(map(float, np.r_[updated, updated_phi])))
        beta_converged = np.all(
            np.abs(updated - b) <= error.atol + error.rtol * np.maximum(1, np.abs(b))
        )
        ar_converged = np.all(
            np.abs(updated_phi - phi)
            <= (error.atol if error.ar_atol is None else error.ar_atol)
            + (error.rtol if error.ar_rtol is None else error.ar_rtol)
            * np.maximum(1, np.abs(phi))
        )
        converged = (
            beta_converged and ar_converged
            if error.convergence == "joint"
            else len(history) > 1 and ar_converged
        )
        b, phi = updated, updated_phi
        if converged:
            break
    else:
        if p:
            raise ConvergenceError("conditional AR iteration limit exceeded")
    fitted, residual = design @ b, response - design @ b
    innovations = ar_filter(residual, phi)
    return LinearFit(
        b,
        covariance,
        fitted,
        residual,
        innovations,
        phi,
        d,
        len(innovations) - d,
        "ols" if z is None else "iv",
        tuple(history),
        singular,
        instrument_policy=error.instrument_policy if z is not None and p else None,
        error_spec=error,
        rank_rtol=rank_rtol,
        restriction_atol=restriction_atol,
        restriction_rtol=restriction_rtol,
        sample=RegressionSample(
            response,
            design,
            z,
            basis[0],
            basis[1],
            tuple(f"coefficient_{i + 1}" for i in range(design.shape[1])),
        ),
    )


@dataclass(frozen=True, slots=True)
class FitResult:
    """Explicit fitted parameter mapping and per-equation results; model
    unchanged.

    Attributes
    ----------
    parameters : Mapping[str, float]
        Estimated scalar parameters, keyed by the declared coefficient names.
    equations : Mapping[str, LinearFit]
        Fitted equation names mapped to their LinearFit results.
    sample_periods : Mapping[str, tuple[Period, ...]]
        Observed estimation periods for each equation, including AR
        conditioning rows.
    source_model : ModelSpec | None
        Model declarations from which the fit was assembled, or None for direct
        array fits.
    """

    parameters: Mapping[str, float]
    equations: Mapping[str, LinearFit]
    sample_periods: Mapping[str, tuple[Period, ...]]
    source_model: ModelSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "equations", MappingProxyType(dict(self.equations)))
        object.__setattr__(
            self,
            "sample_periods",
            MappingProxyType(
                {name: tuple(periods) for name, periods in self.sample_periods.items()}
            ),
        )

    def error_states(self) -> Mapping[str, ErrorState]:
        """Create AR disturbance histories from the fitted observation sample.

        Returns
        -------
        Mapping[str, ErrorState]
            Equation-to-AR-state mapping retaining the observed estimation periods.

        Notes
        -----
        States retain the estimation periods. A forecast starting after newer
        observations requires explicitly reconstructed histories rather than
        silently extrapolating these sample residuals.
        """
        from .series import Series
        from .simulation import ErrorState

        states = {}
        for name, result in self.equations.items():
            if len(result.ar):
                periods = self.sample_periods[name]
                index = PeriodIndex(
                    periods[0].calendar, start=periods[0].label, length=len(periods)
                )
                states[name] = ErrorState(
                    tuple(result.ar),
                    Series(result.residuals, index=index),
                    stationarity_margin=result.error_spec.stationarity_margin,
                )
        return MappingProxyType(states)

    def infer(
        self,
        *,
        method: str = "conditional",
        confidence_level: float = 0.95,
        lags: int = 0,
        correction: bool = False,
        derivative_rtol: float = 1e-5,
        rank_rtol: float | None = None,
    ) -> Mapping[str, InferenceResult]:
        """Apply the same explicit infer_parameters policy independently per equation.

        Parameters
        ----------
        method : str, optional
            Apply "conditional" or joint beta/AR "sandwich" inference separately to
            every fitted equation. Default is "conditional".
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
        Mapping[str, InferenceResult]
            Parameter uncertainty under the selected inference convention;
            estimates remain unchanged.

        Notes
        -----
        For heterogeneous policies, call infer_parameters on individual equation
        results and pass the resulting mapping to summary. Cross-equation
        covariance is not estimated by this equation-by-equation estimation service.
        """
        from .inference import infer_parameters

        if not self.equations:
            raise ModelValidationError("no fitted equations available for inference")
        return MappingProxyType(
            {
                name: infer_parameters(
                    result,
                    method=method,
                    confidence_level=confidence_level,
                    lags=lags,
                    correction=correction,
                    derivative_rtol=derivative_rtol,
                    rank_rtol=rank_rtol,
                )
                for name, result in self.equations.items()
            }
        )

    def summary(
        self,
        *,
        inference: Mapping[str, InferenceResult] | None = None,
        centered: bool | None = None,
    ) -> FitSummary:
        """Summarize fitted equations and their sample and uncertainty settings.

        Parameters
        ----------
        inference : Mapping[str, InferenceResult] | None, optional
            Inference result, or an equation-to-inference mapping for grouped fits.
            None uses the fitted conditional covariance. Default is None.
        centered : bool | None, optional
            Whether R-squared uses deviations from the response mean. None omits
            R-squared when supported. Default is None.

        Returns
        -------
        FitSummary
            Structured coefficient and equation summaries suitable for printing or
            programmatic inspection.
        """
        from .reporting import summarize_fit

        return summarize_fit(self, inference=inference, centered=centered)


def _check_fixed_equalities(
    model: ModelSpec,
    parameters: Mapping[str, float],
    estimated: tuple[str, ...],
    *,
    atol: float = 1e-10,
    rtol: float = 1e-9,
) -> None:
    """Check coefficient equalities that numerical estimation cannot change."""
    for restriction in model.restrictions:
        if set(restriction.coefficients).intersection(estimated):
            continue
        try:
            value = sum(
                weight * parameters[name]
                for name, weight in restriction.coefficients.items()
            )
        except KeyError as exc:
            raise ModelValidationError("calibrate fixed equality parameters") from exc
        if not math.isclose(value, restriction.equals, abs_tol=atol, rel_tol=rtol):
            raise ModelValidationError(
                "calibrated parameters violate a coefficient equality"
            )


@dataclass(frozen=True, slots=True)
class _ObservedRegression:
    response: FloatArray
    design: FloatArray
    instruments: FloatArray | None
    offsets: FloatArray
    periods: tuple[Period, ...]
    exclusions: tuple[tuple[Period, str], ...]
    restrictions: tuple[ArrayLike, ArrayLike] | None


def _assemble_regression(
    model: ModelSpec,
    data: Mapping[str, Value],
    index: PeriodIndex,
    spec: RegressionSpec,
    parameters: Mapping[str, float],
) -> _ObservedRegression:
    """Evaluate an affine declaration on observed data without estimating it."""
    fixed = {**parameters, **{name: 0.0 for name in spec.estimate}}
    evaluator = _ObservedEvaluator(
        {**data, **fixed}, index, model.limits, spec.estimate
    )
    positions = np.arange(len(index), dtype=np.int64)
    if spec.sample_start is not None:
        first = index.calendar.period(spec.sample_start)
        last = index.calendar.period(spec.sample_end)
        if last.ordinal < first.ordinal:
            from .errors import InvalidIndex

            raise InvalidIndex("end precedes start")
        positions = positions[
            (positions >= first.ordinal - index.first.ordinal)
            & (positions <= last.ordinal - index.first.ordinal)
        ]
    included = np.zeros(len(index), dtype=bool)
    included[positions] = True
    exclusions = [
        (index.at(int(i)), "outside_declared_sample") for i in np.flatnonzero(~included)
    ]
    if spec.conditional_sample is not None:
        active = evaluator.evaluate(spec.conditional_sample, positions).astype(bool)
        exclusions.extend(
            (index.at(int(i)), "condition_false") for i in positions[~active]
        )
        positions = positions[active]
    eq = model.equation(spec.equation)
    if eq.expression is not None:
        offsets, design = evaluator.affine(eq.expression, positions, spec.estimate)
    else:
        offsets = np.empty(len(positions))
        design = np.empty((len(positions), len(spec.estimate)))
        masks = [
            evaluator.evaluate(branch.when, positions).astype(bool)
            for branch in eq.branches
        ]
        if len(positions) and np.any(np.sum(masks, axis=0) != 1):
            raise ModelValidationError("selected fit row needs exactly one branch")
        for branch, active in zip(eq.branches, masks, strict=True):
            if np.any(active):
                offsets[active], design[active] = evaluator.affine(
                    branch.expression, positions[active], spec.estimate
                )
    observed = Reference(spec.equation)
    levels = evaluator.evaluate(observed, positions)
    transform = eq.observation_transform
    previous = (
        evaluator.evaluate(observed, positions, shift=-transform.periods)
        if transform.temporal
        else None
    )
    response = transform._observations(levels, previous=previous) - offsets
    instruments = (
        np.column_stack(
            [
                evaluator.evaluate(expression, positions)
                for expression in spec.instruments
            ]
        )
        if spec.instruments
        else None
    )
    selected = tuple(index.at(int(i)) for i in positions)
    if spec.error.order and np.any(np.diff(positions) != 1):
        raise ModelValidationError(
            "AR fitting requires contiguous selected observations"
        )
    restriction_rows, targets = [], []
    for name in spec.restrictions:
        restriction = next(r for r in model.restrictions if r.name == name)
        restriction_rows.append(
            [restriction.coefficients.get(p, 0) for p in spec.estimate]
        )
        try:
            targets.append(
                restriction.equals
                - sum(
                    v * fixed[p]
                    for p, v in restriction.coefficients.items()
                    if p not in spec.estimate
                )
            )
        except KeyError as exc:
            raise ModelValidationError(
                "restriction uses an uncalibrated fixed parameter"
            ) from exc
    return _ObservedRegression(
        response,
        design,
        instruments if spec.method == "iv" else None,
        offsets,
        selected,
        tuple(exclusions),
        (restriction_rows, targets) if targets else None,
    )


def fit(
    model: ModelSpec,
    data: Mapping[str, Value],
    *,
    index: PeriodIndex,
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
    regressions: tuple[RegressionSpec, ...] | None = None,
    rank_rtol: float | None = None,
    restriction_atol: float = 1e-10,
    restriction_rtol: float = 1e-9,
) -> FitResult:
    """Construct regression matrices from observed data and estimate each equation separately.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
        OLS coefficient selection without AR-error settings: a tuple for a single-equation
        model, or an equation-to-coefficient-tuples mapping. None uses stored
        declarations. Mutually exclusive with regressions; cannot replace stored
        regressions or bypass coefficient restrictions. Default is None.
    regressions : tuple[RegressionSpec, ...] | None, optional
        Regression declarations selecting estimated coefficients, instruments,
        errors and samples. Default is None.
    rank_rtol : float | None, optional
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon. Default is None.
    restriction_atol : float, optional
        Absolute feasibility tolerance for coefficient equalities in their
        original units. Default is 1e-10.
    restriction_rtol : float, optional
        Relative feasibility tolerance for coefficient equalities. Default is
        1e-09.

    Returns
    -------
    FitResult
        Estimated scalar parameters, equation fits and the actual observed
        sample periods.

    Raises
    ------
    IdentificationError
        If an observed regression design is not identified.
    MissingObservation
        If a required selected observation or temporal boundary is unavailable.

    Notes
    -----
    The caller supplies an explicit sample index; declared endpoints and masks
    further restrict it. AR samples must be contiguous. Instruments, conditions
    and every design value are evaluated on observed, not fitted, data.
    Affine columns are assembled analytically in bounded NumPy batches;
    structural checks run once per used expression and real-domain checks
    remain active. Inactive rows and branches are not evaluated.
    """
    model = fit_model(model, estimate=estimate, regressions=regressions)
    if not model.regressions:
        raise ModelValidationError(
            "fit requires at least one regression declaration; provide estimate=... or regressions=..."
        )
    estimated = [name for spec in model.regressions for name in spec.estimate]
    if len(estimated) != len(set(estimated)):
        raise ModelValidationError(
            "independent equation fits cannot silently share estimated parameters"
        )
    parameters = {p.name: p.value for p in model.parameters if p.value is not None}
    outputs = {}
    samples = {}
    for spec in model.regressions:
        if spec.equation in outputs:
            raise ModelValidationError("duplicate fit equation")
        assembled = _assemble_regression(model, data, index, spec, parameters)
        eq = model.equation(spec.equation)
        result = fit_linear(
            assembled.response,
            assembled.design,
            instruments=assembled.instruments,
            restrictions=assembled.restrictions,
            error=spec.error,
            rank_rtol=rank_rtol,
            restriction_atol=restriction_atol,
            restriction_rtol=restriction_rtol,
        )
        result = replace(
            result,
            fitted=result.fitted + assembled.offsets,
            observation_transform=eq.observation_transform,
            sample=replace(
                result.sample,
                names=spec.estimate,
                periods=assembled.periods,
                exclusions=assembled.exclusions,
            )
            if result.sample is not None
            else None,
        )
        for name, value in zip(spec.estimate, result.coefficients):
            declaration = next(p for p in model.parameters if p.name == name)
            if (
                declaration.bounds
                and not declaration.bounds[0] <= value <= declaration.bounds[1]
            ):
                raise DomainError(
                    "unconstrained coefficient estimate violates declared bounds"
                )
            parameters[name] = float(value)
        outputs[spec.equation] = result
        samples[spec.equation] = assembled.periods
    return FitResult(parameters, outputs, samples, source_model=model)
