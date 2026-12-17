"""First-stage relevance and weak-instrument-robust joint null tests for 2SLS.

Instrument validity and the partition between endogenous regressors and included
exogenous controls are scientific assumptions supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np
from scipy.stats import chi2, f

from ._name_selection import select_names
from .errors import IdentificationError, ModelValidationError
from .estimation import LinearFit, fit_linear
from .numerics import TestStatistic, rank


@dataclass(frozen=True, slots=True)
class IVDiagnostics:
    """First-stage fits, conditional relevance and an optional joint null test.

    Attributes
    ----------
    first_stage : Mapping[str, LinearFit]
        Each endogenous regressor fitted on the original instrument matrix.
        Instrument coefficients use instrument_1, instrument_2, ... labels.
    partial_r_squared : Mapping[str, float]
        Excluded-instrument explanatory power after projecting out included controls.
    strength : Mapping[str, TestStatistic]
        Classical partial F or robust Wald chi-square for excluded relevance.
    anderson_rubin : TestStatistic | None
        Test of the supplied joint null on all endogenous coefficients.
    covariance : str
        Homoskedastic, HC0 or Bartlett HAC convention used by the tests.
    warnings : tuple[str, ...]
        Applicability and identification qualifications.
    strength_unavailable : Mapping[str, str]
        Regressor-specific reasons for unavailable relevance tests. The matching
        strength statistic has NaN statistic/pvalue and reference='unavailable'.
    """

    first_stage: Mapping[str, LinearFit]
    partial_r_squared: Mapping[str, float]
    strength: Mapping[str, TestStatistic]
    anderson_rubin: TestStatistic | None
    covariance: str
    warnings: tuple[str, ...]
    strength_unavailable: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "warnings", tuple(self.warnings))
        for name in (
            "first_stage",
            "partial_r_squared",
            "strength",
            "strength_unavailable",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def iv_diagnostics(
    result: LinearFit,
    *,
    endogenous: str | Sequence[str],
    covariance: str = "homoskedastic",
    lags: int = 0,
    correction: bool = False,
    null: Mapping[str, float] | None = None,
    rank_rtol: float | None = None,
    perfect_fit_rtol: float = 100 * np.finfo(float).eps,
) -> IVDiagnostics:
    """Diagnose unrestricted 2SLS and test a joint endogenous-coefficient null.

    Parameters
    ----------
    result : LinearFit
        IV fit retaining its numerical sample. AR-error fits and coefficient
        restrictions are rejected rather than assigned unsupported inference.
    endogenous : str | Sequence[str]
        A single coefficient name or an ordered sequence naming design columns
        that are econometrically endogenous.
        Remaining design columns are declared included exogenous controls; these
        must lie in the instrument span. This is distinct from model variable roles.
    covariance : str, optional
        'homoskedastic' gives partial F; 'HC0' or 'HAC' gives Wald chi-square.
        Default is 'homoskedastic'. Robust tests are asymptotic.
    lags : int, optional
        Bartlett bandwidth for HAC. Positive values require `covariance="HAC"`
        and consecutive periods when the sample has a time index. Default is 0.
    correction : bool, optional
        Multiply robust covariance by n/(n-rank(Z)). Default is False.
        Available only for HC0/HAC.
    null : Mapping[str, float] | None, optional
        Joint null values for exactly all endogenous coefficients. None omits
        Anderson–Rubin. Included exogenous coefficients remain nuisance parameters.
    rank_rtol : float | None, optional
        Relative SVD rank tolerance. None uses the shape-aware default.

    perfect_fit_rtol : float, optional
        Relative residual-norm tolerance measured against response variation
        after included controls are removed, not against its level. Default is
        100 * float64 machine epsilon. An input-resolution and numerical-solve
        floor also applies; zero removes only the user-relative margin.

    Returns
    -------
    IVDiagnostics
        Immutable first stages, partial R-squared, relevance tests and optional
        weak-instrument-robust Anderson–Rubin test.

    Notes
    -----
    AR tests regress y-X_endogenous*null on all instruments and test the excluded
    instrument space conditional on included exogenous controls. Classical F is
    exact under independent homoskedastic Gaussian structural errors. HC0/HAC
    versions use asymptotic Wald inference under valid moments and the chosen
    dependence assumptions; weak relevance does not invalidate the joint null.
    Perfect numerical prediction retains its first-stage fit and partial R²,
    but returns an unavailable relevance statistic with an explicit reason;
    it does not prevent an independently nondegenerate Anderson–Rubin regression.
    No confidence-set inversion or subvector inference is supplied. Marginal
    first-stage tests do not establish joint identification with multiple endogenous
    regressors, and robust chi-square is not the classical 'F > 10' diagnostic.
    """
    if not isinstance(result, LinearFit):
        raise ModelValidationError("IV diagnostics require a LinearFit")
    sample = result.sample
    if result.method != "iv" or sample is None or sample.instruments is None:
        raise ModelValidationError("IV diagnostics require an IV fit with its sample")
    if len(result.ar) or result.free_dimension != len(result.coefficients):
        raise ModelValidationError(
            "IV diagnostics currently require no AR errors or coefficient restrictions"
        )
    if covariance not in {"homoskedastic", "HC0", "HAC"}:
        raise ModelValidationError("covariance must be homoskedastic, HC0 or HAC")
    if type(lags) is not int or lags < 0 or (lags and covariance != "HAC"):
        raise ModelValidationError("positive lags require HAC")
    if type(correction) is not bool or (correction and covariance == "homoskedastic"):
        raise ModelValidationError("correction requires robust covariance")
    if rank_rtol is not None and (
        isinstance(rank_rtol, bool) or not np.isfinite(rank_rtol) or rank_rtol <= 0
    ):
        raise ModelValidationError("rank_rtol must be positive and finite")
    if (
        isinstance(perfect_fit_rtol, bool)
        or not np.isfinite(perfect_fit_rtol)
        or perfect_fit_rtol < 0
    ):
        raise ModelValidationError("perfect_fit_rtol must be finite and nonnegative")
    if lags >= len(sample.response):
        raise ModelValidationError("lags must be smaller than the sample size")
    if (
        lags
        and sample.periods
        and any(
            b.ordinal != a.ordinal + 1
            for a, b in zip(sample.periods, sample.periods[1:])
        )
    ):
        raise ModelValidationError("HAC requires contiguous observations")
    names = select_names(endogenous, label="endogenous", allow_empty=False)
    if set(names) - set(sample.names):
        raise ModelValidationError(
            "endogenous must contain unique fitted coefficient names"
        )
    x, z, y = sample.design, sample.instruments, sample.response
    positions = [sample.names.index(name) for name in names]
    controls = [j for j in range(x.shape[1]) if j not in positions]
    w = x[:, controls]
    kw = rank(w, rank_rtol)
    if kw != len(controls):
        raise IdentificationError("included exogenous controls are rank deficient")
    qw = np.linalg.qr(w, mode="reduced")[0] if kw else np.empty((len(y), 0))
    qz = np.linalg.qr(z, mode="reduced")[0]
    tolerance = (
        rank_rtol if rank_rtol is not None else max(z.shape) * np.finfo(float).eps * 100
    )
    if kw and np.linalg.norm(w - qz @ (qz.T @ w)) > tolerance * np.linalg.norm(w):
        raise ModelValidationError(
            "included exogenous controls must lie in the instrument span"
        )
    residual_z = qz - qw @ (qw.T @ qz)
    u, _, _ = np.linalg.svd(residual_z, full_matrices=False)
    q = z.shape[1] - kw
    if q < 1:
        raise IdentificationError("no excluded instrument directions remain")
    # Known dimension avoids accepting floating-point remnants of projected controls.
    excluded = u[:, :q]
    restriction = excluded.T @ z

    # Remove an offset only when the included controls span a constant. This
    # preserves the null and avoids fitting a large intercept by cancellation.
    ones = np.ones(len(y))
    controls_include_constant = bool(kw) and np.linalg.norm(
        ones - qw @ (qw.T @ ones)
    ) <= tolerance * np.linalg.norm(ones)
    constant_coefficients = (
        np.linalg.lstsq(z, ones, rcond=rank_rtol)[0]
        if controls_include_constant
        else np.zeros(z.shape[1])
    )

    def variation(response: np.ndarray) -> np.ndarray:
        centered = response - response[0] if controls_include_constant else response
        return centered - qw @ (qw.T @ centered)

    def auxiliary(response: np.ndarray) -> tuple[LinearFit, TestStatistic, str | None]:
        offset = float(response[0]) if controls_include_constant else 0.0
        working_response = response - offset
        working = fit_linear(working_response, z, rank_rtol=rank_rtol)
        fitted = replace(
            working,
            coefficients=working.coefficients + offset * constant_coefficients,
            fitted=working.fitted + offset,
        )
        assert fitted.sample is not None and working.sample is not None
        fitted = replace(
            fitted,
            sample=replace(
                fitted.sample,
                response=response,
                periods=sample.periods,
                names=tuple(f"instrument_{j + 1}" for j in range(z.shape[1])),
            ),
        )
        relevant_scale = float(np.linalg.norm(variation(response)))
        precision_floor = max(
            0.5 * float(np.linalg.norm(np.spacing(response))),
            np.finfo(float).eps
            * max(z.shape)
            * float(np.linalg.norm(working_response)),
        )
        threshold = max(perfect_fit_rtol * relevant_scale, precision_floor)
        if np.linalg.norm(working.residuals) <= threshold:
            return (
                fitted,
                TestStatistic(float("nan"), float("nan"), "unavailable", ()),
                (
                    "perfect prediction within control-adjusted variation and numerical precision tolerance; residual variance cannot support the auxiliary test"
                ),
            )
        cov = (
            fitted.covariance
            if covariance == "homoskedastic"
            else replace(
                working, sample=replace(working.sample, periods=sample.periods)
            )
            .infer(
                method="sandwich",
                lags=lags,
                correction=correction,
                rank_rtol=rank_rtol,
            )
            .covariance
        )
        delta = restriction @ working.coefficients
        variance = restriction @ cov @ restriction.T
        if rank(variance, rank_rtol) < q:
            return (
                fitted,
                TestStatistic(float("nan"), float("nan"), "unavailable", ()),
                ("auxiliary test covariance is singular; statistic unavailable"),
            )
        statistic = float(delta @ np.linalg.solve(variance, delta))
        if covariance == "homoskedastic":
            statistic /= q
            test = TestStatistic(
                statistic, float(f.sf(statistic, q, fitted.df)), "F", (q, fitted.df)
            )
        else:
            test = TestStatistic(statistic, float(chi2.sf(statistic, q)), "chi2", (q,))
        return fitted, test, None

    stages, partial, strength, unavailable = {}, {}, {}, {}
    for name, j in zip(names, positions, strict=True):
        first, test, reason = auxiliary(x[:, j])
        if reason is not None:
            unavailable[name] = reason
        residual_x = variation(x[:, j])
        total = float(residual_x @ residual_x)
        stages[name], strength[name] = first, test
        partial[name] = 1 - first.sse / total if total else float("nan")
    ar = None
    ar_reason = None
    if null is not None:
        if set(null) != set(names) or any(
            isinstance(v, bool) or not np.isfinite(v) for v in null.values()
        ):
            raise ModelValidationError(
                "null must supply finite values for every endogenous coefficient"
            )
        _, ar, ar_reason = auxiliary(
            y - x[:, positions] @ np.array([null[name] for name in names])
        )
    return IVDiagnostics(
        stages,
        partial,
        strength,
        ar,
        covariance,
        (
            "Instrument exogeneity is assumed, not tested by relevance statistics.",
            "Marginal relevance is not a joint identification diagnostic; no universal robust F cutoff applies.",
            "Anderson–Rubin tests a joint coefficient null, not overidentifying restrictions.",
            *(
                f"{name}: relevance test unavailable: {reason}"
                for name, reason in unavailable.items()
            ),
            *((f"Anderson–Rubin unavailable: {ar_reason}",) if ar_reason else ()),
        ),
        unavailable,
    )
