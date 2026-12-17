"""Estimate linear equation systems with shared coefficients and correlated errors.

System fits use a common observed sample and explicit coefficient labels.
Known-covariance GLS and feasible SUR share Cholesky whitening and constrained
least squares; no cross-time covariance or instrumental-variable identification
is inferred from contemporaneous error correlation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular

from ._estimation_selection import check_joint_selection, fit_model
from .errors import (
    ConvergenceError,
    DomainError,
    IdentificationError,
    ModelValidationError,
)
from .estimation import (
    _assemble_regression,
    _check_fixed_equalities,
    _restriction_basis,
)
from .evaluation import Value
from .model import ModelSpec, RegressionSpec
from .numerics import FloatArray, finite_array, frozen_array, identified_lstsq, rank
from .time import Period, PeriodIndex

if TYPE_CHECKING:
    from .inference import InferenceResult
    from .reporting import FitSummary
    from .simulation import ErrorState


@dataclass(frozen=True, slots=True)
class JointFit:
    """Immutable system or nonlinear estimates, with labelled joint covariance.

    Attributes
    ----------
    names : tuple[str, ...]
        Ordered selected names; duplicates are rejected.
    coefficients : ndarray
        Coefficient values in declared order.
    covariance : ndarray | None
        Covariance matrix in the declared coordinate order.
    fitted : Mapping[str, ndarray]
        Fitted equation response values on the estimation sample.
    residuals : Mapping[str, ndarray]
        Original equation residuals or structural regression residuals on the
        reported support.
    method : str
        Estimator identifier: "gls", "sur" or "nonlinear_least_squares".
    diagnostics : Mapping[str, float | int | str]
        Labelled fit or solve diagnostics, including the applicable numerical
        and statistical conventions.
    parameters : Mapping[str, float]
        Complete scalar parameter mapping, combining estimates and calibrated
        values.
    periods : tuple[Period, ...]
        Estimation periods in sample order. Empty for direct array fits.
    source_model : ModelSpec | None
        Model declarations from which the fit was assembled, or None for direct
        array fits.
    settings : Mapping[str, float | int | str | bool | None]
        Numerical settings used for estimation.
    weighting_covariance : ndarray | None
        Equation-error covariance used to weight the joint estimate.
    error_covariance : ndarray | None
        Equation-error covariance estimated from the final residuals of the
        linear system fit, in equation order. None for nonlinear fits.

    Notes
    -----
    Covariance is conditional on SUR weights or a local nonlinear linearization;
    it is unavailable at active nonlinear bounds. No AR state is estimated by
    these methods. source_model is present for model fits and absent for arrays.
    """

    names: tuple[str, ...]
    coefficients: FloatArray
    covariance: FloatArray | None
    fitted: Mapping[str, FloatArray]
    residuals: Mapping[str, FloatArray]
    method: str
    diagnostics: Mapping[str, float | int | str]
    parameters: Mapping[str, float] = field(default_factory=dict)
    periods: tuple[Period, ...] = ()
    source_model: ModelSpec | None = None
    settings: Mapping[str, float | int | str | bool | None] = field(
        default_factory=dict
    )
    weighting_covariance: FloatArray | None = None
    error_covariance: FloatArray | None = None

    def __post_init__(self) -> None:
        names = tuple(self.names)
        b = finite_array(self.coefficients, ndim=1)
        if len(names) != len(b) or len(set(names)) != len(names) or not names:
            raise ModelValidationError("joint estimates require unique parameter names")
        object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "coefficients", frozen_array(b))
        for name in ("covariance", "weighting_covariance", "error_covariance"):
            value = getattr(self, name)
            if value is not None:
                array = finite_array(value, ndim=2)
                if name == "covariance" and array.shape != (len(b), len(b)):
                    raise ModelValidationError("joint covariance dimensions mismatch")
                object.__setattr__(self, name, frozen_array(array))
        for name in ("fitted", "residuals"):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {
                        k: frozen_array(finite_array(v, ndim=1))
                        for k, v in getattr(self, name).items()
                    }
                ),
            )
        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(dict(self.parameters) or dict(zip(names, map(float, b)))),
        )
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        object.__setattr__(self, "periods", tuple(self.periods))

    def infer(self, *, confidence_level: float = 0.95) -> InferenceResult:
        """Return normal marginal inference for the reported joint covariance.

        Parameters
        ----------
        confidence_level : float, optional
            Coverage level for marginal parameter intervals, strictly between zero
            and one. Default is 0.95.

        Returns
        -------
        InferenceResult
            Parameter uncertainty under the selected inference convention;
            estimates remain unchanged.

        Notes
        -----
        Estimated SUR weights and nonlinear curvature are treated conditionally.
        This is not a weak-instrument, selection or active-bound correction.
        """
        from .inference import infer_parameters

        return infer_parameters(self, confidence_level=confidence_level)

    def summary(self, *, inference: InferenceResult | None = None) -> FitSummary:
        """Summarize joint coefficients, covariance and sample diagnostics.

        Parameters
        ----------
        inference : InferenceResult | None, optional
            Parameter inference result to display. None uses the fitted result's default
            inference. Default is None.

        Returns
        -------
        FitSummary
            Structured coefficient and equation summaries suitable for printing or
            programmatic inspection.
        """
        from .reporting import summarize_fit

        return summarize_fit(self, inference=inference)

    def error_states(self) -> Mapping[str, ErrorState]:
        """Return an empty state mapping: joint methods here do not estimate AR
        errors.

        Returns
        -------
        Mapping[str, ErrorState]
            Equation-to-AR-state mapping retaining the observed estimation periods.
        """
        return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class SystemOptions:
    """SUR iteration, equality, rank and dense-workspace policy.

    Parameters
    ----------
    iterate : bool, optional
        Iterate feasible SUR weights when True; False performs the two-step
        estimate. Default is False.
    max_iterations : int, optional
        Maximum accepted outer iterations; exhaustion does not count as
        convergence. Default is 100.
    atol : float, optional
        Nonnegative absolute acceptance tolerance, in the units of the compared
        values. Default is 1e-10.
    rtol : float, optional
        Nonnegative relative acceptance tolerance, applied to the documented
        comparison scale. Default is 1e-08.
    rank_rtol : float | None, optional
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon. Default is None.
    covariance_rtol : float, optional
        Relative tolerance for covariance symmetry checks. Default is 1e-12.
    restriction_atol : float, optional
        Absolute feasibility tolerance for coefficient equalities in their
        original units. Default is 1e-10.
    restriction_rtol : float, optional
        Relative feasibility tolerance for coefficient equalities. Default is
        1e-09.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

    Notes
    -----
    iterate=False performs conventional two-step SUR. With a known covariance,
    only one GLS step is needed and iterate=True is inapplicable.
    """

    iterate: bool = False
    max_iterations: int = 100
    atol: float = 1e-10
    rtol: float = 1e-8
    rank_rtol: float | None = None
    covariance_rtol: float = 1e-12
    restriction_atol: float = 1e-10
    restriction_rtol: float = 1e-9
    memory_budget_bytes: int = 256 * 1024**2

    def __post_init__(self) -> None:
        if (
            type(self.iterate) is not bool
            or type(self.max_iterations) is not int
            or self.max_iterations < 1
        ):
            raise ModelValidationError("invalid SUR iteration policy")
        for name in (
            "atol",
            "rtol",
            "restriction_atol",
            "restriction_rtol",
            "covariance_rtol",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ModelValidationError(
                    "system tolerances must be positive finite numbers"
                )
        if self.rank_rtol is not None and (
            isinstance(self.rank_rtol, bool)
            or not math.isfinite(self.rank_rtol)
            or self.rank_rtol <= 0
        ):
            raise ModelValidationError("rank_rtol must be positive")
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes < 1:
            raise ModelValidationError("system memory budget must be positive")


def _solve_gls(
    y: FloatArray,
    x: FloatArray,
    sigma: FloatArray,
    basis: tuple[FloatArray, FloatArray],
    rtol: float | None,
    symmetry_rtol: float = 1e-12,
) -> tuple[FloatArray, FloatArray]:
    """Whiten only the equation axis; never allocate a Kronecker covariance."""
    n, m, _ = x.shape
    if sigma.shape != (m, m) or not np.allclose(
        sigma, sigma.T, atol=0, rtol=symmetry_rtol
    ):
        raise ModelValidationError(
            "error covariance must be symmetric with equation dimensions"
        )
    diagonal = np.diag(sigma)
    if np.any(diagonal <= 0):
        raise IdentificationError("error covariance must have positive variances")
    units = np.sqrt(diagonal)
    correlation = sigma / units[:, None] / units[None, :]
    if rank(correlation, rtol) != m:
        raise IdentificationError(
            "error covariance is singular at the selected rank tolerance"
        )
    try:
        lower = units[:, None] * np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError as exc:
        raise IdentificationError("error covariance must be positive definite") from exc
    b0, null = basis
    d = null.shape[1]
    if n * m <= d:
        raise IdentificationError(
            "positive system residual degrees of freedom required"
        )
    response = solve_triangular(lower, (y - x @ b0).T, lower=True).T.ravel()
    if not d:
        return b0, np.zeros((len(b0), len(b0)))
    free = x @ null
    design = (
        solve_triangular(lower, free.transpose(1, 0, 2).reshape(m, n * d), lower=True)
        .reshape(m, n, d)
        .transpose(1, 0, 2)
        .reshape(n * m, d)
    )
    scales = np.linalg.norm(design, axis=0)
    if np.any(scales == 0):
        raise IdentificationError("system has unidentified parameter directions")
    scaled = design / scales
    theta = identified_lstsq(scaled, response, rtol) / scales
    _, singular, vt = np.linalg.svd(scaled, full_matrices=False)
    factor = null @ ((vt.T / singular) / scales[:, None])
    return b0 + null @ theta, factor @ factor.T


def fit_linear_system(
    responses: Mapping[str, ArrayLike],
    designs: Mapping[str, ArrayLike],
    *,
    coefficient_names: Mapping[str, tuple[str, ...]] | None = None,
    error_covariance: ArrayLike | None = None,
    restrictions: tuple[ArrayLike, ArrayLike] | None = None,
    options: SystemOptions = SystemOptions(),
) -> JointFit:
    """Fit a balanced linear system by known-covariance GLS or feasible SUR.

    Parameters
    ----------
    responses : Mapping[str, array_like]
        Equation-to-response mapping, with observations in the same row order.
    designs : Mapping[str, array_like]
        Equation-to-design mapping. Rows must identify the same observations
        across equations.
    coefficient_names : Mapping[str, tuple[str, ...]] | None, optional
        Column names for each design matrix. Names shared across equations
        identify the same coefficient. Default is None.
    error_covariance : array_like | None, optional
        Known positive-definite equation-error covariance in equation order.
        None estimates feasible SUR weights. Default is None.
    restrictions : tuple[array_like, array_like] | None, optional
        Declared coefficient equalities or matrix/vector `(R, r)` defining
        `R @ beta = r`. Default is None.
    options : SystemOptions, optional
        Immutable estimator settings. None selects the corresponding default
        options. Default is SystemOptions().

    Returns
    -------
    JointFit
        Joint coefficients and covariance in the global coefficient-name order.

    Notes
    -----
    Row positions must describe the same observations in every equation. Shared
    coefficient labels impose equality across equations; otherwise labels are
    equation-qualified. No intercept, row deletion or covariance ridge is added.
    Feasible covariance uses E.T@E/n; uncertainty is conditional on fitted weights.
    Regressors must satisfy the chosen exogeneity assumptions; SUR is not 3SLS.
    """
    if not isinstance(options, SystemOptions):
        raise ModelValidationError("options must be SystemOptions")
    equations = tuple(responses)
    if not equations or set(equations) != set(designs):
        raise ModelValidationError(
            "responses/designs require the same nonempty equation names"
        )
    if coefficient_names is not None and set(coefficient_names) != set(equations):
        raise ModelValidationError("coefficient_names must cover every equation")
    ys = {e: finite_array(responses[e], ndim=1) for e in equations}
    xs = {e: finite_array(designs[e], ndim=2) for e in equations}
    n, m = len(ys[equations[0]]), len(equations)
    labels = {}
    for e in equations:
        labels[e] = (
            tuple(coefficient_names[e])
            if coefficient_names is not None
            else tuple(f"{e}:{j + 1}" for j in range(xs[e].shape[1]))
        )
        if (
            xs[e].shape != (n, len(labels[e]))
            or len(ys[e]) != n
            or not labels[e]
            or len(set(labels[e])) != len(labels[e])
            or any(not isinstance(v, str) or not v for v in labels[e])
        ):
            raise ModelValidationError(
                "system requires balanced rows and unique local coefficient labels"
            )
    names = tuple(dict.fromkeys(v for e in equations for v in labels[e]))
    if (
        8 * (6 * n * m * len(names) + 6 * len(names) ** 2 + 4 * m * m)
        > options.memory_budget_bytes
    ):
        raise ModelValidationError("system workspace exceeds memory budget")
    y = np.column_stack([ys[e] for e in equations])
    x = np.zeros((n, m, len(names)))
    for j, e in enumerate(equations):
        for k, name in enumerate(labels[e]):
            x[:, j, names.index(name)] = xs[e][:, k]
    basis = _restriction_basis(
        len(names),
        restrictions,
        options.rank_rtol,
        restriction_atol=options.restriction_atol,
        restriction_rtol=options.restriction_rtol,
    )
    if error_covariance is not None and options.iterate:
        raise ModelValidationError("known error covariance does not use SUR iteration")
    if error_covariance is not None:
        sigma = finite_array(error_covariance, ndim=2)
        b = np.zeros(len(names))
    else:
        b, _ = _solve_gls(
            y, x, np.eye(m), basis, options.rank_rtol, options.covariance_rtol
        )
        residual = y - x @ b
        sigma = residual.T @ residual / n
    for iteration in range(1, options.max_iterations + 1):
        updated, cov = _solve_gls(
            y, x, sigma, basis, options.rank_rtol, options.covariance_rtol
        )
        prediction = x @ updated
        residual = y - prediction
        next_sigma = residual.T @ residual / n
        converged = np.all(
            abs(updated - b) <= options.atol + options.rtol * np.maximum(1, abs(b))
        ) and np.all(
            abs(next_sigma - sigma)
            <= options.atol + options.rtol * np.maximum(1, abs(sigma))
        )
        b = updated
        if not options.iterate or converged:
            break
        sigma = next_sigma
    else:
        raise ConvergenceError("SUR iteration limit exceeded")
    return JointFit(
        names,
        b,
        cov,
        {e: prediction[:, j] for j, e in enumerate(equations)},
        {e: residual[:, j] for j, e in enumerate(equations)},
        "gls" if error_covariance is not None else "sur",
        {
            "iterations": iteration,
            "observations_per_equation": n,
            "free_parameters": basis[1].shape[1],
            "covariance": "known"
            if error_covariance is not None
            else "conditional plug-in; asymptotic",
            "covariance_divisor": n,
        },
        settings=asdict(options),
        weighting_covariance=sigma,
        error_covariance=next_sigma,
    )


def fit_system(
    model: ModelSpec,
    data: Mapping[str, Value],
    *,
    index: PeriodIndex,
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
    regressions: tuple[RegressionSpec, ...] | None = None,
    error_covariance: ArrayLike | None = None,
    options: SystemOptions = SystemOptions(),
) -> JointFit:
    """Estimate linear equations jointly using SUR or known-covariance GLS.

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
        Coefficient tuples by equation, or a tuple for a single-equation model.
        Shared names are estimated jointly. None uses stored declarations.
        Cannot replace stored regressions; mutually exclusive with regressions.
        Global coefficient equalities remain enforced. Default is None.
    regressions : tuple[RegressionSpec, ...] | None, optional
        Explicit complete replacement of stored regression declarations for this
        call. Must be OLS without AR errors. Default is None.
    error_covariance : array_like | None, optional
        Known positive-definite equation-error covariance in equation order.
        None estimates feasible SUR weights. Default is None.
    options : SystemOptions, optional
        Immutable estimator settings. None selects the corresponding default
        options. Default is SystemOptions().

    Returns
    -------
    JointFit
        Joint coefficients and covariance with equation-level samples and the
        effective weighting covariance.

    Notes
    -----
    Regression declarations must be OLS without AR errors and select identical
    periods. Global coefficient equalities and shared names are supported.
    Equation and parameter declaration order determines covariance coordinates.
    """
    model = fit_model(model, estimate=estimate, regressions=regressions, joint=True)
    if not model.regressions or any(
        r.method != "ols" or r.error.order for r in model.regressions
    ):
        raise ModelValidationError("SUR requires OLS declarations without AR errors")
    names = tuple(dict.fromkeys(p for r in model.regressions for p in r.estimate))
    parameters = {p.name: p.value for p in model.parameters if p.value is not None}
    if set(names) | set(parameters) != {p.name for p in model.parameters}:
        raise ModelValidationError("calibrate all nonestimated system parameters")
    check_joint_selection(model, {r.equation: r.estimate for r in model.regressions})
    _check_fixed_equalities(
        model,
        parameters,
        names,
        atol=options.restriction_atol,
        rtol=options.restriction_rtol,
    )
    records = {
        r.equation: _assemble_regression(
            model, data, index, replace(r, restrictions=()), parameters
        )
        for r in model.regressions
    }
    periods = next(iter(records.values())).periods
    if any(r.periods != periods for r in records.values()):
        raise ModelValidationError(
            "SUR requires identical selected periods; no implicit intersection"
        )
    rows, targets = [], []
    used = {name for r in model.regressions for name in r.restrictions}
    # Every global equality involving estimated parameters must remain effective.
    for restriction in model.restrictions:
        if set(restriction.coefficients) & set(names) or restriction.name in used:
            rows.append([restriction.coefficients.get(p, 0) for p in names])
            try:
                targets.append(
                    restriction.equals
                    - sum(
                        v * parameters[p]
                        for p, v in restriction.coefficients.items()
                        if p not in names
                    )
                )
            except KeyError as exc:
                raise ModelValidationError(
                    "uncalibrated fixed restriction parameter"
                ) from exc
    result = fit_linear_system(
        {e: r.response for e, r in records.items()},
        {e: r.design for e, r in records.items()},
        coefficient_names={r.equation: r.estimate for r in model.regressions},
        error_covariance=error_covariance,
        restrictions=(rows, targets) if rows else None,
        options=options,
    )
    parameters.update(zip(result.names, map(float, result.coefficients)))
    for p in model.parameters:
        if p.bounds and not p.bounds[0] <= parameters[p.name] <= p.bounds[1]:
            raise DomainError(
                "joint estimate violates parameter bounds; GLS does not impose box constraints"
            )
    return replace(
        result,
        parameters=parameters,
        periods=periods,
        source_model=model,
        fitted={e: result.fitted[e] + r.offsets for e, r in records.items()},
    )
