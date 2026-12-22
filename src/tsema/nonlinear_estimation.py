"""Fit nonlinear regression parameters with explicit local optimization policy.

Array callbacks and model expressions use the same bounded least-squares
service. Model fits evaluate the existing expression objects on observed data;
they do not introduce a language or a simulation mode.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from ._estimation_selection import (
    check_joint_selection,
    equation_parameters,
)
from .errors import ConvergenceError, IdentificationError, ModelValidationError
from .estimation import _check_fixed_equalities
from .evaluation import Value, evaluate
from .expressions import Reference
from .joint_estimation import JointFit
from .model import ModelSpec, _parameter_names, _selected_names
from .numerics import FloatArray, finite_array, rank
from .time import PeriodIndex


@dataclass(frozen=True, slots=True)
class NonlinearOptions:
    """Local least-squares method, stopping, rank and allocation settings.

    Parameters
    ----------
    method : str, optional
        Least-squares algorithm: bounded "trf" or "dogbox", or unbounded "lm".
        Default is 'trf'.
    ftol : float, optional
        Relative objective-change stopping tolerance. Default is 1e-10.
    xtol : float, optional
        Relative parameter-step stopping tolerance. Default is 1e-10.
    gtol : float, optional
        Gradient stopping tolerance for the nonlinear estimator. Default is
        1e-10.
    max_evaluations : int, optional
        Maximum counted work events for the selected estimator or target
        algorithm. Default is 10000.
    derivative_rtol : float, optional
        Relative finite-difference step for numerical derivatives. Default is
        1e-05.
    rank_rtol : float | None, optional
        Relative singular-value threshold. None uses max(matrix.shape) times
        float64 machine epsilon. Default is None.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

    Notes
    -----
    trf supports box bounds; lm is for unbounded problems. All prediction calls,
    including numerical-Jacobian probes, count toward max_evaluations. Analytic
    Jacobian callbacks can be supplied to the array service.
    """

    method: str = "trf"
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    max_evaluations: int = 10000
    derivative_rtol: float = 1e-5
    rank_rtol: float | None = None
    memory_budget_bytes: int = 256 * 1024**2

    def __post_init__(self) -> None:
        if self.method not in {"trf", "lm", "dogbox"}:
            raise ModelValidationError("nonlinear method must be trf, lm or dogbox")
        for name in ("ftol", "xtol", "gtol", "derivative_rtol"):
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or v <= np.finfo(float).eps:
                raise ModelValidationError(
                    "nonlinear tolerances must exceed machine epsilon"
                )
        if self.rank_rtol is not None and (
            isinstance(self.rank_rtol, bool)
            or not math.isfinite(self.rank_rtol)
            or self.rank_rtol <= 0
        ):
            raise ModelValidationError("invalid nonlinear rank tolerance")
        if any(
            type(v) is not int or v < 1
            for v in (self.max_evaluations, self.memory_budget_bytes)
        ):
            raise ModelValidationError("nonlinear budgets must be positive integers")


def fit_nonlinear_arrays(
    response: ArrayLike,
    predict: Callable[[FloatArray], ArrayLike],
    initial: ArrayLike,
    *,
    names: tuple[str, ...] | None = None,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    jacobian: Callable[[FloatArray], ArrayLike] | None = None,
    options: NonlinearOptions = NonlinearOptions(),
) -> JointFit:
    """Minimize squared response-prediction errors with a full-rank local
    Jacobian.

    Parameters
    ----------
    response : array_like
        Observed response in equation units, one value per row.
    predict : Callable[[ndarray], array_like]
        Deterministic prediction callback receiving a parameter vector.
    initial : array_like
        Initial coefficient vector, in predict/jacobian column order.
    names : tuple[str, ...] | None, optional
        Ordered selected names; duplicates are rejected. Default is None.
    bounds : tuple[array_like, array_like] | None, optional
        Lower and upper limits, in the same coordinate order as the estimated
        or controlled values. Default is None.
    jacobian : Callable[[ndarray], array_like] | None, optional
        Derivative provider or derivative policy for the selected numerical
        operation. Default is None.
    options : NonlinearOptions, optional
        Immutable estimator settings. None selects the corresponding default
        options. Default is NonlinearOptions().

    Returns
    -------
    JointFit
        Local least-squares estimate and the full-rank local Jacobian
        diagnostics.

    Notes
    -----
    No intercept or missing-row removal is implicit. The covariance is a local
    homoskedastic Gauss-Newton approximation; it is withheld at active bounds.
    Prediction/Jacobian callbacks are explicitly supplied Python functions, not
    executable model-file content. Convergence does not imply a global optimum.
    """
    if not isinstance(options, NonlinearOptions):
        raise ModelValidationError("options must be NonlinearOptions")
    y, point = finite_array(response, ndim=1), finite_array(initial, ndim=1)
    k = len(point)
    labels = (
        names if names is not None else tuple(f"coefficient_{j + 1}" for j in range(k))
    )
    if not k or len(y) <= k or len(labels) != k or len(set(labels)) != k:
        raise IdentificationError(
            "nonlinear fit needs unique names and positive residual degrees of freedom"
        )
    if 8 * (8 * len(y) * k + 6 * k * k + 8 * len(y)) > options.memory_budget_bytes:
        raise ModelValidationError("nonlinear workspace exceeds memory budget")
    if bounds is None:
        lower, upper = np.full(k, -np.inf), np.full(k, np.inf)
    else:
        lower, upper = (np.asarray(v, dtype=float) for v in bounds)
        if (
            lower.shape != (k,)
            or upper.shape != (k,)
            or np.any(np.isnan(lower) | np.isnan(upper))
        ):
            raise ModelValidationError(
                "nonlinear bounds require matching numeric vectors"
            )
    if np.any(lower >= upper) or np.any(point < lower) or np.any(point > upper):
        raise ModelValidationError(
            "initial parameters must lie within nondegenerate bounds"
        )
    if options.method == "lm" and np.any(np.isfinite(lower) | np.isfinite(upper)):
        raise ModelValidationError("lm does not support bounds; choose trf or dogbox")
    calls = 0

    def residual(b: FloatArray) -> FloatArray:
        nonlocal calls
        if calls >= options.max_evaluations:
            raise ConvergenceError("nonlinear evaluation budget exceeded")
        calls += 1
        prediction = finite_array(predict(b), ndim=1)
        if prediction.shape != y.shape:
            raise ModelValidationError("prediction shape differs from response")
        return prediction - y

    def derivative(b: FloatArray) -> FloatArray:
        if jacobian is None:
            matrix = np.empty((len(y), k))
            for j in range(k):
                step = options.derivative_rtol * max(1.0, abs(b[j]))
                hp, hm = min(step, upper[j] - b[j]), min(step, b[j] - lower[j])
                if min(hp, hm) >= step / 2:
                    hp = hm = min(hp, hm)
                elif hp >= hm:
                    hm = 0
                else:
                    hp = 0
                plus, minus = b.copy(), b.copy()
                plus[j] += hp
                minus[j] -= hm
                distance = plus[j] - minus[j]
                if distance == 0:
                    raise ConvergenceError(
                        "nonlinear derivative step is below numeric resolution"
                    )
                matrix[:, j] = (residual(plus) - residual(minus)) / distance
            return matrix
        matrix = finite_array(jacobian(b), ndim=2)
        if matrix.shape != (len(y), k):
            raise ModelValidationError("Jacobian dimensions mismatch")
        return matrix

    fitted = least_squares(
        residual,
        point,
        jac=derivative,
        bounds=(lower, upper),
        method=options.method,
        ftol=options.ftol,
        xtol=options.xtol,
        gtol=options.gtol,
        max_nfev=options.max_evaluations,
        x_scale="jac",
    )
    if not fitted.success:
        raise ConvergenceError(f"nonlinear estimation failed: {fitted.message}")
    matrix = derivative(fitted.x)
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0) or rank(matrix / scales, options.rank_rtol) != k:
        raise IdentificationError("nonlinear parameters are not locally identified")
    errors = -finite_array(fitted.fun, ndim=1)
    _, singular, vt = np.linalg.svd(matrix / scales, full_matrices=False)
    factor = (vt.T / singular) / scales[:, None]
    active = bool(np.any(fitted.active_mask))
    cov = None if active else (errors @ errors / (len(y) - k)) * (factor @ factor.T)
    return JointFit(
        tuple(labels),
        fitted.x,
        cov,
        {"regression": y - errors},
        {"regression": errors},
        "nonlinear_least_squares",
        {
            "evaluations": calls,
            "free_parameters": k,
            "optimizer_status": int(fitted.status),
            "optimality": float(fitted.optimality),
            "active_bounds": int(np.count_nonzero(fitted.active_mask)),
            "covariance": "unavailable at active bounds"
            if active
            else "local homoskedastic Gauss-Newton; asymptotic",
            "jacobian": "analytic"
            if jacobian is not None
            else "central/one-sided finite differences",
        },
        settings=asdict(options),
    )


def fit_nonlinear(
    model: ModelSpec,
    data: Mapping[str, Value],
    *,
    index: PeriodIndex,
    initial: Mapping[str, float],
    estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
    equations: tuple[str, ...] | None = None,
    options: NonlinearOptions = NonlinearOptions(),
) -> JointFit:
    """Fit observed model equations jointly, allowing shared nonlinear parameters.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    initial : Mapping[str, float]
        Starting parameter values for nonlinear least squares. Supply exactly
        the selected coefficient names.
    estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
        Parameter tuple for all selected equations, or a mapping from equations
        to parameter tuples. A mapping also selects equations and must list
        shared estimated names in every
        equation that uses them. A mapping excludes the equations argument.
        Omit both to use the model selection if present. Calibrate other
        parameters. Default is None.
    equations : tuple[str, ...] | None, optional
        Endogenous equation names in residual order. None selects all equations
        unless estimate is a mapping. Default is None.
    options : NonlinearOptions, optional
        Immutable estimator settings. None selects the corresponding default
        options. Default is NonlinearOptions().

    Returns
    -------
    JointFit
        Local nonlinear estimates, labelled covariance and diagnostics under
        the declared assumptions.

    Notes
    -----
    When neither a call nor the model selects coefficients, initial supplies
    their names and all equations are used unless equations is provided. An estimate mapping selects both
    coefficients and equations. Every selected period is used. Bounds come from Parameter;
    coefficient equalities involving estimated parameters require explicit model
    reparameterization. AR/IV declarations are not silently converted to NLS.
    """
    if isinstance(estimate, Mapping) or (
        estimate is None and equations is None and model.default_estimate
    ):
        if equations is not None:
            raise ModelValidationError(
                "an estimate mapping and equations are mutually exclusive"
            )
        groups = equation_parameters(model, estimate)
        check_joint_selection(model, groups)
        names = _selected_names(groups)
        outputs = tuple(groups)
    else:
        names = (
            tuple(initial)
            if estimate is None
            else _parameter_names(estimate, label="estimate")
        )
        outputs = model.endogenous if equations is None else tuple(equations)
    declared = {p.name: p for p in model.parameters}
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) != set(initial)
        or set(names) - declared.keys()
    ):
        raise ModelValidationError(
            "initial must provide exactly the named estimated parameters"
        )
    if (
        not outputs
        or len(set(outputs)) != len(outputs)
        or set(outputs) - set(model.endogenous)
    ):
        raise ModelValidationError(
            "nonlinear equations must be distinct endogenous names"
        )
    if any(set(r.coefficients) & set(names) for r in model.restrictions):
        raise ModelValidationError(
            "nonlinear coefficient equalities require explicit reparameterization"
        )
    if any(
        r.equation in outputs
        and (
            r.method == "iv"
            or r.error.order
            or r.conditional_sample is not None
            or r.sample_start is not None
        )
        for r in model.regressions
    ):
        raise ModelValidationError(
            "NLS requires an explicit common sample without IV/AR or declaration masks"
        )
    if any(model.equation(n).branches for n in outputs):
        raise ModelValidationError(
            "nonlinear fitting requires smooth branch-free equations"
        )
    fixed = {
        p.name: p.value
        for p in model.parameters
        if p.name not in names and p.value is not None
    }
    if set(fixed) | set(names) != set(declared):
        raise ModelValidationError("calibrate all nonestimated parameters")
    _check_fixed_equalities(model, fixed, names)
    periods = tuple(index)
    response = []
    for period in periods:
        for name in outputs:
            transform = model.equation(name).observation_transform
            observed = float(evaluate(Reference(name), data, period=period))
            previous = (
                float(
                    evaluate(
                        Reference(name), data, period=period.shift(-transform.periods)
                    )
                )
                if transform.temporal
                else None
            )
            response.append(transform.apply(observed, previous=previous))

    expressions = {n: model.equation(n).expression for n in outputs}
    bound_pairs = {n: declared[n].bounds or (-np.inf, np.inf) for n in names}

    def predict(b: FloatArray) -> FloatArray:
        context = {**data, **fixed, **dict(zip(names, map(float, b)))}
        values = []
        for p in periods:
            for name in outputs:
                expression = expressions[name]
                assert expression is not None
                values.append(float(evaluate(expression, context, period=p)))
        return np.asarray(values)

    result = fit_nonlinear_arrays(
        response,
        predict,
        [initial[n] for n in names],
        names=names,
        bounds=(
            [bound_pairs[n][0] for n in names],
            [bound_pairs[n][1] for n in names],
        ),
        options=options,
    )
    return replace(
        result,
        parameters={**fixed, **dict(zip(names, map(float, result.coefficients)))},
        periods=periods,
        source_model=model,
        fitted={
            n: result.fitted["regression"].reshape(len(periods), -1)[:, j]
            for j, n in enumerate(outputs)
        },
        residuals={
            n: result.residuals["regression"].reshape(len(periods), -1)[:, j]
            for j, n in enumerate(outputs)
        },
    )
