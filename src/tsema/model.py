"""Declare variables, parameters, equations and estimation settings.

ModelSpec validates the mathematical structure and symbol relationships of a
model. These declarations contain no observed data or numerical workspaces;
use Model to combine them with observations and solver settings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from types import MappingProxyType

import numpy as np

from ._name_selection import select_names
from .errors import ModelValidationError, ResourceLimitError
from .expressions import (
    Expression,
    ExpressionLimits,
    Kind,
    PolynomialLag,
    Reference,
    inspect_expression,
    is_affine,
    postorder,
    temporal_references,
    validate_name,
)
from .time import integer
from .transforms import ObservationTransform


def _finite(value: object, field: str) -> float:
    """Validate real finite configuration without numeric boolean coercion."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelValidationError(f"{field} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ModelValidationError(f"{field} exceeds finite precision") from exc
    if not math.isfinite(result):
        raise ModelValidationError(f"{field} must be finite")
    return result


def _bounds(value: tuple[float, float] | None) -> tuple[float, float] | None:
    """Copy and validate a finite ordered bound pair."""
    if value is None:
        return None
    if len(value) != 2:
        raise ModelValidationError("bounds require two finite endpoints")
    lo, hi = (_finite(x, "bound") for x in value)
    if lo > hi:
        raise ModelValidationError("lower bound exceeds upper bound")
    return lo, hi


@dataclass(frozen=True, slots=True)
class Variable:
    """A real-valued endogenous or exogenous symbol with descriptive units.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    role : str
        Variable role: "endo" is solved; "exo" is supplied.
    unit : str | None, optional
        Descriptive measurement unit; it does not automatically rescale
        observations. Default is None.
    scale : float, optional
        Positive coordinate scale used in numerical acceptance or constraint
        checks. Default is 1.0.
    domain : tuple[float, float] | None, optional
        Inclusive finite bounds on the variable level. None leaves the level
        unconstrained. Default is None.
    """

    name: str
    role: str
    unit: str | None = None
    scale: float = 1.0
    domain: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        validate_name(self.name)
        if self.role not in {"endo", "exo"}:
            raise ModelValidationError("variable role must be endo or exo")
        if self.unit is not None and not isinstance(self.unit, str):
            raise ModelValidationError("unit must be text")
        if _finite(self.scale, "scale") <= 0:
            raise ModelValidationError("variable scale must be positive")
        object.__setattr__(self, "domain", _bounds(self.domain))


@dataclass(frozen=True, slots=True)
class Parameter:
    """A scalar parameter, optionally calibrated and bounded.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    value : float | None, optional
        Calibrated scalar, or None when estimation or an explicit parameter
        mapping must supply it. Default is None.
    bounds : tuple[float, float] | None, optional
        Inclusive lower and upper bounds for this scalar parameter. Default is None.

    """

    name: str
    value: float | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        validate_name(self.name)
        bounds = _bounds(self.bounds)
        value = None if self.value is None else _finite(self.value, "parameter value")
        if (
            bounds is not None
            and value is not None
            and not bounds[0] <= value <= bounds[1]
        ):
            raise ModelValidationError("calibrated parameter is outside its bounds")
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True)
class Branch:
    """A boolean activation condition and the corresponding real expression.

    Parameters
    ----------
    when : Expression
        Boolean condition activating this equation branch.
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    """

    when: Expression
    expression: Expression


@dataclass(frozen=True, slots=True)
class Equation:
    """An equation defining one endogenous variable, with optional conditional branches.

    Parameters
    ----------
    output : str
        Endogenous variable defined by this equation.
    expression : Expression | None, optional
        Right-hand-side expression. None requires nonempty conditional branches.
        Default is None.
    branches : tuple[Branch, ...], optional
        Conditional alternatives. At most one condition may hold at a period.
        Default is ().
    transform : str | ObservationTransform, optional
        Map from output levels to equation units. Default is "identity";
        temporal maps use ObservationTransform with an explicit lag.
    fallback : str, optional
        Uncovered-branch policy: "error" or "observed". Default is 'error'.

    Attributes
    ----------
    observation_transform : ObservationTransform
        Validated dependent-variable transformation used by estimation and simulation.

    Notes
    -----
    Strings are not domain expressions. Use explicit AST nodes or the separate
    parse_expression frontend; this object never invokes a parser implicitly.
    """

    output: str
    expression: Expression | None = None
    branches: tuple[Branch, ...] = ()
    transform: str | ObservationTransform = "identity"
    fallback: str = "error"
    observation_transform: ObservationTransform = dataclass_field(init=False)

    def __post_init__(self) -> None:
        validate_name(self.output)
        object.__setattr__(self, "branches", tuple(self.branches))
        if (self.expression is None) == (not self.branches):
            raise ModelValidationError(
                "equation requires exactly one expression or branch collection"
            )
        if any(not isinstance(b, Branch) for b in self.branches):
            raise ModelValidationError("equation branches must be Branch objects")
        transform = (
            ObservationTransform(self.transform)
            if isinstance(self.transform, str)
            else self.transform
        )
        if not isinstance(transform, ObservationTransform) or self.fallback not in {
            "error",
            "observed",
        }:
            raise ModelValidationError("invalid equation transformation or fallback")
        object.__setattr__(self, "observation_transform", transform)
        if self.expression is not None and self.fallback != "error":
            raise ModelValidationError("fallback applies only to conditional equations")

    def expressions(self) -> tuple[Expression, ...]:
        """Return every expression/condition for structural validation.

        Returns
        -------
        tuple[Expression, ...]
            Every expression and branch condition requiring structural validation.
        """
        return tuple(expr for expr, _ in self._typed_expressions())

    def _typed_expressions(self) -> tuple[tuple[Expression, Kind], ...]:
        """Associate each branch condition and response with its required type."""
        if self.expression is not None:
            return ((self.expression, "real"),)
        return tuple(
            pair
            for b in self.branches
            for pair in ((b.when, "bool"), (b.expression, "real"))
        )


@dataclass(frozen=True, slots=True)
class LinearRestriction:
    """One explicit row of a parameter equality, sum(coefficients*p)=equals.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    coefficients : Mapping[str, float]
        Parameter-to-weight mapping for one equality row.
    equals : float
        Finite right-hand side of the coefficient equality.
    """

    name: str
    coefficients: Mapping[str, float]
    equals: float

    def __post_init__(self) -> None:
        validate_name(self.name)
        coefficients = {}
        for name, value in self.coefficients.items():
            validate_name(name)
            coefficients[name] = _finite(value, "restriction coefficient")
        object.__setattr__(self, "coefficients", MappingProxyType(coefficients))
        object.__setattr__(self, "equals", _finite(self.equals, "restriction target"))


@dataclass(frozen=True, slots=True)
class ErrorSpec:
    """Regression error specification: no AR filter at order=0, conditional AR
    otherwise.

    Parameters
    ----------
    order : int, optional
        Nonnegative autoregressive error order. Zero applies no AR-error filter.
        Default is 0.
    max_iterations : int, optional
        Maximum accepted outer iterations; exhaustion does not count as
        convergence. Default is 200.
    atol : float, optional
        Nonnegative absolute acceptance tolerance, in the units of the compared
        values. Default is 1e-10.
    rtol : float, optional
        Nonnegative relative acceptance tolerance, applied to the documented
        comparison scale. Default is 1e-08.
    stationarity_margin : float, optional
        Required excess of every AR polynomial root modulus over one. Default
        is 1e-06.
    instrument_policy : str, optional
        IV-AR moment policy: "filtered" filters instruments; "levels" retains
        their levels after conditioning rows. Default is 'filtered'.
    convergence : str, optional
        AR stopping rule: "joint" checks coefficient and AR updates; "ar"
        checks AR updates only. Default is 'joint'.
    ar_atol : float | None, optional
        Absolute AR-update tolerance. None inherits `atol`. Default is None.
    ar_rtol : float | None, optional
        Relative AR-update tolerance. None inherits `rtol`. Default is None.

    Notes
    -----
    max_iterations, atol and rtol control coefficient/error convergence;
    stationarity_margin bounds admissible AR roots. This declares the fitting
    policy; ErrorState separately stores disturbances used in simulation.

    convergence='joint' requires both beta and AR changes to meet the tolerance
    (default). 'ar' checks consecutive estimated AR vectors only, starting at
    the second update; regression coefficients need not have stabilized.
    A component passes when abs(new-old) <= atol + rtol * max(1, abs(old)).
    ar_atol/ar_rtol override the AR tolerances; None inherits atol/rtol.
    Zero relative tolerance permits an absolute-only stopping rule.

    instrument_policy controls IV estimation with AR errors: filtered applies
    the AR filter to instruments; levels only removes conditioning rows.
    Nondefault levels requires a positive order and an IV estimation context.
    The policies impose different moment conditions, not a numerical fallback.
    """

    order: int = 0
    max_iterations: int = 200
    atol: float = 1e-10
    rtol: float = 1e-8
    stationarity_margin: float = 1e-6
    instrument_policy: str = "filtered"
    convergence: str = "joint"
    ar_atol: float | None = None
    ar_rtol: float | None = None

    def __post_init__(self) -> None:
        if (
            integer(self.order, "AR order") < 0
            or integer(self.max_iterations, "AR iterations") < 1
        ):
            raise ModelValidationError("invalid AR order/iteration limit")
        for name in ("atol", "rtol", "ar_atol", "ar_rtol"):
            value = getattr(self, name)
            if (value is not None or name in {"atol", "rtol"}) and _finite(
                value, name
            ) < 0:
                raise ModelValidationError("AR tolerances must be nonnegative")
        if self.atol + self.rtol <= 0 or (
            (self.atol if self.ar_atol is None else self.ar_atol)
            + (self.rtol if self.ar_rtol is None else self.ar_rtol)
            <= 0
        ):
            raise ModelValidationError(
                "each convergence test needs a positive tolerance"
            )
        if _finite(self.stationarity_margin, "stationarity_margin") <= 0:
            raise ModelValidationError("AR stationarity margin must be positive")
        if not isinstance(self.convergence, str) or self.convergence not in {
            "joint",
            "ar",
        }:
            raise ModelValidationError("convergence must be joint or ar")
        if self.order == 0 and (
            self.convergence != "joint"
            or self.ar_atol is not None
            or self.ar_rtol is not None
        ):
            raise ModelValidationError("AR convergence options require positive order")
        if not isinstance(
            self.instrument_policy, str
        ) or self.instrument_policy not in {
            "filtered",
            "levels",
        }:
            raise ModelValidationError("instrument_policy must be filtered or levels")
        if self.instrument_policy == "levels" and self.order == 0:
            raise ModelValidationError("instrument_policy='levels' requires AR errors")


@dataclass(frozen=True, slots=True)
class RegressionSpec:
    """An OLS/2SLS regression specification, linear in the estimated coefficients.

    Parameters
    ----------
    equation : str
        Endogenous output identifying the regression equation.
    estimate : tuple[str, ...]
        Names of the coefficients estimated in this equation.
    method : str, optional
        Estimator: "ols" or "iv". IV requires explicit instrument expressions.
        Default is 'ols'.
    instruments : tuple[Expression, ...], optional
        Instrument expressions for IV regression, evaluated on observed data. OLS
        does not accept instruments. Default is ().
    restrictions : tuple[str, ...], optional
        Names of coefficient equalities imposed in this regression. Default is
        ().
    sample_start : str | None, optional
        Inclusive first estimation period. None imposes no additional start
        restriction. Default is None.
    sample_end : str | None, optional
        Inclusive last estimation period. None imposes no additional end
        restriction. Default is None.
    error : ErrorSpec, optional
        Error estimation settings. Order zero applies no AR-error filter;
        positive order selects conditional AR errors. Default is ErrorSpec().
    conditional_sample : Expression | None, optional
        Boolean expression selecting observed estimation periods. None uses all
        periods in the declared range. Default is None.
    """

    equation: str
    estimate: tuple[str, ...]
    method: str = "ols"
    instruments: tuple[Expression, ...] = ()
    restrictions: tuple[str, ...] = ()
    sample_start: str | None = None
    sample_end: str | None = None
    error: ErrorSpec = ErrorSpec()
    conditional_sample: Expression | None = None

    def __post_init__(self) -> None:
        validate_name(self.equation)
        for field in ("estimate", "instruments", "restrictions"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        _parameter_names(self.estimate, label="estimate")
        for name in self.restrictions:
            validate_name(name)
        if self.method not in {"ols", "iv"} or (
            self.method == "iv" and not self.instruments
        ):
            raise ModelValidationError(
                "OLS/IV method or required instruments are invalid"
            )
        if self.method == "ols" and self.instruments:
            raise ModelValidationError("OLS does not consume instruments")
        if not isinstance(self.error, ErrorSpec):
            raise ModelValidationError("error must be an ErrorSpec")
        if self.method != "iv" and self.error.instrument_policy != "filtered":
            raise ModelValidationError(
                "instrument_policy='levels' requires IV estimation"
            )
        if (self.sample_start is None) != (self.sample_end is None):
            raise ModelValidationError("both sample endpoints must be supplied")
        if self.sample_start is not None and (
            not isinstance(self.sample_start, str)
            or not self.sample_start
            or not isinstance(self.sample_end, str)
            or not self.sample_end
        ):
            raise ModelValidationError(
                "sample endpoints must be nonempty period labels"
            )


@dataclass(frozen=True, slots=True)
class PathConstraint:
    """A real residual or boolean predicate over trajectories or controls.

    Parameters
    ----------
    name : str
        Unique case-sensitive identifier.
    expression : Expression
        Immutable mathematical expression. Parse text with `parse_expression`
        first.
    relation : str, optional
        Constraint relation: "le", "eq" or boolean "predicate". Default is
        'le'.
    scale : float, optional
        Positive coordinate scale used in numerical acceptance or constraint
        checks. Default is 1.0.
    aggregation : str, optional
        Evaluate "each" period, a "sum", a "mean" or the "terminal" value.
        Predicates allow each/terminal only. Default is 'each'.
    scope : str, optional
        Constraint inputs: "trajectory" or "controls". Default is
        'trajectory'.
    """

    name: str
    expression: Expression
    relation: str = "le"
    scale: float = 1.0
    aggregation: str = "each"
    scope: str = "trajectory"

    def __post_init__(self) -> None:
        validate_name(self.name)
        if self.relation not in {"le", "eq", "predicate"} or self.aggregation not in {
            "each",
            "sum",
            "mean",
            "terminal",
        }:
            raise ModelValidationError("invalid path constraint relation/aggregation")
        if self.scope not in {"trajectory", "controls"} or (
            self.relation == "predicate"
            and self.aggregation not in {"each", "terminal"}
        ):
            raise ModelValidationError(
                "invalid constraint scope or predicate aggregation"
            )
        if _finite(self.scale, "constraint scale") <= 0:
            raise ModelValidationError("constraint scale must be positive")


@dataclass(frozen=True, slots=True)
class RestrictionSystem:
    """Immutable equality matrix with rank/redundancy diagnostics.

    Attributes
    ----------
    parameters : tuple[str, ...]
        Parameter names in the column order of the equality matrix.
    rows : tuple[tuple[float, ...], ...]
        Equality coefficient rows, in the recorded parameter order.
    targets : tuple[float, ...]
        Right-hand sides of coefficient equalities, in row order.
    rank : int
        Numerical rank at the effective relative tolerance.
    """

    parameters: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]
    targets: tuple[float, ...]
    rank: int

    @property
    def redundant_rows(self) -> int:
        """Count constraints that do not increase numerical rank."""
        return len(self.rows) - self.rank


def _coefficient_references(equation: Equation, limits: ExpressionLimits) -> set[str]:
    """Collect RHS names without expanding temporal windows or branch conditions."""
    referenced: set[str] = set()
    for expression, kind in equation._typed_expressions():
        if kind != "real":
            continue
        for node in postorder(expression, limits):
            if isinstance(node, Reference):
                referenced.add(node.name)
            elif isinstance(node, PolynomialLag):
                referenced.update(node.basis.coefficients)
    return referenced


def _parameter_names(value: tuple[str, ...], *, label: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ModelValidationError(
            f"{label} must be a nonempty tuple of parameter names"
        )
    names = select_names(value, label=label, allow_empty=False)
    for name in names:
        validate_name(name)
    return names


def _selection_groups(
    equations: tuple[Equation, ...], items: tuple[tuple[str, tuple[str, ...]], ...]
) -> dict[str, tuple[str, ...]]:
    outputs = {eq.output for eq in equations}
    result = {}
    for output, names in items:
        if not isinstance(output, str) or output not in outputs:
            raise ModelValidationError(f"unknown estimation equation: {output!r}")
        if output in result:
            raise ModelValidationError("duplicate estimation equation")
        result[output] = _parameter_names(names, label=f"estimate[{output!r}]")
    return result


def _selected_names(groups: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Collect shared coefficients once, in first-selection order."""
    return tuple(dict.fromkeys(n for names in groups.values() for n in names))


def _complete_parameters(
    parameters: tuple[Parameter, ...], names: tuple[str, ...]
) -> tuple[Parameter, ...]:
    """Append missing declarations without changing explicit order or properties."""
    declared = {p.name for p in parameters}
    return parameters + tuple(Parameter(n) for n in names if n not in declared)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Validated immutable model registry, independent of data and frontends.

    Parameters
    ----------
    variables : tuple[Variable, ...]
        Ordered endogenous and exogenous variable declarations with unique
        names.
    equations : tuple[Equation, ...]
        One Equation declaration per endogenous output, in declaration order.
    parameters : tuple[Parameter, ...], optional
        Ordered scalar parameter declarations, with optional calibrated values
        and bounds.
    restrictions : tuple[LinearRestriction, ...], optional
        Declared coefficient equalities or matrix/vector `(R, r)` defining
        `R @ beta = r`. Default is ().
    regressions : tuple[RegressionSpec, ...], optional
        Regression declarations selecting estimated coefficients, instruments,
        errors and samples. Default is ().
    path_constraints : tuple[PathConstraint, ...], optional
        Feasibility conditions carried by the model for explicit policy
        analysis. Default is ().
    name : str, optional
        Unique case-sensitive identifier. Default is 'model'.
    limits : ExpressionLimits, optional
        Finite parsing and expression-expansion budgets. Default is
        ExpressionLimits().
    default_estimate : tuple, optional
        Ordered pairs of equation name and coefficient tuple. These declare
        missing parameters and select equations and coefficients for fitting.
        Mutually exclusive with regressions. Default is empty.

    """

    variables: tuple[Variable, ...]
    equations: tuple[Equation, ...]
    parameters: tuple[Parameter, ...] = ()
    restrictions: tuple[LinearRestriction, ...] = ()
    regressions: tuple[RegressionSpec, ...] = ()
    path_constraints: tuple[PathConstraint, ...] = ()
    name: str = "model"
    limits: ExpressionLimits = ExpressionLimits()
    default_estimate: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        families = {
            "variables": Variable,
            "equations": Equation,
            "parameters": Parameter,
            "restrictions": LinearRestriction,
            "regressions": RegressionSpec,
            "path_constraints": PathConstraint,
        }
        for field, cls in families.items():
            values = tuple(getattr(self, field))
            if any(not isinstance(v, cls) for v in values):
                raise ModelValidationError(f"{field} contains an invalid domain object")
            object.__setattr__(self, field, values)
        if (
            not isinstance(self.name, str)
            or not self.name
            or not isinstance(self.limits, ExpressionLimits)
        ):
            raise ModelValidationError("invalid model name or limits")
        groups = {}
        if self.default_estimate:
            if self.regressions:
                raise ModelValidationError(
                    "estimate and regressions are mutually exclusive"
                )
            try:
                groups = _selection_groups(self.equations, self.default_estimate)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(f"invalid default estimate: {exc}") from exc
            object.__setattr__(self, "default_estimate", tuple(groups.items()))
            object.__setattr__(
                self,
                "parameters",
                _complete_parameters(self.parameters, _selected_names(groups)),
            )
        elif self.default_estimate != ():
            raise ModelValidationError("invalid default estimate")
        all_names = [v.name for v in self.variables] + [p.name for p in self.parameters]
        if len(set(all_names)) != len(all_names):
            raise ModelValidationError("variable/parameter names collide")
        endo = {v.name for v in self.variables if v.role == "endo"}
        by_output = {e.output: e for e in self.equations}
        if (
            not endo
            or len(by_output) != len(self.equations)
            or by_output.keys() != endo
        ):
            raise ModelValidationError(
                "each endogenous variable requires exactly one equation group"
            )
        symbols: dict[str, Kind] = {name: "real" for name in all_names}
        parameter_names = {p.name for p in self.parameters}
        expanded = 0
        for equation in self.equations:
            if (
                equation.observation_transform.temporal
                and equation.observation_transform.periods > self.limits.offset
            ):
                raise ResourceLimitError(
                    "observation transformation lag exceeds model limit"
                )
            for expression, expected in equation._typed_expressions():
                info = inspect_expression(expression, symbols, limits=self.limits)
                if info.kind != expected:
                    raise ModelValidationError(
                        "branch conditions must be boolean"
                        if expected == "bool"
                        else "equation expressions must be real"
                    )
                expanded += info.expanded_nodes
                if expanded > self.limits.expanded_nodes:
                    raise ResourceLimitError(
                        "model expanded-expression budget exceeded"
                    )
                for node in postorder(expression, self.limits):
                    if (
                        isinstance(node, PolynomialLag)
                        and not set(node.basis.coefficients) <= parameter_names
                    ):
                        raise ModelValidationError(
                            "polynomial coefficients must be declared parameters"
                        )
            if equation.output in groups:
                missing = set(groups[equation.output]) - _coefficient_references(
                    equation, self.limits
                )
                if missing:
                    raise ModelValidationError(
                        f"estimated parameters {sorted(missing)} absent from equation {equation.output!r}"
                    )
        names = [r.name for r in self.restrictions]
        if len(set(names)) != len(names):
            raise ModelValidationError("restriction names must be unique")
        for restriction in self.restrictions:
            if not set(restriction.coefficients) <= parameter_names:
                raise ModelValidationError(
                    "restriction refers to an undeclared parameter"
                )
        constraints = [c.name for c in self.path_constraints]
        if len(set(constraints)) != len(constraints):
            raise ModelValidationError("path constraint names must be unique")
        for constraint in self.path_constraints:
            info = inspect_expression(
                constraint.expression, symbols, limits=self.limits
            )
            expanded += info.expanded_nodes
            if info.kind != ("bool" if constraint.relation == "predicate" else "real"):
                raise ModelValidationError(
                    "constraint expression type disagrees with its relation"
                )
        if len({r.equation for r in self.regressions}) != len(self.regressions):
            raise ModelValidationError("only one regression specification per equation")
        for regression in self.regressions:
            if (
                regression.equation not in endo
                or not set(regression.estimate) <= parameter_names
            ):
                raise ModelValidationError(
                    "regression equation/parameters are undeclared"
                )
            if not set(regression.restrictions) <= set(names):
                raise ModelValidationError(
                    "regression refers to an unknown restriction"
                )
            equation = by_output[regression.equation]
            estimated = set(regression.estimate)
            if equation.branches and regression.conditional_sample is None:
                raise ModelValidationError(
                    "conditional regression needs an explicit observed sample mask"
                )
            for expression, kind in equation._typed_expressions():
                if kind == "real" and not is_affine(expression, estimated):
                    raise ModelValidationError(
                        "regression must be affine in estimated parameters"
                    )
            conditions = tuple(b.when for b in equation.branches)
            if regression.conditional_sample is not None:
                mask = regression.conditional_sample
                info = inspect_expression(mask, symbols, limits=self.limits)
                expanded += info.expanded_nodes
                if info.kind != "bool":
                    raise ModelValidationError(
                        "regression sample condition must be boolean"
                    )
                conditions += (mask,)
            for condition in conditions:
                if estimated.intersection(temporal_references(condition)):
                    raise ModelValidationError(
                        "regression conditions cannot depend on estimated parameters"
                    )
            for instrument in regression.instruments:
                info = inspect_expression(instrument, symbols, limits=self.limits)
                expanded += info.expanded_nodes
                if info.kind != "real" or estimated.intersection(
                    temporal_references(instrument)
                ):
                    raise ModelValidationError(
                        "instrument must be real and independent of estimated parameters"
                    )
        if expanded > self.limits.expanded_nodes:
            raise ResourceLimitError("model expanded-expression budget exceeded")
        self.restriction_system()

    @property
    def endogenous(self) -> tuple[str, ...]:
        """Return all endogenous names without evaluating branch conditions."""
        return tuple(v.name for v in self.variables if v.role == "endo")

    def equation(self, output: str) -> Equation:
        """Look up the equation defining an endogenous variable.

        Parameters
        ----------
        output : str
            Endogenous variable whose equation or response is requested.

        Returns
        -------
        Equation
            Equation with the requested endogenous output.
        """
        for equation in self.equations:
            if equation.output == output:
                return equation
        raise KeyError(output)

    def restriction_system(self) -> RestrictionSystem:
        """Expose all equality rows and reject numerically inconsistent targets.

        Returns
        -------
        RestrictionSystem
            Coefficient equality matrix, targets and numerical rank diagnostics.
        """
        names = tuple(p.name for p in self.parameters)
        rows = tuple(
            tuple(r.coefficients.get(name, 0.0) for name in names)
            for r in self.restrictions
        )
        targets = tuple(r.equals for r in self.restrictions)
        if not rows:
            return RestrictionSystem(names, rows, targets, 0)
        if len(rows) * max(1, len(names)) > self.limits.expanded_nodes:
            raise ResourceLimitError("restriction matrix budget exceeded")
        matrix = np.asarray(rows, dtype=float).reshape(len(rows), len(names))
        scales = np.max(np.abs(matrix), axis=1) if names else np.zeros(len(rows))
        if any(
            scale == 0 and target != 0
            for scale, target in zip(scales, targets, strict=True)
        ):
            raise ModelValidationError("linear parameter restrictions are inconsistent")
        if not names:
            return RestrictionSystem(names, rows, targets, 0)
        scales = np.where(scales == 0, 1.0, scales)
        with np.errstate(all="ignore"):
            scaled, rhs = matrix / scales[:, None], np.asarray(targets) / scales
        if not np.all(np.isfinite(rhs)):
            raise ModelValidationError("restriction scaling exceeds finite precision")
        rtol = max(scaled.shape) * np.finfo(float).eps
        try:
            solution, _, rank, _ = np.linalg.lstsq(scaled, rhs, rcond=rtol)
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "restriction rank could not be determined"
            ) from exc
        residual = np.linalg.norm(scaled @ solution - rhs, ord=np.inf)
        tolerance = (
            10
            * rtol
            * max(float(np.linalg.norm(rhs, ord=np.inf)), np.finfo(float).tiny)
        )
        if not np.isfinite(residual) or residual > tolerance:
            raise ModelValidationError("linear parameter restrictions are inconsistent")
        return RestrictionSystem(names, rows, targets, int(rank))
