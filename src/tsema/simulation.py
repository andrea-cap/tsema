"""Prepare and solve econometric models over an explicit time horizon.

Newton, Gauss-Seidel and trust-region methods evaluate the same original
equation residuals. Results contain labelled trajectories, convergence status,
regimes and numerical diagnostics; boundary data and failure policies are
explicit."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.sparse import csc_matrix

from ._array_evaluation import _ArrayCache
from ._jacobian import _jacobian, _JacobianLookup, _JacobianPattern
from ._name_selection import select_names
from ._scalar_evaluation import _plans, _Scalar
from ._simulation_evaluation import _row, _system, _Workspace
from .analysis import DependencyAnalysis, analyze_model
from .dataset import Dataset
from .errors import (
    ConvergenceError,
    DomainError,
    MissingObservation,
    ModelValidationError,
    TsemaError,
)
from .evaluation import Value, _read
from .expressions import Reference, children, postorder
from .linear_solvers import _sparse_ordering, factorize, select_backend
from .model import Equation, ModelSpec, Variable
from .numerics import (
    FloatArray,
    _valid_tolerance,
    finite_array,
    frozen_array,
    stationary_ar,
)
from .series import Series
from .time import Period, PeriodIndex


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Convergence and allocation policy in declared equation/variable units.

    Parameters
    ----------
    method : str, optional
        Root method: "newton", "gauss_seidel" or "trust_region" (dogleg).
        Default is 'newton'.
    linear_solver : str, optional
        Linear backend: "auto", "dense" or "sparse". Default is 'auto'.
    residual_atol : float, optional
        Absolute tolerance on original equation residuals, in equation units.
        Default is 1e-09.
    residual_rtol : float, optional
        Relative tolerance applied to each declared equation scale. Default is
        1e-08.
    step_atol : float, optional
        Absolute solution-step tolerance in variable units. Default is 1e-10.
    step_rtol : float, optional
        Relative solution-step tolerance against max(variable scale, absolute
        state). Default is 1e-08.
    max_iterations : int, optional
        Maximum accepted outer iterations; exhaustion does not count as
        convergence. Default is 500.
    relaxation : float, optional
        Gauss-Seidel update weight; one takes the full sequential update.
        Default is 1.0.
    equation_scales : Mapping[str, float], optional
        Positive residual scales keyed by output. Unspecified equations use
        scale one.
    variable_scales : Mapping[str, float], optional
        Positive state scales keyed by variable; omitted entries use
        Variable.scale.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.
    trust_radius : float, optional
        Initial trust radius in variable-scale units. Default is 1.0.
    trust_radius_max : float, optional
        Maximum permitted trust radius. Default is 1000.0.
    trust_acceptance : float, optional
        Minimum actual-to-predicted decrease ratio for a trust-region trial.
        Default is 0.1.
    trust_max_trials : int, optional
        Maximum rejected trust-region trials per outer iteration. Default is
        26.
    jacobian : str, optional
        State derivative policy: "finite_difference", "analytic" or "hybrid".
        Default is 'finite_difference'.
    derivative_boundary_atol : float, optional
        Absolute exclusion margin around elementary-function and switching
        boundaries; zero checks exact boundaries. Default is 0.0.
    input_derivatives : str, optional
        Fixed-state input partials: "finite_difference" or "analytic". Default
        is 'finite_difference'.
    sparse_ordering : str, optional
        Sparse LU column ordering: "colamd", "natural", "minimum_degree_ata" or
        "minimum_degree_at_plus_a". Default is 'colamd'.

    Notes
    -----
    Nonlinear methods are newton, gauss_seidel and trust_region (dogleg).
    Trust radii use variable-scale units; trust_max_trials bounds rejected
    trials per iteration. All methods retain original-residual acceptance.
    Linear backends are auto,
    dense and sparse; auto chooses a small dense system only within its buffer
    budget. The memory budget covers solver storage rather than process RSS.

    jacobian selects finite_difference (default), analytic chain rules, or
    hybrid root steps with numerical differences on nonsmooth rows only.
    Analytic linearizations require ordinary derivatives even when root steps
    use hybrid. derivative_boundary_atol is an absolute exclusion margin in
    elementary-argument/comparison units; zero detects exact boundaries.
    It neither regularizes a kink nor changes residual acceptance tolerances.
    sparse_ordering chooses colamd (default), natural, minimum_degree_ata, or
    minimum_degree_at_plus_a column orderings for sparse LU. These reorder the
    same equations; they do not impose numerical symmetry or regularization.
    input_derivatives selects finite_difference (default) or analytic fixed-state
    partials for controls and parameters in implicit response/target services.
    Ordinary analytic linearizations require interior unconstrained states;
    fixed/fallback identity rows do not impose an ordinary-response boundary.
    """

    method: str = "newton"
    linear_solver: str = "auto"
    residual_atol: float = 1e-9
    residual_rtol: float = 1e-8
    step_atol: float = 1e-10
    step_rtol: float = 1e-8
    max_iterations: int = 500
    relaxation: float = 1.0
    equation_scales: Mapping[str, float] = field(default_factory=dict)
    variable_scales: Mapping[str, float] = field(default_factory=dict)
    memory_budget_bytes: int = 256 * 1024 * 1024
    trust_radius: float = 1.0
    trust_radius_max: float = 1000.0
    trust_acceptance: float = 0.1
    trust_max_trials: int = 26
    jacobian: str = "finite_difference"
    derivative_boundary_atol: float = 0.0
    input_derivatives: str = "finite_difference"
    sparse_ordering: str = "colamd"

    def __post_init__(self) -> None:
        _sparse_ordering(self.sparse_ordering)
        if not isinstance(self.jacobian, str) or self.jacobian not in {
            "finite_difference",
            "analytic",
            "hybrid",
        }:
            raise ModelValidationError(
                "jacobian must be finite_difference, analytic or hybrid"
            )
        if not isinstance(
            self.input_derivatives, str
        ) or self.input_derivatives not in {"finite_difference", "analytic"}:
            raise ModelValidationError(
                "input_derivatives must be finite_difference or analytic"
            )
        if not _valid_tolerance(self.derivative_boundary_atol):
            raise ModelValidationError(
                "derivative_boundary_atol must be finite and nonnegative"
            )
        if (
            not isinstance(self.method, str)
            or not isinstance(self.linear_solver, str)
            or self.method
            not in {
                "newton",
                "gauss_seidel",
                "trust_region",
            }
            or self.linear_solver
            not in {
                "dense",
                "sparse",
                "auto",
            }
        ):
            raise ModelValidationError("unsupported solver method/backend")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ModelValidationError("max_iterations must be positive")
        if (
            any(
                not _valid_tolerance(v, positive=True)
                for v in (
                    self.trust_radius,
                    self.trust_radius_max,
                    self.trust_acceptance,
                )
            )
            or not 0 < self.trust_radius <= self.trust_radius_max
            or not 0 < self.trust_acceptance < 0.25
            or type(self.trust_max_trials) is not int
            or self.trust_max_trials < 1
        ):
            raise ModelValidationError(
                "invalid trust-region radii, acceptance or trial budget"
            )
        for name in ("residual_atol", "residual_rtol", "step_atol", "step_rtol"):
            if not _valid_tolerance(getattr(self, name), positive=True):
                raise ModelValidationError(
                    "solver tolerances must be finite and positive"
                )
        if not _valid_tolerance(self.relaxation, positive=True) or self.relaxation > 1:
            raise ModelValidationError("relaxation must lie in (0,1]")
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes < 1:
            raise ModelValidationError("memory budget must be a positive integer")
        for name in ("equation_scales", "variable_scales"):
            mapping = dict(getattr(self, name))
            if any(not _valid_tolerance(v, positive=True) for v in mapping.values()):
                raise ModelValidationError("all scales must be finite and positive")
            object.__setattr__(self, name, MappingProxyType(mapping))


@dataclass(frozen=True, slots=True)
class ErrorState:
    """AR disturbance history with an explicit positive root safety margin.

    Parameters
    ----------
    coefficients : tuple[float, ...]
        AR coefficients ordered by lags one through p; their polynomial must be
        stationary.
    disturbances : Series
        Observed structural error history in equation units, distinct from
        future innovations.
    stationarity_margin : float, optional
        Required excess of every AR polynomial root modulus over one. Default
        is 1e-06.
    """

    coefficients: tuple[float, ...]
    disturbances: Series
    stationarity_margin: float = 1e-6

    def __post_init__(self) -> None:
        phi = finite_array(self.coefficients, ndim=1)
        if (
            isinstance(self.stationarity_margin, bool)
            or not isinstance(self.stationarity_margin, (int, float))
            or not math.isfinite(self.stationarity_margin)
            or self.stationarity_margin <= 0
        ):
            raise ModelValidationError(
                "stationarity_margin must be finite and positive"
            )
        if not isinstance(self.disturbances, Series):
            raise ModelValidationError("disturbances must be a Series")
        if not stationary_ar(phi, self.stationarity_margin):
            raise ModelValidationError("AR disturbance state must be stationary")
        object.__setattr__(self, "coefficients", tuple(map(float, phi)))

    def at(self, period: object) -> float:
        """Read a required disturbance, rejecting missing history before solving.

        Parameters
        ----------
        period : object
            Explicit calendar period to read or evaluate.

        Returns
        -------
        float
            Value at the exact requested calendar period.
        """
        value = self.disturbances.at(period)
        if not math.isfinite(value):
            raise MissingObservation(f"missing disturbance history at {period}")
        return value

    @classmethod
    def from_observations(
        cls,
        model: ModelSpec,
        data: Mapping[str, Value],
        *,
        output: str,
        index: PeriodIndex,
        coefficients: tuple[float, ...],
        parameters: Mapping[str, float] | None = None,
        adjustments: Mapping[str, Value] | None = None,
        stationarity_margin: float = 1e-6,
    ) -> ErrorState:
        """Compute structural disturbances from explicitly observed historical paths.

        Parameters
        ----------
        model : ModelSpec
            Canonical model declarations, independent of observed data.
        data : Mapping[str, Value]
            Observed series or scalar inputs keyed by declared variable name.
        output : str
            Endogenous variable whose equation or response is requested.
        index : PeriodIndex
            Explicit labelled time support. It determines both calendar and
            observation order.
        coefficients : tuple[float, ...]
            AR coefficients ordered by lags one through p.
        parameters : Mapping[str, float] | None, optional
            Scalar parameter values keyed by declared name. Values override calibrated
            model values; other calibrated values are retained. Default is None.
        adjustments : Mapping[str, Value] | None, optional
            Additive deterministic terms in equation units, keyed by output.
            Omitted outputs have zero adjustment. Default is None.
        stationarity_margin : float, optional
            Required excess of every AR polynomial root modulus over one. Default
            is 1e-06.

        Returns
        -------
        ErrorState
            Stationary AR state with structural disturbances computed from the
            supplied observed path.

        Notes
        -----
        This conditions a forecast on newer observations without refitting
        coefficients or treating innovations as structural disturbances.
        Returns psi(y)-f-a using the same preparation/residual services as
        simulation. Supplied adjustment paths must cover the requested history;
        missing values are not filled. Omitting an output's adjustment means
        zero for that output. The root margin uses the same units as ErrorSpec.
        """
        historical = prepare(
            model, data, index=index, parameters=parameters, adjustments=adjustments
        )
        residuals = evaluate_residuals(historical, data, outputs=(output,))
        return cls(coefficients, residuals[output], stationarity_margin)


@dataclass(frozen=True, slots=True)
class _Structure:
    """Immutable analysis reused only for the identical model, horizon and mode."""

    model: ModelSpec
    index: PeriodIndex
    mode: str
    analysis: DependencyAnalysis
    equations: Mapping[str, Equation]
    variables: Mapping[str, Variable]
    positions: Mapping[str, int]
    periods: Mapping[Period, int]
    jacobian: _JacobianPattern
    independent: frozenset[int]
    state_dependencies: Mapping[int | str, frozenset[str]]
    scalar_plans: Mapping[int, _Scalar]


def _validate_exogenized(
    model: ModelSpec, index: PeriodIndex, paths: Mapping[str, Series]
) -> None:
    """Share fixed-path name, representation and calendar contracts with coverage."""
    if set(paths) - set(model.endogenous):
        raise ModelValidationError("fixed paths need endogenous names")
    if any(not isinstance(path, Series) for path in paths.values()):
        raise ModelValidationError(
            "fixed paths must be explicitly period-indexed Series"
        )
    if any(path.calendar != index.calendar for path in paths.values()):
        raise ModelValidationError("simulation inputs require a common calendar")


def _validate_simulation_structure(
    model: ModelSpec,
    index: PeriodIndex,
    *,
    data: Mapping[str, Value],
    parameters: Mapping[str, float],
    adjustments: Mapping[str, Value],
    exogenized: Mapping[str, Series],
    error_state: Mapping[str, ErrorState],
    innovations: Mapping[str, Value],
) -> None:
    """Validate supplied names, parameter constraints and calendars without a solve.

    Missing parameters and observation coverage remain the caller's concern:
    coverage reports them, while preparation requires complete parameter values.
    Supplied mappings are checked even when an equation is replaced by a path.
    """
    declared = {p.name for p in model.parameters}
    unknown = set(parameters) - declared
    if unknown:
        raise ModelValidationError(f"unknown parameters: {sorted(unknown)}")
    for parameter in model.parameters:
        if parameter.name not in parameters:
            continue
        parameter_value = parameters[parameter.name]
        if (
            isinstance(parameter_value, bool)
            or not isinstance(parameter_value, Real)
            or not math.isfinite(parameter_value)
            or (
                parameter.bounds is not None
                and not parameter.bounds[0] <= parameter_value <= parameter.bounds[1]
            )
        ):
            raise DomainError(
                f"simulation parameter {parameter.name!r} violates its finite domain/bounds"
            )
    for restriction in model.restrictions:
        if not set(restriction.coefficients) <= set(parameters):
            continue
        lhs = sum(
            weight * parameters[name]
            for name, weight in restriction.coefficients.items()
        )
        if not math.isclose(lhs, restriction.equals, abs_tol=1e-10, rel_tol=1e-9):
            raise ModelValidationError(
                "supplied parameters violate coefficient equalities"
            )
    _validate_exogenized(model, index, exogenized)
    if (set(adjustments) | set(error_state) | set(innovations)) - set(model.endogenous):
        raise ModelValidationError(
            "adjustments/fixed paths/error states need endogenous names"
        )
    if set(data) & declared:
        raise ModelValidationError("parameters are not observation data")
    for state in error_state.values():
        if (
            not isinstance(state, ErrorState)
            or state.disturbances.calendar != index.calendar
        ):
            raise ModelValidationError(
                "AR states require ErrorState on the simulation calendar"
            )
    for mapping in (data, adjustments, innovations):
        for value in mapping.values():
            if isinstance(value, Series):
                if value.calendar != index.calendar:
                    raise ModelValidationError(
                        "simulation inputs require a common calendar"
                    )
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ModelValidationError(
                    "simulation inputs must be finite real scalars or Series"
                )


@dataclass(frozen=True, slots=True)
class PreparedProblem:
    """Immutable problem definition; all numerical workspaces are run-local.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    parameters : Mapping[str, float]
        Scalar parameter values keyed by declared name.
    mode : str, optional
        Simulation information mode: "dynamic", "static" or "forecast". Default
        is 'dynamic'.
    adjustments : Mapping[str, Value], optional
        Additive deterministic terms in equation units, keyed by output.
        Omitted outputs have zero adjustment.
    exogenized : Mapping[str, Series], optional
        Imposed endogenous paths. Partial paths fix only the periods they
        cover.
    error_state : Mapping[str, ErrorState], optional
        Structural AR error histories keyed by endogenous output. Omitted
        histories imply zero disturbances.
    innovations : Mapping[str, Value], optional
        Future innovations in the AR error recurrence, in equation units.
    error_policy : str, optional
        Use "propagate" for conditioned AR disturbances or "observed" for
        observed errors. Default is 'propagate'.
    """

    model: ModelSpec
    data: Mapping[str, Value]
    index: PeriodIndex
    parameters: Mapping[str, float]
    mode: str = "dynamic"
    adjustments: Mapping[str, Value] = field(default_factory=dict)
    exogenized: Mapping[str, Series] = field(default_factory=dict)
    error_state: Mapping[str, ErrorState] = field(default_factory=dict)
    innovations: Mapping[str, Value] = field(default_factory=dict)
    error_policy: str = "propagate"
    _structure: _Structure | None = field(default=None, repr=False, compare=False)
    _equations: Mapping[str, Equation] = field(init=False, repr=False, compare=False)
    _variables: Mapping[str, Variable] = field(init=False, repr=False, compare=False)
    _analysis: DependencyAnalysis = field(init=False, repr=False, compare=False)
    _ar_contributions: Mapping[str, Series] = field(
        init=False, repr=False, compare=False
    )

    _positions: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _period_positions: Mapping[Period, int] = field(
        init=False, repr=False, compare=False
    )
    _observations: Mapping[str, tuple[int, FloatArray] | float] = field(
        init=False, repr=False, compare=False
    )
    _jacobian_pattern: _JacobianPattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in {"static", "dynamic", "forecast"} or self.index.length < 1:
            raise ModelValidationError("invalid mode or empty simulation horizon")
        if self.error_policy not in {"propagate", "observed"}:
            raise ModelValidationError("error_policy must be propagate or observed")
        cached = self._structure
        reuse = (
            cached is not None
            and cached.model is self.model
            and cached.index == self.index
            and cached.mode == self.mode
        )
        analysis = (
            cached.analysis
            if cached is not None and reuse
            else analyze_model(self.model)
        )
        object.__setattr__(self, "_analysis", analysis)
        object.__setattr__(
            self,
            "_equations",
            cached.equations
            if cached is not None and reuse
            else MappingProxyType({e.output: e for e in self.model.equations}),
        )
        object.__setattr__(
            self,
            "_variables",
            cached.variables
            if cached is not None and reuse
            else MappingProxyType({v.name: v for v in self.model.variables}),
        )
        if self.mode == "static" and analysis.max_lead:
            raise ModelValidationError("static simulation does not accept leads")
        _validate_simulation_structure(
            self.model,
            self.index,
            data=self.data,
            parameters=self.parameters,
            adjustments=self.adjustments,
            exogenized=self.exogenized,
            error_state=self.error_state,
            innovations=self.innovations,
        )
        endogenous = set(self.model.endogenous)
        declared = {p.name for p in self.model.parameters}
        if set(self.parameters) != declared:
            raise ModelValidationError(
                "provide every declared scalar parameter explicitly or calibrate it; "
                f"missing values: {sorted(declared - set(self.parameters))}; "
                f"unknown parameters: {sorted(set(self.parameters) - declared)}"
            )
        for name in (
            "data",
            "parameters",
            "adjustments",
            "exogenized",
            "error_state",
            "innovations",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        contributions = {}
        for name in set(self.error_state) | set(self.innovations):
            state = self.error_state.get(name)
            history = {}
            if state is not None and self.error_policy == "propagate":
                history = {
                    self.index.first.ordinal - j: state.at(self.index.first.shift(-j))
                    for j in range(1, len(state.coefficients) + 1)
                }
            values = []
            for period in self.index:
                value = (
                    float(_read(name, self.innovations, period))
                    if name in self.innovations
                    else 0.0
                )
                if state is not None:
                    value += sum(
                        phi
                        * (
                            history[period.ordinal - j]
                            if self.error_policy == "propagate"
                            else state.at(period.shift(-j))
                        )
                        for j, phi in enumerate(state.coefficients, 1)
                    )
                values.append(value)
                history[period.ordinal] = value
            contributions[name] = Series(values, index=self.index)
        object.__setattr__(self, "_ar_contributions", MappingProxyType(contributions))
        if cached is not None and reuse:
            positions = cached.positions
            period_positions = cached.periods
        else:
            positions = MappingProxyType(
                {name: j for j, name in enumerate(self.model.endogenous)}
            )
            period_positions = MappingProxyType(
                {period: j for j, period in enumerate(self.index)}
            )
        object.__setattr__(self, "_positions", positions)
        object.__setattr__(self, "_period_positions", period_positions)
        object.__setattr__(
            self,
            "_observations",
            MappingProxyType(
                {
                    name: (value.index.first.ordinal, value.values)
                    if isinstance(value, Series)
                    else float(value)
                    for name, value in self.data.items()
                }
            ),
        )
        if cached is not None and reuse:
            object.__setattr__(self, "_jacobian_pattern", cached.jacobian)
        else:
            width = len(positions)
            rows: list[set[int]] = [set() for _ in range(width * len(self.index))]
            for t in range(len(self.index)):
                for name, j in positions.items():
                    row = t * width + j
                    rows[row].add(row)
                    for source, offsets in analysis.temporal[name].items():
                        if source not in positions:
                            continue
                        for offset in offsets:
                            if self.mode == "static" and offset < 0:
                                continue
                            column_period = t + offset
                            if 0 <= column_period < len(self.index):
                                rows[column_period * width + positions[source]].add(row)
            object.__setattr__(
                self,
                "_jacobian_pattern",
                _JacobianPattern.build(tuple(tuple(sorted(r)) for r in rows)),
            )
        if cached is not None and reuse:
            independent = cached.independent
            dependencies = cached.state_dependencies
        else:
            state_dependencies: dict[int | str, frozenset[str]] = {}
            all_states = frozenset(endogenous)
            for equation in self.model.equations:
                for expression in equation.expressions():
                    for node in postorder(expression, self.model.limits):
                        child_sources = [
                            state_dependencies[id(child)] for child in children(node)
                        ]
                        if isinstance(node, Reference) and node.name in endogenous:
                            sources = frozenset((node.name,))
                        elif any(source is all_states for source in child_sources):
                            sources = all_states
                        else:
                            sources = frozenset().union(*child_sources)
                            # Bound dependency metadata even for long, wide sums.
                            # A conservative shared set disables probe reuse when
                            # the precise set would exceed this cache-only limit.
                            if len(sources) > 64:
                                sources = all_states
                        state_dependencies[id(node)] = sources
                        if isinstance(node, Reference):
                            state_dependencies[node.name] = sources
            dependencies = MappingProxyType(state_dependencies)
            independent = frozenset(
                key
                for key, sources in dependencies.items()
                if isinstance(key, int) and not sources
            )
        object.__setattr__(
            self,
            "_structure",
            _Structure(
                self.model,
                self.index,
                self.mode,
                analysis,
                self._equations,
                self._variables,
                self._positions,
                self._period_positions,
                self._jacobian_pattern,
                independent,
                dependencies,
                cached.scalar_plans
                if cached is not None and reuse
                else _plans(
                    expression
                    for equation in self.model.equations
                    for expression in equation.expressions()
                ),
            ),
        )


def prepare(
    model: ModelSpec,
    data: Mapping[str, Value],
    *,
    index: PeriodIndex,
    parameters: Mapping[str, float] | None = None,
    mode: str = "dynamic",
    adjustments: Mapping[str, Value] | None = None,
    exogenized: Mapping[str, Series] | None = None,
    error_state: Mapping[str, ErrorState] | None = None,
    innovations: Mapping[str, Value] | None = None,
    error_policy: str = "propagate",
) -> PreparedProblem:
    """Bind explicit data and horizon without attaching state to the model.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.
    data : Mapping[str, Value]
        Observed series or scalar inputs keyed by declared variable name.
    index : PeriodIndex
        Explicit labelled time support. It determines both calendar and
        observation order.
    parameters : Mapping[str, float] | None, optional
        Scalar parameter values keyed by declared name. Values override calibrated
        model values; other calibrated values are retained. Default is None.
    mode : str, optional
        Information mode: "dynamic" uses solved in-horizon lags; "static" uses
        observed lags; "forecast" propagates conditioned disturbances. Default
        is 'dynamic'.
    adjustments : Mapping[str, Value] | None, optional
        Additive deterministic terms in equation units, keyed by output.
        Omitted outputs have zero adjustment. Default is None.
    exogenized : Mapping[str, Series] | None, optional
        Imposed endogenous paths. Partial paths fix only the periods they
        cover. Default is None.
    error_state : Mapping[str, ErrorState] | None, optional
        Structural AR error histories keyed by endogenous output. Omitted
        histories imply zero disturbances. Default is None.
    innovations : Mapping[str, Value] | None, optional
        Future innovations in the AR error recurrence, in equation units.
        Default is None.
    error_policy : str, optional
        Use "propagate" for conditioned AR disturbances or "observed" for
        observed errors. Default is 'propagate'.

    Returns
    -------
    PreparedProblem
        Immutable problem ready for an explicit solve; no equations have been
        solved.

    Notes
    -----
    Fixed paths may cover selected periods only; outside their support the
    original defining equation remains active. Outside-horizon lag/lead values always come
    from supplied data. Future observed endogenous values are initial guesses.
    mode chooses observed or solved endogenous lags; error_policy independently
    chooses propagated or observed AR disturbances. Parameters and error states
    must be supplied explicitly when not calibrated in the declaration.
    """
    calibrated = {p.name: p.value for p in model.parameters if p.value is not None}
    return PreparedProblem(
        model,
        data,
        index,
        {**calibrated, **(parameters or {})},
        mode,
        adjustments or {},
        exogenized or {},
        error_state or {},
        innovations or {},
        error_policy=error_policy,
    )


class _InitialGuesses:
    """Keep independent guesses or explicitly reuse the last accepted solution."""

    def __init__(self, initial: Mapping[str, Value] | None, warm_start: bool):
        if type(warm_start) is not bool:
            raise ModelValidationError("warm_start must be boolean")
        self.guess: Mapping[str, Value] | None = (
            None if initial is None else MappingProxyType(dict(initial))
        )
        self.warm_start = warm_start

    def accept(self, result: SolveResult) -> None:
        if self.warm_start and result.success:
            self.guess = result.trajectory


def _initial(
    problem: PreparedProblem, initial: Mapping[str, Value] | None
) -> FloatArray:
    """Use explicit guesses, then observed guesses, otherwise neutral finite zeros."""
    if initial and set(initial) - set(problem.model.endogenous):
        raise ModelValidationError("initial guesses must name endogenous variables")
    values = {**problem.data, **(initial or {})}
    point = []
    guesses: dict[tuple[str, int], float] = {}
    for period in problem._period_positions:
        for name in problem.model.endogenous:
            variable = problem._variables[name]
            transform = problem._equations[name].observation_transform
            fallback = (
                sum(variable.domain) / 2
                if variable.domain
                else 1.0
                if transform.kind in {"log", "log_difference", "percent_change"}
                else 0.0
            )
            if transform.temporal:
                previous = (name, period.ordinal - transform.periods)
                if problem.mode != "static" and previous in guesses:
                    fallback = guesses[previous]
                else:
                    try:
                        fallback = float(
                            _read(name, values, period, -transform.periods)
                        )
                    except ValueError:
                        pass
            if name in values:
                try:
                    value = float(_read(name, values, period))
                except ValueError:
                    if initial and name in initial:
                        raise
                    value = fallback
            else:
                value = fallback
            guesses[name, period.ordinal] = value
            point.append(value)
    return np.asarray(point)


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Labelled path and numerical diagnostics, never a silently accepted failure.

    Attributes
    ----------
    trajectory : Dataset
        Endogenous paths keyed by variable name, evaluated on the prepared horizon.
    residuals : ndarray
        Original equation residuals or structural regression residuals on the
        reported support.
    regimes : tuple[int, ...]
        Active equation-branch indices in period-major equation order.
    success : bool
        Whether all acceptance conditions for the requested operation were met.
    iterations : int
        Number of accepted numerical iterations.
    message : str
        Human-readable numerical outcome or failure reason.
    history : tuple[float, ...]
        Explicit preceding observations or recorded iteration values, as
        described in Notes.
    diagnostics : Mapping[str, int]
        Labelled fit or solve diagnostics, including the applicable numerical
        and statistical conventions.
    solver : SolverOptions
        Root-solver settings actually used for this calculation.
    parameters : Mapping[str, float]
        Effective scalar parameter values used for this solution.
    mode : str
        Simulation information mode: "dynamic", "static" or "forecast".
    """

    trajectory: Dataset
    residuals: FloatArray
    regimes: tuple[int, ...]
    success: bool
    iterations: int
    message: str
    history: tuple[float, ...]
    diagnostics: Mapping[str, int]
    solver: SolverOptions
    parameters: Mapping[str, float]
    mode: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "residuals", frozen_array(self.residuals))
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


class _ResidualOperator:
    """Run-local boundary shared by root strategies; original writers stay unique."""

    def __init__(
        self,
        problem: PreparedProblem,
        solver: SolverOptions,
        counts: dict[str, int],
        scales: FloatArray,
    ) -> None:
        self.problem, self.solver, self.counts, self.scales = (
            problem,
            solver,
            counts,
            scales,
        )
        assert problem._structure is not None
        self.cache = _ArrayCache(
            problem._structure.independent,
            len(problem.index),
            min(8 * 1024**2, solver.memory_budget_bytes // 16),
        )
        self.lookup = (
            None
            if solver.jacobian == "finite_difference"
            else _JacobianLookup(
                problem, min(8 * 1024**2, solver.memory_budget_bytes // 16)
            )
        )
        self.backend = select_backend(
            len(scales),
            backend=solver.linear_solver,
            memory_budget_bytes=solver.memory_budget_bytes * 3 // 4
            if solver.method == "trust_region"
            else solver.memory_budget_bytes,
        )

    def evaluate(
        self, point: FloatArray
    ) -> tuple[FloatArray, tuple[int, ...], FloatArray]:
        return _system(self.problem, point, self.counts, cache=self.cache)

    def jacobian(
        self, point: FloatArray, residual: FloatArray
    ) -> FloatArray | csc_matrix:
        self.counts["jacobian_evaluations"] += 1
        return _jacobian(
            self.problem,
            point,
            residual,
            self.backend == "sparse",
            self.counts,
            self.scales,
            cache=self.cache,
            method=self.solver.jacobian,
            boundary_atol=self.solver.derivative_boundary_atol,
            memory_budget_bytes=self.solver.memory_budget_bytes,
            lookup=self.lookup,
        )


def solve(
    problem: PreparedProblem,
    *,
    solver: SolverOptions = SolverOptions(),
    initial: Mapping[str, Value] | None = None,
    failure: str = "raise",
) -> SolveResult:
    """Solve by Newton/backtracking, relaxed Gauss-Seidel or dogleg trust region.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    failure : str, optional
        Failure policy: "raise" or "return". Returned failures remain marked
        unsuccessful. Default is 'raise'.

    Returns
    -------
    SolveResult
        Accepted solution path, convergence status, active regimes and numerical
        diagnostics.

    Raises
    ------
    ConvergenceError
        If root acceptance fails with failure="raise".
    DomainError
        If required equations or trial inputs have no valid real evaluation.

    Notes
    -----
    Leads are simultaneous unknowns with explicit outside-horizon boundary data.
    Acceptance checks full residuals, scaled steps and stable unperturbed regimes.
    Sparse Newton stores only structural entries, with no variable dropping.
    Residuals and derivative probes share bounded array evaluation on longer
    horizons. Sequential updates and small horizons use the scalar evaluator.
    Structural plans are immutable; numerical caches belong to this solve.
    Numerical Jacobian probes reuse only subexpressions independent of every
    perturbed variable. State-dependent cached values are discarded after each
    Jacobian assembly; observation caches remain local to the solve.
    solver.jacobian selects numerical, analytic or explicit hybrid state
    derivatives. Hybrid fallback work is counted in diagnostics under
    nonsmooth_jacobian_rows; no ordinary derivative is asserted at a switch.
    Newton and trust region require the original residual's real domain;
    Gauss-Seidel also requires a defined inverse observation-map update.
    """
    if failure not in {"raise", "return"}:
        raise ModelValidationError("failure policy must be raise/return")
    point = _initial(problem, initial)
    counts = {
        name: 0
        for name in (
            "equation_evaluations",
            "residual_evaluations",
            "jacobian_evaluations",
            "factorizations",
        )
    }
    if (set(solver.equation_scales) | set(solver.variable_scales)) - set(
        problem.model.endogenous
    ):
        raise ModelValidationError("scales must name endogenous equations/variables")
    if (
        solver.method != "gauss_seidel"
        and solver.linear_solver == "dense"
        and (32 if solver.method == "trust_region" else 8) * len(point) ** 2
        > solver.memory_budget_bytes
    ):
        raise ModelValidationError(
            "dense Jacobian exceeds configured memory budget; select sparse or raise budget"
        )
    scales = np.tile(
        [
            solver.variable_scales.get(name, problem._variables[name].scale)
            for name in problem.model.endogenous
        ],
        problem.index.length,
    )
    equation_scales = np.tile(
        [solver.equation_scales.get(name, 1.0) for name in problem.model.endogenous],
        problem.index.length,
    )
    tolerance = solver.residual_atol + solver.residual_rtol * equation_scales
    operator = _ResidualOperator(problem, solver, counts, scales)
    radius = solver.trust_radius
    previous_regimes = None
    delta = np.zeros_like(point)
    history = []
    message, success = "iteration limit exceeded", False
    for iteration in range(solver.max_iterations + 1):
        residual, regimes, _ = operator.evaluate(point)
        norm = float(np.max(np.abs(residual) / tolerance))
        history.append(norm)
        small_step = np.all(
            np.abs(delta)
            <= solver.step_atol + solver.step_rtol * np.maximum(scales, np.abs(point))
        )
        if (
            norm <= 1
            and small_step
            and (
                not any(e.branches for e in problem.model.equations)
                or previous_regimes == regimes
            )
        ):
            success, message = True, "residual, step and regime criteria satisfied"
            break
        if iteration == solver.max_iterations:
            break
        previous_regimes = regimes
        old = point.copy()
        if norm <= 1:
            delta = np.zeros_like(point)
            continue
        if solver.method == "gauss_seidel":
            order = [
                problem.model.endogenous.index(name)
                for block in problem._analysis.blocks
                for name in block.variables
            ]
            context = _Workspace(problem, point, counts)
            periods = tuple(problem._period_positions)
            for t in range(problem.index.length):
                for j in order:
                    k = t * len(order) + j
                    target = _row(
                        problem, context, problem.model.endogenous[j], periods[t]
                    )[2]
                    point[k] += solver.relaxation * (target - point[k])
        else:
            matrix = operator.jacobian(point, residual)
            try:
                counts["factorizations"] += 1
                direction = factorize(
                    matrix,
                    backend=operator.backend,
                    sparse_ordering=solver.sparse_ordering,
                ).solve(-residual)
            except ConvergenceError as exc:
                message = f"singular root linear system: {exc}"
                break
            baseline = np.linalg.norm(residual / tolerance)
            trust = solver.method == "trust_region"
            invalid_step = False
            for reduction in range(solver.trust_max_trials if trust else 26):
                alpha = 0.5**reduction
                if trust:
                    from .root_steps import dogleg_step

                    try:
                        trial_step = dogleg_step(
                            matrix,
                            residual,
                            direction,
                            radius=radius,
                            scales=scales,
                            tolerance=tolerance,
                        )
                    except ConvergenceError as exc:
                        message, invalid_step = str(exc), True
                        break
                else:
                    trial_step = alpha * direction
                candidate = old + trial_step
                try:
                    candidate_residual = operator.evaluate(candidate)[0]
                except DomainError:
                    if trust:
                        radius *= 0.25
                    continue
                candidate_norm = np.linalg.norm(candidate_residual / tolerance)
                if trust:
                    predicted = (
                        1
                        - (
                            np.linalg.norm((residual + matrix @ trial_step) / tolerance)
                            / baseline
                        )
                        ** 2
                    )
                    ratio = (
                        (1 - (candidate_norm / baseline) ** 2) / predicted
                        if predicted > 0
                        else -np.inf
                    )
                    boundary = np.linalg.norm(trial_step / scales) >= 0.95 * radius
                    if ratio < 0.25:
                        radius *= 0.25
                    elif ratio > 0.75 and boundary:
                        radius = min(2 * radius, solver.trust_radius_max)
                    accepted = ratio > solver.trust_acceptance
                else:
                    accepted = bool(candidate_norm <= (1 - 1e-4 * alpha) * baseline)
                if accepted:
                    point = candidate
                    break
            else:
                message = (
                    "trust-region trial budget exhausted"
                    if trust
                    else "Newton backtracking did not decrease residual"
                )
                break
            if invalid_step:
                break
        delta = point - old
    residual, regimes, _ = operator.evaluate(point)
    trajectory = Dataset(
        {
            name: Series(
                point.reshape(problem.index.length, -1)[:, j], index=problem.index
            )
            for j, name in enumerate(problem.model.endogenous)
        }
    )
    result = SolveResult(
        trajectory,
        residual,
        regimes,
        success,
        iteration,
        message,
        tuple(history),
        counts,
        solver,
        problem.parameters,
        problem.mode,
    )
    if not success and failure == "raise":
        raise ConvergenceError(message)
    return result


def _trajectory_rows(
    problem: PreparedProblem,
    trajectory: Mapping[str, Value],
    outputs: str | Sequence[str] | None,
) -> tuple[tuple[str, ...], list[list[tuple[float, int, float]]]]:
    selected = (
        problem.model.endogenous
        if outputs is None
        else select_names(outputs, label="outputs", allow_empty=False)
    )
    if set(selected) - set(problem.model.endogenous):
        raise ModelValidationError("outputs must be distinct endogenous names")
    point = np.array(
        [
            float(_read(name, trajectory, period))
            for period in problem.index
            for name in problem.model.endogenous
        ]
    )
    context = _Workspace(problem, point)
    return selected, [
        [_row(problem, context, name, period, targets=False) for name in selected]
        for period in problem.index
    ]


def evaluate_residuals(
    problem: PreparedProblem,
    trajectory: Mapping[str, Value],
    *,
    outputs: str | Sequence[str] | None = None,
) -> Dataset:
    """Return equation residuals for supplied observations without solving.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    trajectory : Mapping[str, Value]
        Endogenous paths keyed by variable name, evaluated on the prepared horizon.
    outputs : str | Sequence[str] | None, optional
        Endogenous equation names to evaluate; None selects all equations. Default
        is None.

    Returns
    -------
    Dataset
        Original equation residuals in equation units on the prepared horizon.

    Notes
    -----
    outputs selects endogenous equations by name; None selects all. The result
    is a Dataset on problem.index in equation/observation-transform units,
    after the problem's existing adjustments and AR-error policy are applied.
    Only the forward observation map is needed; an undefined inverse update
    does not invalidate a finite equation residual.
    Use tracking_adjustments to construct the additional adjustments required
    to reproduce a supplied path, including its explicit fixed-value policy.
    """
    selected, rows = _trajectory_rows(problem, trajectory, outputs)
    return Dataset(
        {
            name: Series([row[j][0] for row in rows], index=problem.index)
            for j, name in enumerate(selected)
        }
    )


def tracking_adjustments(
    problem: PreparedProblem,
    trajectory: Mapping[str, Value],
    *,
    outputs: str | Sequence[str] | None = None,
    fixed: str = "raise",
) -> Dataset:
    """Additional equation-unit adjustments for an explicit supplied path.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    trajectory : Mapping[str, Value]
        Endogenous paths keyed by variable name, evaluated on the prepared horizon.
    outputs : str | Sequence[str] | None, optional
        Endogenous equation names to evaluate; None selects all equations. Default
        is None.
    fixed : str, optional
        Tracking policy for fixed/fallback coordinates: "raise" or "zero". Zero
        requires the supplied path to satisfy the fixed value. Default is
        'raise'.

    Returns
    -------
    Dataset
        Additional equation-unit terms required to reproduce the supplied path.

    Notes
    -----
    fixed='zero' permits fixed/fallback observations only when the path already
    satisfies their imposed value. A zero adjustment cannot override a fixed
    coordinate. The default rejects equations whose endogenous values may be imposed or supplied by fallback.
    """
    if fixed not in {"raise", "zero"}:
        raise ModelValidationError("fixed policy must be raise or zero")
    selected = (
        problem.model.endogenous
        if outputs is None
        else select_names(outputs, label="outputs", allow_empty=False)
    )
    if fixed == "raise" and (
        set(problem.exogenized) & set(selected)
        or any(
            problem._equations[n].fallback == "observed"
            for n in selected
            if n in problem._equations
        )
    ):
        raise ModelValidationError(
            "tracking requires active, non-fixed writer equations"
        )
    selected, rows = _trajectory_rows(problem, trajectory, outputs)
    values: dict[str, list[float]] = {name: [] for name in selected}
    for row in rows:
        for name, (residual, regime, _) in zip(selected, row, strict=True):
            if regime in {-2, -3}:
                if not math.isclose(residual, 0.0, abs_tol=1e-10):
                    raise ModelValidationError(
                        "an equation adjustment cannot change an imposed fixed value"
                    )
                residual = 0.0
            values[name].append(residual)
    return Dataset(
        {name: Series(value, index=problem.index) for name, value in values.items()}
    )


class _AffineContext:
    """Run-local Newton factor reuse for proven globally affine state equations."""

    def __init__(
        self, problem: PreparedProblem, solver: SolverOptions, baseline: SolveResult
    ) -> None:
        self.problem, self.solver = problem, solver
        self.names = problem.model.endogenous
        self.point = np.column_stack(
            [baseline.trajectory[n].values for n in self.names]
        ).ravel()
        scales = np.tile(
            [
                solver.variable_scales.get(n, problem._variables[n].scale)
                for n in self.names
            ],
            len(problem.index),
        )
        residual = _system(problem, self.point)[0]
        backend = select_backend(
            len(self.point),
            backend=solver.linear_solver,
            memory_budget_bytes=solver.memory_budget_bytes,
        )
        self.factor = factorize(
            _jacobian(
                problem,
                self.point,
                residual,
                backend == "sparse",
                scales=scales,
                method=solver.jacobian,
                boundary_atol=solver.derivative_boundary_atol,
                memory_budget_bytes=solver.memory_budget_bytes,
            ),
            backend=backend,
            sparse_ordering=solver.sparse_ordering,
        )
        self.tolerance = np.tile(
            [
                solver.residual_atol
                + solver.residual_rtol * solver.equation_scales.get(n, 1.0)
                for n in self.names
            ],
            len(problem.index),
        )

    def solve(self, problem: PreparedProblem) -> SolveResult:
        original = self.problem
        same_fixed = problem.exogenized.keys() == original.exogenized.keys() and all(
            problem.exogenized[n] is original.exogenized[n] for n in original.exogenized
        )
        if (
            problem.model is not original.model
            or problem.index != original.index
            or problem.mode != original.mode
            or problem.parameters != original.parameters
            or not same_fixed
        ):
            return solve(problem, solver=self.solver)
        point = self.point.copy()
        history = []
        counts = dict.fromkeys(
            (
                "equation_evaluations",
                "residual_evaluations",
                "jacobian_evaluations",
                "factorizations",
            ),
            0,
        )
        for iteration in range(4):
            residual, regimes, _ = _system(problem, point, counts)
            norm = float(np.max(abs(residual) / self.tolerance))
            history.append(norm)
            if norm <= 1:
                trajectory = Dataset(
                    {
                        name: Series(
                            point.reshape(len(problem.index), -1)[:, j],
                            index=problem.index,
                        )
                        for j, name in enumerate(self.names)
                    }
                )
                # An algebraic affine correction is reevaluated at the same
                # point: its residual is accepted independently for this case.
                return SolveResult(
                    trajectory,
                    residual,
                    regimes,
                    True,
                    iteration,
                    "affine Newton factor reused; original residual independently verified",
                    tuple(history),
                    counts,
                    self.solver,
                    problem.parameters,
                    problem.mode,
                )
            point += self.factor.solve(-residual)
        return solve(problem, solver=self.solver)


def _affine_context(
    problem: PreparedProblem, solver: SolverOptions, baseline: SolveResult | None = None
) -> _AffineContext | None:
    """Conservatively prove that changing input paths cannot change f_z."""
    from .expressions import is_affine

    if solver.method != "newton" or solver.linear_solver not in {
        "sparse",
        "auto",
        "dense",
    }:
        return None
    variables = {v.name for v in problem.model.variables}
    if any(
        e.branches
        or e.observation_transform.kind != "identity"
        or e.expression is None
        or not is_affine(e.expression, variables)
        for e in problem.model.equations
    ):
        return None
    try:
        return _AffineContext(
            problem,
            solver,
            baseline if baseline is not None else solve(problem, solver=solver),
        )
    except (TsemaError, RuntimeError):
        return None
