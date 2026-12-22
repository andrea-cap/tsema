"""Load, estimate and simulate a model through a single application object.

Model combines equation declarations, observed data and solver settings. Its
methods call the public computational services and return results without
modifying the model or silently updating its parameters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from numpy.typing import ArrayLike

from ._name_selection import select_names
from .dataset import Dataset
from .errors import ModelValidationError
from .evaluation import Value
from .expressions import ExpressionLimits
from .model import ModelSpec, Parameter, RegressionSpec, Variable
from .series import Scalar, Series, metadata_copy
from .simulation import SolverOptions
from .time import Calendar, PeriodIndex

if TYPE_CHECKING:
    from .estimation import FitResult
    from .joint_estimation import JointFit, SystemOptions
    from .nonlinear_estimation import NonlinearOptions
    from .simulation import ErrorState, PreparedProblem, SolveResult
    from .validation import InputCheck


class _ParameterOptions(TypedDict, total=False):
    value: float | None
    bounds: tuple[float, float]


def _parameter(name: str, declaration: float | None | _ParameterOptions) -> Parameter:
    if not isinstance(declaration, Mapping):
        return Parameter(name, declaration)
    if not declaration or set(declaration) - {"value", "bounds"}:
        raise ModelValidationError(f"parameter {name!r} requires value or bounds")
    bounds = declaration.get("bounds")
    if "bounds" in declaration and not isinstance(bounds, (tuple, list)):
        raise ModelValidationError(f"parameter {name!r} requires a pair of bounds")
    return Parameter(name, declaration.get("value"), bounds)


@dataclass(frozen=True, slots=True, eq=False)
class Model:
    """A ModelSpec plus observed data, descriptive metadata and solver policy.

    Parameters
    ----------
    spec : ModelSpec
        Canonical model declarations, without file-format details.
    data : Dataset, optional
        Observed Dataset. Omitted data creates an empty dataset; method-level
        data overrides are explicit complete mappings.
    solver : SolverOptions, optional
        Default root-solver settings for this model. Omission creates
        SolverOptions().
    metadata : Mapping[str, Scalar], optional
        Descriptive scalar metadata, copied into an immutable mapping.

    Notes
    -----
    No source paths or format-specific records are retained. Loading does not
    estimate parameters or execute a solve. Computational methods delegate to
    the explicit numerical services; ModelSpec remains usable on its own.
    data overrides replace the observation mapping for one call only. Horizons
    are explicit: pass index or start/end with an unambiguous calendar.

    Examples
    --------
    >>> model = Model.from_equations("y = 2*x", inputs=("x",))
    >>> result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 3.0})
    >>> result.success and abs(result.trajectory["y"][0] - 6.0) < 1e-8
    True
    """

    spec: ModelSpec
    data: Dataset = field(default_factory=lambda: Dataset({}))
    solver: SolverOptions = field(default_factory=SolverOptions)
    metadata: Mapping[str, Scalar] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ModelSpec) or not isinstance(self.data, Dataset):
            raise ModelValidationError("Model requires ModelSpec and Dataset objects")
        if not isinstance(self.solver, SolverOptions):
            raise ModelValidationError("solver must be SolverOptions")
        for name in (
            "residual_atol",
            "residual_rtol",
            "step_atol",
            "step_rtol",
            "relaxation",
        ):
            value = getattr(self.solver, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ModelValidationError(
                    f"solver.{name} must be a real number, not boolean"
                )
        for mapping in (self.solver.equation_scales, self.solver.variable_scales):
            if any(
                isinstance(v, bool) or not isinstance(v, Real) for v in mapping.values()
            ):
                raise ModelValidationError(
                    "solver scales must be real numbers, not boolean"
                )
        object.__setattr__(self, "metadata", metadata_copy(self.metadata))
        equation_names = set(self.spec.endogenous)
        variable_names = {v.name for v in self.spec.variables}
        if (
            set(self.solver.equation_scales) - equation_names
            or set(self.solver.variable_scales) - variable_names
        ):
            raise ModelValidationError(
                "solver scales refer to undeclared model coordinates"
            )

    def _index(
        self,
        data: Mapping[str, Value],
        index: PeriodIndex | None,
        start: object | None,
        end: object | None,
        freq: int | str | None,
    ) -> PeriodIndex:
        """Resolve an explicit horizon once; never infer sample endpoints."""
        if index is not None:
            if start is not None or end is not None or freq is not None:
                raise ModelValidationError(
                    "index is mutually exclusive with start/end/freq"
                )
            if not isinstance(index, PeriodIndex):
                raise ModelValidationError("index must be a PeriodIndex")
            return index
        if start is None or end is None:
            raise ModelValidationError("provide index or both start and end")
        if freq is None:
            calendars = {v.calendar for v in data.values() if isinstance(v, Series)}
            if len(calendars) != 1:
                raise ModelValidationError(
                    "provide freq or index for absent/mixed calendars"
                )
            calendar = next(iter(calendars))
        else:
            calendar = Calendar.from_frequency(freq)
        first, last = calendar.period(start), calendar.period(end)
        if last.ordinal < first.ordinal:
            raise ModelValidationError("end precedes start")
        return PeriodIndex(calendar, first, last.ordinal - first.ordinal + 1)

    def fit(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
        regressions: tuple[RegressionSpec, ...] | None = None,
        rank_rtol: float | None = None,
        restriction_atol: float = 1e-10,
        restriction_rtol: float = 1e-9,
    ) -> FitResult:
        """Estimate declared equations on an explicit observation sample.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
            OLS coefficient selection without AR-error settings: a tuple for one equation,
            or an equation-to-coefficient-tuples mapping. Cannot replace stored
            regression settings or bypass coefficient restrictions. Mutually
            exclusive with regressions. Omit both to use the model defaults.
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

        Notes
        -----
        An omitted freq uses the single calendar of the supplied observations;
        mixed calendars require an explicit index/frequency. Overrides replace
        the complete data mapping for this call, without modifying the model.
        """
        from .estimation import fit

        observed = self.data if data is None else data
        horizon = self._index(observed, index, start, end, freq)
        return fit(
            self.spec,
            observed,
            index=horizon,
            estimate=estimate,
            regressions=regressions,
            rank_rtol=rank_rtol,
            restriction_atol=restriction_atol,
            restriction_rtol=restriction_rtol,
        )

    def fit_system(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
        regressions: tuple[RegressionSpec, ...] | None = None,
        error_covariance: ArrayLike | None = None,
        options: SystemOptions | None = None,
    ) -> JointFit:
        """Estimate a linear equation system jointly on a common observation sample.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
            Coefficient tuples by equation, or a tuple for a single-equation
            model. Shared names are estimated jointly. Cannot replace stored
            regressions; mutually exclusive with regressions. Global equalities
            remain enforced. Omit both arguments to use the model defaults.
        regressions : tuple[RegressionSpec, ...] | None, optional
            Complete call-level replacement of stored declarations. Must be
            OLS without AR errors. Default is None.
        error_covariance : array_like | None, optional
            Known positive-definite equation-error covariance in equation order.
            None estimates feasible SUR weights. Default is None.
        options : SystemOptions | None, optional
            Immutable estimator settings. None selects the corresponding default
            options. Default is None.

        Returns
        -------
        JointFit
            Joint coefficients and covariance with equation-level samples and the
            effective weighting covariance.
        """
        from .joint_estimation import SystemOptions, fit_system

        observed = self.data if data is None else data
        return fit_system(
            self.spec,
            observed,
            index=self._index(observed, index, start, end, freq),
            estimate=estimate,
            regressions=regressions,
            error_covariance=error_covariance,
            options=SystemOptions() if options is None else options,
        )

    def fit_nonlinear(
        self,
        *,
        initial: Mapping[str, float],
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
        equations: tuple[str, ...] | None = None,
        options: NonlinearOptions | None = None,
    ) -> JointFit:
        """Estimate parameters of smooth observed nonlinear equations.

        Parameters
        ----------
        initial : Mapping[str, float]
            Starting parameter values for nonlinear least squares. Supply exactly
            the selected coefficient names.
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
            Coefficient tuple for the selected equations, or a mapping from each
            equation to its coefficient tuple.
            A mapping selects equations too and must list each shared estimated
            name wherever used. When both estimate and equations are omitted,
            the model selection applies if present. Otherwise initial supplies
            the coefficient names. Calibrate other parameters.
        equations : tuple[str, ...] | None, optional
            Endogenous equation names in residual order. None selects all equations
            unless estimate is a mapping. Default is None.
        options : NonlinearOptions | None, optional
            Immutable estimator settings. None selects the corresponding default
            options. Default is None.

        Returns
        -------
        JointFit
            Local nonlinear estimates, labelled covariance and diagnostics under
            the declared assumptions.
        """
        from .nonlinear_estimation import NonlinearOptions, fit_nonlinear

        observed = self.data if data is None else data
        return fit_nonlinear(
            self.spec,
            observed,
            index=self._index(observed, index, start, end, freq),
            initial=initial,
            estimate=estimate,
            equations=equations,
            options=NonlinearOptions() if options is None else options,
        )

    def prepare(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        parameters: Mapping[str, float] | None = None,
        mode: str = "dynamic",
        adjustments: Mapping[str, Value] | None = None,
        exogenized: Mapping[str, Series] | None = None,
        error_state: Mapping[str, ErrorState] | None = None,
        innovations: Mapping[str, Value] | None = None,
        error_policy: str = "propagate",
    ) -> PreparedProblem:
        """Prepare a model and observations for an explicit solution horizon.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        parameters : Mapping[str, float] | None, optional
            Scalar parameter values keyed by declared name. Values override calibrated
            model values; other calibrated values are retained. Default is None.
        mode : str, optional
            Simulation information mode: "dynamic", "static" or "forecast". Default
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
        """
        from .simulation import prepare

        observed = self.data if data is None else data
        return prepare(
            self.spec,
            observed,
            index=self._index(observed, index, start, end, freq),
            parameters=parameters,
            mode=mode,
            adjustments=adjustments,
            exogenized=exogenized,
            error_state=error_state,
            innovations=innovations,
            error_policy=error_policy,
        )

    def solve(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        parameters: Mapping[str, float] | None = None,
        mode: str = "dynamic",
        adjustments: Mapping[str, Value] | None = None,
        exogenized: Mapping[str, Series] | None = None,
        error_state: Mapping[str, ErrorState] | None = None,
        innovations: Mapping[str, Value] | None = None,
        error_policy: str = "propagate",
        solver: SolverOptions | None = None,
        initial: Mapping[str, Value] | None = None,
        failure: str = "raise",
    ) -> SolveResult:
        """Prepare and solve with the model's solver policy or an explicit override.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        parameters : Mapping[str, float] | None, optional
            Scalar parameter values keyed by declared name. Values override calibrated
            model values; other calibrated values are retained. Default is None.
        mode : str, optional
            Simulation information mode: "dynamic", "static" or "forecast". Default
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
        solver : SolverOptions | None, optional
            Root-solver settings. None uses the settings stored on this Model. Default
            is None.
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
        """
        from .simulation import solve

        problem = self.prepare(
            index=index,
            start=start,
            end=end,
            freq=freq,
            data=data,
            parameters=parameters,
            mode=mode,
            adjustments=adjustments,
            exogenized=exogenized,
            error_state=error_state,
            innovations=innovations,
            error_policy=error_policy,
        )
        return solve(
            problem,
            solver=self.solver if solver is None else solver,
            initial=initial,
            failure=failure,
        )

    def forecast(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        fit_result: FitResult | JointFit | None = None,
        parameters: Mapping[str, float] | None = None,
        adjustments: Mapping[str, Value] | None = None,
        exogenized: Mapping[str, Series] | None = None,
        error_state: Mapping[str, ErrorState] | None = None,
        innovations: Mapping[str, Value] | None = None,
        solver: SolverOptions | None = None,
        initial: Mapping[str, Value] | None = None,
        failure: str = "raise",
    ) -> SolveResult:
        """Solve a deterministic forecast path with propagated AR disturbances.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        fit_result : FitResult | JointFit | None, optional
            Explicit fit supplying parameters and sample AR histories. Mutually
            exclusive with `parameters` and `error_state`. Default is None.
        parameters : Mapping[str, float] | None, optional
            Scalar parameter values keyed by declared name. Values override calibrated
            model values; other calibrated values are retained. Default is None.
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
        solver : SolverOptions | None, optional
            Root-solver settings. None uses the settings stored on this Model. Default
            is None.
        initial : Mapping[str, Value] | None, optional
            Explicit initial numerical values. They do not replace observed history
            or calibrated parameters. Default is None.
        failure : str, optional
            Failure policy: "raise" or "return". Returned failures remain marked
            unsuccessful. Default is 'raise'.

        Returns
        -------
        SolveResult
            Deterministic forecast path with propagated disturbances; it is not a
            predictive distribution.

        Notes
        -----
        fit_result explicitly requests fitted parameters and sample error states;
        it is exclusive with parameters/error_state. Newer conditioning data
        require explicitly reconstructed states. Without fitted/error states,
        disturbances are zero. Zero future innovations do not generally give E[y] for nonlinear models.
        This returns a path, not a predictive interval.
        """
        parameters, error_state = self._forecast_context(
            fit_result, parameters, error_state
        )
        return self.solve(
            index=index,
            start=start,
            end=end,
            freq=freq,
            data=data,
            parameters=parameters,
            mode="forecast",
            adjustments=adjustments,
            exogenized=exogenized,
            error_state=error_state,
            innovations=innovations,
            solver=solver,
            initial=initial,
            failure=failure,
        )

    def _forecast_context(
        self,
        fit_result: FitResult | JointFit | None,
        parameters: Mapping[str, float] | None,
        error_state: Mapping[str, ErrorState] | None,
    ) -> tuple[Mapping[str, float] | None, Mapping[str, ErrorState] | None]:
        """Resolve fitted parameters and disturbances for forecasts and coverage checks."""
        if fit_result is not None:
            from .estimation import FitResult
            from .joint_estimation import JointFit

            if not isinstance(fit_result, (FitResult, JointFit)):
                raise ModelValidationError("fit_result must be a FitResult or JointFit")
            if parameters is not None or error_state is not None:
                raise ModelValidationError(
                    "fit_result is exclusive with parameters/error_state"
                )
            if fit_result.source_model is not None:
                source = fit_result.source_model
                if source is not self.spec:

                    def signature(
                        spec: ModelSpec, *, formatted: bool = False
                    ) -> tuple[object, ...]:
                        formatter = None
                        if formatted:
                            from .equation_text import format_expression

                            formatter = format_expression
                        equations = tuple(
                            (
                                e.output,
                                e.observation_transform,
                                e.fallback,
                                tuple(
                                    formatter(x, limits=spec.limits)
                                    if formatter is not None
                                    else x
                                    for x in e.expressions()
                                ),
                            )
                            for e in spec.equations
                        )
                        return (
                            spec.variables,
                            equations,
                            spec.parameters,
                            spec.restrictions,
                        )

                    if signature(source) != signature(self.spec) and signature(
                        source, formatted=True
                    ) != signature(self.spec, formatted=True):
                        raise ModelValidationError(
                            "fit_result belongs to a different model specification"
                        )
            parameters = fit_result.parameters
            error_state = fit_result.error_states()
        return parameters, error_state

    def check_data(
        self,
        *,
        index: PeriodIndex | None = None,
        start: object | None = None,
        end: object | None = None,
        freq: int | str | None = None,
        data: Mapping[str, Value] | None = None,
        mode: str | None = None,
        fit_result: FitResult | JointFit | None = None,
        parameters: Mapping[str, float] | None = None,
        error_state: Mapping[str, ErrorState] | None = None,
        innovations: Mapping[str, Value] | None = None,
        adjustments: Mapping[str, Value] | None = None,
        exogenized: Mapping[str, Series] | None = None,
        max_checks: int = 100_000,
    ) -> InputCheck:
        """Inspect required observation coverage without fitting or solving.

        Parameters
        ----------
        index : PeriodIndex | None, optional
            Complete labelled horizon. Mutually exclusive with start, end and freq.
            Default is None.
        start : object | None, optional
            Inclusive first label. Supply both start and end unless index is given.
            Default is None.
        end : object | None, optional
            Inclusive final period label. Default is None.
        freq : int | str | None, optional
            Annual frequency count or Y/S/Q/M/W/D code. None uses the single
            observed calendar; absent or mixed calendars require an explicit
            choice.
        data : Mapping[str, Value] | None, optional
            Observed series or scalar inputs keyed by variable name. A call-level
            override replaces the complete stored mapping. Default is None.
        mode : str | None, optional
            "dynamic", "static" or "forecast". None selects forecast when a fit
            or error state is supplied, otherwise dynamic.
        fit_result : FitResult | JointFit | None, optional
            Same fitted parameters and sample AR histories as forecast().
            Exclusive with parameters and error_state. Default is None.
        error_state : Mapping[str, ErrorState] | None, optional
            Explicit AR histories. Required pre-horizon periods are checked per
            equation; omitted states imply zero disturbances. Default is None.
        innovations : Mapping[str, Value] | None, optional
            Supplied future innovations, checked on the horizon. Default is None.
        parameters : Mapping[str, float] | None, optional
            Scalar parameter values keyed by declared name. Values override calibrated
            model values; other calibrated values are retained. Default is None.
        adjustments : Mapping[str, Value] | None, optional
            Additive deterministic terms in equation units, keyed by output.
            Omitted outputs have zero adjustment. Default is None.
        exogenized : Mapping[str, Series] | None, optional
            Imposed endogenous paths, with the same representation/name/calendar
            validation as forecast(). Covered equations need no ordinary inputs
            at imposed dates; missing imposed values are reported. Default is None.
        max_checks : int, optional
            Maximum number of structural requirements to inspect. Default is
            100000.

        Returns
        -------
        InputCheck
            Structural observation coverage; readiness does not establish
            solvability or convergence. Supplied names, scalar representations
            and calendars follow the same structural validation as forecast(),
            even when a supplied mapping is unused at imposed dates.
        """
        from .validation import check_inputs

        parameters, error_state = self._forecast_context(
            fit_result, parameters, error_state
        )
        if mode is None:
            mode = (
                "forecast"
                if fit_result is not None or error_state is not None
                else "dynamic"
            )
        observed = self.data if data is None else data
        return check_inputs(
            self.spec,
            observed,
            index=self._index(observed, index, start, end, freq),
            mode=mode,
            parameters=parameters,
            adjustments=adjustments,
            exogenized=exogenized,
            error_state=error_state,
            innovations=innovations,
            max_checks=max_checks,
        )

    @classmethod
    def from_equations(
        cls,
        equations: str,
        *,
        inputs: str | Sequence[str] = (),
        parameters: Mapping[str, float | None | _ParameterOptions] | None = None,
        estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None = None,
        data: Dataset | None = None,
        name: str = "model",
        limits: ExpressionLimits | None = None,
    ) -> Model:
        """Build a model from readable equations and explicit input names.

        Parameters
        ----------
        equations : str
            One out = expression assignment per line. Supports the same
            comments, multiline expressions and temporal operators as .eq files.
        inputs : str | Sequence[str], optional
            Exogenous variable names, in declaration order. Defaults to no inputs.
            Equation outputs declare endogenous variables; other names must be
            listed here, in parameters or in estimate. Supply one name as "income" or several
            names as an ordered sequence such as ("income", "spending").
        parameters : mapping, optional
            Map names to calibrated numbers, None for unvalued coefficients,
            or mappings with value and/or bounds, e.g. {"b": {"bounds": (0, 1)}}.
            Linear fits check bounds after estimation. Nonlinear least squares
            can enforce bounds during optimization. Default is None.
        estimate : tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional
            Declare coefficients and select them by default when fitting.
            Use ("a", "b") for one equation or {"y": ("a", "b")} to select
            equations by output name. Explicit parameter properties are retained.
            A selected calibrated coefficient is re-estimated without changing
            the model. None stores no selection.
        data : Dataset | None, optional
            Observed data to store with the model. None creates an empty dataset;
            data can also be supplied to computational methods.
        name : str, optional
            Model identifier. Default is 'model'.
        limits : ExpressionLimits | None, optional
            Shared parsing and model-validation budgets. None uses the standard
            ExpressionLimits.

        Returns
        -------
        Model
            Immutable application model backed by the canonical ModelSpec.

        Raises
        ------
        ModelValidationError
            If declarations are invalid, collide or leave names undeclared.
        ModelSyntaxError
            If an equation is outside the supported expression language.
        ResourceLimitError
            If parsing or model expansion exceeds the configured budgets.

        Notes
        -----
        Uses the existing equation parser and canonical validation. No Python
        code is executed. For branches, variable bounds or observation
        transformations, construct ModelSpec directly or load a TOML model.
        Call-level selections override the default for one fit. Supply explicit
        regressions for instruments, AR errors or equation-specific samples.

        Examples
        --------
        >>> model = Model.from_equations("out = a + b*in", inputs=("in",),
        ...                              parameters={"a": 2.0, "b": 3.0})
        >>> result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y",
        ...                      data={"in": 4.0})
        >>> round(result.trajectory["out"][0], 6)
        14.0
        """
        from ._estimation_selection import selection_items
        from .equation_text import parse_equations

        inputs = select_names(inputs, label="inputs")
        if parameters is not None and not isinstance(parameters, Mapping):
            raise ModelValidationError(
                "parameters must be a mapping of names to values"
            )
        if limits is None:
            limits = ExpressionLimits()
        elif not isinstance(limits, ExpressionLimits):
            raise ModelValidationError("limits must be ExpressionLimits")
        parsed = parse_equations(equations, limits=limits, source=name)
        spec = ModelSpec(
            variables=tuple(Variable(eq.output, "endo") for eq in parsed)
            + tuple(Variable(variable, "exo") for variable in inputs),
            equations=parsed,
            default_estimate=selection_items(parsed, estimate)
            if estimate is not None
            else (),
            parameters=tuple(
                _parameter(key, value)
                for key, value in (parameters.items() if parameters is not None else ())
            ),
            name=name,
            limits=limits,
        )
        return cls(spec, Dataset({}) if data is None else data)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        limits: ExpressionLimits | None = None,
        allow_external_paths: bool = False,
    ) -> Model:
        """Load a TOML model with optional observations and solver configuration.

        Parameters
        ----------
        path : str | Path
            Local input or output file path.
        limits : ExpressionLimits | None, optional
            Finite expression and document budgets. None uses the standard
            ExpressionLimits. Default is None.
        allow_external_paths : bool, optional
            Allow referenced local files outside the TOML directory. The default
            restricts files to that directory. Default is False.

        Returns
        -------
        Model
            Validated application model with data, metadata and solver settings.

        Notes
        -----
        Equation outputs declare endogenous variables automatically; their TOML
        entries are only needed for custom properties. Inputs and parameters
        remain explicit. Observations, metadata and solver settings are optional;
        omitted observations give an empty dataset and omitted solver settings
        use the documented defaults. Parameters may remain unvalued until
        estimation or simulation explicitly supplies them.
        Referenced .eq/CSV files resolve against the TOML directory, including
        symlinks. References outside it require allow_external_paths=True.
        """
        from .persistence.models import load_model

        loaded = load_model(
            path, limits=limits, allow_external_paths=allow_external_paths
        )
        if cls is Model:
            return loaded
        return cls(loaded.spec, loaded.data, loaded.solver, loaded.metadata)

    def to_file(
        self,
        path: str | Path,
        *,
        layout: str = "inline",
        overwrite: bool = False,
        csv_layout: str = "grouped",
    ) -> Path:
        """Save a self-contained TOML or TOML/.eq/CSV set with layout='split'.

        Parameters
        ----------
        path : str | Path
            Local input or output file path.
        layout : str, optional
            Model layout: "inline" stores one TOML file; "split" writes TOML,
            equations and CSV. Default is 'inline'.
        overwrite : bool, optional
            Permit replacing existing output files. False protects existing files.
            Default is False.
        csv_layout : str, optional
            Split CSV layout: "grouped" in one dataset or "individual". Default is
            'grouped'.

        Returns
        -------
        Path
            Path to the saved TOML model document.

        Notes
        -----
        Source syntax/comments are not retained. Every new CSV is standalone:
        each series retains its own calendar, origin and length. Descriptive
        metadata stays in TOML. Series share a dataset CSV by default; csv_layout='individual'
        writes one per series in split layout. No support alignment is performed.
        Existing outputs require overwrite=True; all outputs are preflighted.
        """
        from .persistence.models import save_model

        return save_model(
            self, path, layout=layout, overwrite=overwrite, csv_layout=csv_layout
        )
