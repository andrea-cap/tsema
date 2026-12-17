"""Time series, econometric models and numerical analysis.

Use Series and Dataset for labelled observations, Model for application
workflows, and the explicit estimation and simulation services for advanced
configuration. Optional adapters and application services load on demand."""

# Public imports below are re-exports; __all__ is derived from the registry.
# ruff: noqa: F401
from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

from .analysis import DependencyAnalysis, ModelBlock, analyze_model
from .dataset import Dataset, Scenario, Update
from .errors import (
    AmbiguousRegime,
    BoundaryError,
    CalendarMismatch,
    ConvergenceError,
    DomainError,
    IdentificationError,
    InvalidIndex,
    MissingObservation,
    ModelSyntaxError,
    ModelValidationError,
    ResourceLimitError,
    TsemaError,
)
from .evaluation import evaluate, evaluate_equation, evaluate_over
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    ExpressionInfo,
    ExpressionLimits,
    LagBasis,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    inspect_expression,
    is_affine,
    temporal_references,
    validate_expression,
)

# Bind this export eagerly: importing its identically named submodule must not
# replace the callable exposed on the package.
from .iv_diagnostics import IVDiagnostics, iv_diagnostics
from .model import (
    Branch,
    Equation,
    ErrorSpec,
    LinearRestriction,
    ModelSpec,
    Parameter,
    PathConstraint,
    RegressionSpec,
    RestrictionSystem,
    Variable,
)
from .operations import coalesce_series, combine_series, extend, merge, resample, splice
from .series import BooleanSeries, Series, align
from .time import Calendar, Period, PeriodIndex
from .transforms import ObservationTransform

if TYPE_CHECKING:
    from .application import Model
    from .backtesting import BacktestResult, backtest
    from .bootstrap import BootstrapResult, bootstrap_parameters
    from .continuation import ContinuationResult, solve_path
    from .diagnostics import (
        chow_test,
        coefficient_stability_test,
        coefficient_tests,
        goodness_of_fit,
        nested_model_test,
        predictive_stability_test,
    )
    from .directional import DirectionalResponse, directional_response
    from .equation_text import format_expression, parse_equations
    from .estimation import FitResult, LinearFit, RegressionSample, fit, fit_linear
    from .experiments import (
        ExperimentResult,
        ShockSpec,
        run_experiment,
        solve_scenarios,
    )
    from .expression_parser import parse_expression
    from .inference import InferenceResult, infer_parameters
    from .interventions import Control, Output
    from .joint_estimation import JointFit, SystemOptions, fit_linear_system, fit_system
    from .nonlinear_estimation import (
        NonlinearOptions,
        fit_nonlinear,
        fit_nonlinear_arrays,
    )
    from .numerics import TestStatistic
    from .optimization import PolicyResult, TargetResult, search_policy, target
    from .pandas import from_frame, to_frame
    from .parameter_sensitivity import ParameterSensitivity, differentiate_parameters
    from .persistence.csv import read_csv, write_csv
    from .persistence.models import load_model, save_model
    from .persistence.specification import parse_model_spec, read_model_spec
    from .reporting import (
        CoefficientSummary,
        EquationSummary,
        FitSummary,
        summarize_fit,
    )
    from .sampling import ShockDraws, sample_shocks
    from .sensitivity import SensitivityResult, differentiate
    from .simulation import (
        ErrorState,
        PreparedProblem,
        SolveResult,
        SolverOptions,
        evaluate_residuals,
        prepare,
        solve,
        tracking_adjustments,
    )
    from .tables import ResultTable, compare_scenarios
    from .validation import InputCheck, InputIssue, check_inputs


# One registry drives lazy loading and the preferred public export list.
_LAZY_MODULES = {
    ".backtesting": ("BacktestResult", "backtest"),
    ".tables": ("ResultTable", "compare_scenarios"),
    ".bootstrap": ("BootstrapResult", "bootstrap_parameters"),
    ".joint_estimation": (
        "JointFit",
        "SystemOptions",
        "fit_linear_system",
        "fit_system",
    ),
    ".nonlinear_estimation": (
        "NonlinearOptions",
        "fit_nonlinear",
        "fit_nonlinear_arrays",
    ),
    ".parameter_sensitivity": ("ParameterSensitivity", "differentiate_parameters"),
    ".sampling": ("ShockDraws", "sample_shocks"),
    ".continuation": ("ContinuationResult", "solve_path"),
    ".pandas": ("from_frame", "to_frame"),
    ".persistence.specification": ("parse_model_spec", "read_model_spec"),
    ".application": ("Model",),
    ".persistence.models": ("load_model", "save_model"),
    ".persistence.csv": ("read_csv", "write_csv"),
    ".equation_text": ("parse_equations", "format_expression"),
    ".expression_parser": ("parse_expression",),
    ".estimation": ("FitResult", "LinearFit", "RegressionSample", "fit", "fit_linear"),
    ".inference": ("InferenceResult", "infer_parameters"),
    ".reporting": (
        "CoefficientSummary",
        "EquationSummary",
        "FitSummary",
        "summarize_fit",
    ),
    ".validation": ("InputCheck", "InputIssue", "check_inputs"),
    ".numerics": ("TestStatistic",),
    ".diagnostics": (
        "chow_test",
        "coefficient_stability_test",
        "coefficient_tests",
        "goodness_of_fit",
        "nested_model_test",
        "predictive_stability_test",
    ),
    ".simulation": (
        "ErrorState",
        "PreparedProblem",
        "SolveResult",
        "SolverOptions",
        "evaluate_residuals",
        "prepare",
        "solve",
        "tracking_adjustments",
    ),
    ".experiments": (
        "ExperimentResult",
        "ShockSpec",
        "run_experiment",
        "solve_scenarios",
    ),
    ".interventions": ("Control", "Output"),
    ".sensitivity": ("SensitivityResult", "differentiate"),
    ".directional": ("DirectionalResponse", "directional_response"),
    ".optimization": ("PolicyResult", "TargetResult", "search_policy", "target"),
}
_LAZY_EXPORTS = {
    name: module for module, names in _LAZY_MODULES.items() for name in names
}
_EAGER_EXPORTS = (
    "IVDiagnostics",
    "iv_diagnostics",
    "ObservationTransform",
    "ConvergenceError",
    "IdentificationError",
    "AmbiguousRegime",
    "Binary",
    "Branch",
    "Call",
    "Constant",
    "DependencyAnalysis",
    "Equation",
    "ErrorSpec",
    "Expression",
    "ExpressionLimits",
    "ExpressionInfo",
    "LagBasis",
    "LinearRestriction",
    "ModelBlock",
    "ModelSpec",
    "ModelSyntaxError",
    "ModelValidationError",
    "Offset",
    "Parameter",
    "PathConstraint",
    "PolynomialLag",
    "Reference",
    "RegressionSpec",
    "ResourceLimitError",
    "RestrictionSystem",
    "Unary",
    "Variable",
    "analyze_model",
    "evaluate",
    "evaluate_equation",
    "evaluate_over",
    "is_affine",
    "inspect_expression",
    "temporal_references",
    "validate_expression",
    "BoundaryError",
    "Calendar",
    "CalendarMismatch",
    "Dataset",
    "DomainError",
    "InvalidIndex",
    "MissingObservation",
    "Period",
    "PeriodIndex",
    "TsemaError",
    "Scenario",
    "Series",
    "BooleanSeries",
    "Update",
    "align",
    "combine_series",
    "coalesce_series",
    "extend",
    "merge",
    "resample",
    "splice",
)


def __getattr__(name: str) -> Any:
    """Resolve and cache a public export on first access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazily loaded public names in IDE and interactive discovery."""
    return sorted(set(globals()) | set(__all__))


__version__ = version("tsema")
__all__ = [*_EAGER_EXPORTS, *_LAZY_EXPORTS]
