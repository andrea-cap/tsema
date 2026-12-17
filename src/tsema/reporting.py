"""Build structured, labelled summaries of regression results.

Summaries combine coefficients, selected inference, sample information and
diagnostics in immutable records. Plain-text rendering is available without
a DataFrame or display framework."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .diagnostics import goodness_of_fit
from .errors import ModelValidationError
from .estimation import FitResult, LinearFit
from .inference import InferenceResult, infer_parameters
from .joint_estimation import JointFit
from .time import Period


@dataclass(frozen=True, slots=True)
class CoefficientSummary:
    """One labelled coefficient or AR estimate with optional uncertainty measures.

    Attributes
    ----------
    name : str
        Unique case-sensitive identifier.
    estimate : float
        Point estimate in the original coefficient units.
    standard_error : float | None
        Marginal standard error; None or NaN when unavailable.
    statistic : float | None
        Coefficient test ratio; None or NaN when inference is unavailable.
    pvalue : float | None
        Tail probability under the stated distribution; None or NaN when unavailable.
    lower : float | None
        Lower marginal confidence bound; None or NaN when unavailable.
    upper : float | None
        Upper marginal confidence bound; None or NaN when unavailable.
    """

    name: str
    estimate: float
    standard_error: float | None
    statistic: float | None
    pvalue: float | None
    lower: float | None
    upper: float | None


def _inferred_rows(inferred: InferenceResult) -> dict[str, CoefficientSummary]:
    return {
        label: CoefficientSummary(
            label,
            float(inferred.estimates[i]),
            float(inferred.standard_errors[i]),
            float(inferred.statistics[i]),
            float(inferred.pvalues[i]),
            float(inferred.intervals[i, 0]),
            float(inferred.intervals[i, 1]),
        )
        for i, label in enumerate(inferred.names)
    }


@dataclass(frozen=True, slots=True)
class EquationSummary:
    """Sample, estimation policy and uncertainty for one equation.

    Attributes
    ----------
    method : str
        Estimator label reported by the fitted equation or joint system.
    instrument_policy : str | None
        IV-AR moment policy: "filtered" filters instruments; "levels" retains
        their levels after conditioning rows.
    observations : int
        Number of observations in the reported sample.
    effective_observations : int
        Number of observations used after sample selection and AR conditioning.
    sample_start : Period | None
        First period of the reported estimation sample, or None for an unavailable
        sample.
    sample_end : Period | None
        Last period of the reported estimation sample, or None for an unavailable
        sample.
    conditioning_periods : tuple[Period, ...]
        Initial observations used to condition AR errors, excluded from the
        effective sample.
    exclusions : tuple[tuple[Period, str], ...]
        Periods omitted by explicit sample rules, paired with their reasons.
    coefficients : tuple[CoefficientSummary, ...]
        Labelled coefficient summaries, including available uncertainty measures.
    ar : tuple[CoefficientSummary, ...]
        Estimated autoregressive error coefficients, in lag order.
    iterations : int
        Number of accepted numerical iterations.
    inference : InferenceResult | None
        Labelled inference result used for coefficient uncertainty, or None when
        unavailable.
    diagnostics : Mapping[str, float | str]
        Labelled fit or solve diagnostics, including the applicable numerical
        and statistical conventions.
    convergence : Mapping[str, float | int | str]
        Effective estimator settings and convergence diagnostics; AR settings
        for equation-by-equation regressions.
    warnings : tuple[str, ...]
        Diagnostic qualifications to interpretation or numerical accuracy.
    """

    method: str
    instrument_policy: str | None
    observations: int
    effective_observations: int
    sample_start: Period | None
    sample_end: Period | None
    conditioning_periods: tuple[Period, ...]
    exclusions: tuple[tuple[Period, str], ...]
    coefficients: tuple[CoefficientSummary, ...]
    ar: tuple[CoefficientSummary, ...]
    iterations: int
    inference: InferenceResult | None
    diagnostics: Mapping[str, float | str]
    convergence: Mapping[str, float | int | str]
    warnings: tuple[str, ...]

    @property
    def inference_method(self) -> str:
        """Return the method of the attached inference result."""
        return self.inference.method if self.inference is not None else "unavailable"

    @property
    def distribution(self) -> str:
        """Return the reference distribution without duplicating inference metadata."""
        return (
            self.inference.distribution if self.inference is not None else "unavailable"
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        object.__setattr__(
            self, "convergence", MappingProxyType(dict(self.convergence))
        )

        for name in (
            "conditioning_periods",
            "exclusions",
            "coefficients",
            "ar",
            "warnings",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class FitSummary:
    """A structured report; str(report) is a dependency-free text presentation.

    Attributes
    ----------
    equations : Mapping[str, EquationSummary]
        Equation names mapped to their sample, coefficient and diagnostic summaries.

    """

    equations: Mapping[str, EquationSummary]

    def __post_init__(self) -> None:
        object.__setattr__(self, "equations", MappingProxyType(dict(self.equations)))

    def __str__(self) -> str:
        lines = []
        for name, eq in self.equations.items():
            lines.append(
                f"{name}: {eq.method.upper()}, n={eq.effective_observations}, df={eq.diagnostics['df']:g}"
            )
            if eq.sample_start is not None:
                lines.append(f"Sample: {eq.sample_start} / {eq.sample_end}")
            lines.append(f"Inference: {eq.inference_method}; {eq.distribution}")
            if eq.instrument_policy:
                lines.append(f"IV-AR instruments: {eq.instrument_policy}")
            lines.append("parameter          estimate     std.error       p.value")
            for row in (*eq.coefficients, *eq.ar):
                se = (
                    "unavailable"
                    if row.standard_error is None
                    else f"{row.standard_error:.6g}"
                )
                p = "unavailable" if row.pvalue is None else f"{row.pvalue:.6g}"
                lines.append(f"{row.name:<16} {row.estimate:>12.6g} {se:>13} {p:>13}")
            lines.extend(f"Note: {warning}" for warning in eq.warnings)
        return "\n".join(lines)


def summarize_fit(
    result: LinearFit | FitResult | JointFit,
    *,
    inference: InferenceResult | Mapping[str, InferenceResult] | None = None,
    centered: bool | None = None,
) -> FitSummary:
    """Describe fitted results without refitting, guessing samples or causal
    validity.

    Parameters
    ----------
    result : LinearFit | FitResult | JointFit
        Fitted regression or system result; point estimates are not changed by
        this operation.
    inference : InferenceResult | Mapping[str, InferenceResult] | None, optional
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

    Notes
    -----
    An inference mapping may cover selected equations; others use conditional
    inference and are labelled accordingly. R-squared is included only when
    centered is explicitly True/False. Conditions and sample exclusions remain
    available as structured fields, not just rendered prose.
    """
    if centered is not None and type(centered) is not bool:
        raise ModelValidationError("centered must be boolean or None")
    if isinstance(result, JointFit):
        if centered is not None:
            raise ModelValidationError(
                "a joint summary does not define a global centered R-squared"
            )
        if inference is not None and not isinstance(inference, InferenceResult):
            raise ModelValidationError(
                "a joint summary requires one labelled InferenceResult"
            )
        inferred = inference
        if inferred is None and result.covariance is not None:
            inferred = result.infer()
        if inferred is not None and (
            inferred.names != result.names
            or not np.allclose(
                inferred.estimates, result.coefficients, atol=0, rtol=1e-12
            )
        ):
            raise ModelValidationError(
                "inference does not match joint parameter estimates"
            )
        available = _inferred_rows(inferred) if inferred is not None else {}
        joint_rows = tuple(
            available.get(
                name,
                CoefficientSummary(
                    name, float(result.coefficients[j]), None, None, None, None, None
                ),
            )
            for j, name in enumerate(result.names)
        )
        n = sum(len(v) for v in result.residuals.values())
        diagnostics = {k: v for k, v in result.diagnostics.items()}
        diagnostics["df"] = n - int(
            result.diagnostics.get("free_parameters", len(result.names))
        )
        return FitSummary(
            {
                "system": EquationSummary(
                    result.method,
                    None,
                    n,
                    n,
                    result.periods[0] if result.periods else None,
                    result.periods[-1] if result.periods else None,
                    (),
                    (),
                    joint_rows,
                    (),
                    int(result.diagnostics.get("iterations", 0)),
                    inferred,
                    diagnostics,
                    {
                        k: v if v is not None else "shape*eps"
                        for k, v in result.settings.items()
                    },
                    (
                        str(
                            result.diagnostics.get(
                                "covariance", "conditional/local covariance"
                            )
                        ),
                    ),
                )
            }
        )
    if isinstance(result, LinearFit):
        if inference is not None and not isinstance(inference, InferenceResult):
            raise ModelValidationError(
                "a LinearFit summary requires one InferenceResult"
            )
        fits = {"regression": result}
        provided = {} if inference is None else {"regression": inference}
    elif isinstance(result, FitResult):
        if inference is not None and not isinstance(inference, Mapping):
            raise ModelValidationError(
                "a FitResult summary requires an equation inference mapping"
            )
        fits = dict(result.equations)
        provided = dict(inference or {})
        if set(provided) - set(fits):
            raise ModelValidationError("inference names an unknown equation")
    else:
        raise ModelValidationError("summary requires LinearFit or FitResult")
    output = {}
    for name, fit in fits.items():
        inferred = provided.get(name) or infer_parameters(fit)
        names = (
            fit.sample.names
            if fit.sample is not None
            else tuple(f"coefficient_{i + 1}" for i in range(len(fit.coefficients)))
        )
        ar_names = tuple(f"ar[{j + 1}]" for j in range(len(fit.ar)))
        expected_names = names + ar_names if inferred.method == "sandwich" else names
        expected = (
            np.r_[fit.coefficients, fit.ar]
            if inferred.method == "sandwich"
            else fit.coefficients
        )
        if inferred.names != expected_names or not np.array_equal(
            inferred.estimates, expected
        ):
            raise ModelValidationError(
                "inference parameters do not match fitted result"
            )
        rows = _inferred_rows(inferred)
        ar = tuple(
            rows.get(
                label,
                CoefficientSummary(label, float(value), None, None, None, None, None),
            )
            for label, value in zip(ar_names, fit.ar)
        )
        periods = fit.sample.periods if fit.sample is not None else ()
        p = len(fit.ar)
        effective = periods[p:]
        warnings = []
        if p and inferred.method == "conditional":
            warnings.append(
                "Covariance conditions on fitted AR parameters; AR uncertainty is not included."
            )
        if fit.method == "iv":
            warnings.append(
                "Instrument exogeneity and causal identification are scientific assumptions, not rank diagnostics."
            )
        if inferred.method == "sandwich":
            warnings.append(
                "Joint estimating-equation inference is asymptotic and requires valid moments and local regularity."
            )
        diagnostics = dict(fit.diagnostics())
        if str(diagnostics["durbin_watson_note"]).startswith("unavailable"):
            warnings.append("Durbin–Watson " + str(diagnostics["durbin_watson_note"]))
        if inferred.method == "sandwich":
            diagnostics["inference"] = "asymptotic joint estimating-equation covariance"
        if centered is not None:
            diagnostics.update(
                goodness_of_fit(
                    fit, fit.fitted + fit.residuals, centered=centered, transformed=True
                )
            )
        output[name] = EquationSummary(
            fit.method,
            fit.instrument_policy,
            len(fit.residuals),
            len(fit.innovations),
            effective[0] if effective else None,
            effective[-1] if effective else None,
            periods[:p],
            fit.sample.exclusions if fit.sample is not None else (),
            tuple(rows[n] for n in names),
            ar,
            len(fit.history),
            inferred,
            diagnostics,
            {
                "rank_rtol": fit.rank_rtol
                if fit.rank_rtol is not None
                else "shape*eps",
                "restriction_atol": fit.restriction_atol,
                "restriction_rtol": fit.restriction_rtol,
                "max_iterations": fit.error_spec.max_iterations,
                "atol": fit.error_spec.atol,
                "rtol": fit.error_spec.rtol,
                "stationarity_margin": fit.error_spec.stationarity_margin,
            },
            tuple(warnings),
        )
    return FitSummary(output)
