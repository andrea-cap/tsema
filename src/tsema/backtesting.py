"""Rolling-origin evaluation with explicit input information and repeated fitting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ._name_selection import select_names
from .application import Model
from .dataset import Dataset
from .errors import MissingObservation, ModelValidationError
from .operations import merge
from .tables import ResultTable
from .time import Period, PeriodIndex


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Out-of-sample errors, horizon summaries and estimates at every origin.

    Attributes
    ----------
    errors : ResultTable
        Origin, target period, horizon, variable, method, value, actual and error
        (forecast minus actual), including the explicitly selected benchmarks.
    accuracy : ResultTable
        Method/variable/horizon count, mean error, MAE and RMSE.
    parameters : Mapping[Period, Mapping[str, float]]
        Coefficients re-estimated independently at each origin.
    information : str
        Declared ex_ante, ex_post or scenario input convention.
    """

    errors: ResultTable
    accuracy: ResultTable
    parameters: Mapping[Period, Mapping[str, float]]
    information: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(
                {p: MappingProxyType(dict(v)) for p, v in self.parameters.items()}
            ),
        )


def backtest(
    model: Model,
    data: Dataset,
    *,
    target: str,
    origins: Sequence[object],
    horizon: int = 4,
    information: str,
    fit_options: Mapping[str, Any],
    future_inputs: Callable[[Dataset, PeriodIndex], Dataset] | None = None,
    vintages: Callable[[Period], Dataset] | None = None,
    window: int | None = None,
    estimation_start: object | None = None,
    benchmarks: str | Sequence[str] = ("naive", "seasonal_naive"),
) -> BacktestResult:
    """Refit and evaluate a model at explicit rolling quarterly origins.

    Parameters
    ----------
    model : Model
        Model declarations and solver settings; stored data are replaced explicitly.
    data : Dataset
        Evaluation observations. Without vintages these also supply historical
        samples, representing a latest-vintage pseudo-out-of-sample exercise.
    target : str
        Observed endogenous series to score, with quarterly frequency.
    origins : Sequence[object]
        Increasing, unique last-observed quarterly labels. Forecasting starts next quarter.
    horizon : int, optional
        Positive number of forecast quarters. Default is 4.
    information : str
        'ex_ante' uses only history and caller-supplied future inputs; 'ex_post'
        uses observed future exogenous regressors; 'scenario' uses imposed inputs.
        These labels record assumptions, not proof of data availability.
    fit_options : Mapping[str, Any]
        Arguments forwarded to Model.fit, e.g. estimate=('a', 'b'). Data and sample
        are controlled by this function; index/start/end/data overrides are rejected.
    future_inputs : Callable[[Dataset, PeriodIndex], Dataset] | None, optional
        Required for ex_ante/scenario. Receives only origin-truncated observations
        and the required forecast index. Return future exogenous input paths,
        including any required leads. Historical values cannot be overwritten.
    vintages : Callable[[Period], Dataset] | None, optional
        Actual data snapshot available at each origin. None uses final-vintage
        history and cannot assess revision or publication-lag risk.
    window : int | None, optional
        Rolling estimation window in quarters; None uses an expanding sample.
        Earlier history is retained for lags. Default is None.

    estimation_start : object | None, optional
        First estimation period for expanding samples. Keep earlier observations
        in data for required lags. None uses the target series' first observation.

    benchmarks : str | Sequence[str], optional
        One name or an ordered unique subset of 'naive' (last observed value) and 'seasonal_naive'
        (last observed same-quarter value). Default selects both. An empty tuple
        scores only the model. Only selected benchmarks require history. Invalid
        element types are rejected before checking names or duplicates.

    Returns
    -------
    BacktestResult
        Per-origin errors, per-horizon accuracy and independently fitted coefficients.

    Notes
    -----
    Errors propagate: failed origins are never silently discarded. Missing truth
    or benchmark history is rejected. Evaluation errors name the origin, target
    variable, period and horizon, including observations outside support.
    Future endogenous observations are never
    supplied to the model. lead() in estimation may access later data inside the
    vintage but cannot access data after the origin; use an explicit fitting/forecasting workflow
    if leads require a different estimation endpoint or disturbance conditioning. Input
    providers can still leak future information through closures: availability
    must be audited by the caller. Scoring uses data, not origin vintages.
    """
    if (
        target not in model.spec.endogenous
        or target not in data
        or data[target].freq != 4
    ):
        raise ModelValidationError(
            "backtest target must be an observed quarterly endogenous series"
        )
    if (
        type(horizon) is not int
        or horizon < 1
        or (window is not None and (type(window) is not int or window < 1))
    ):
        raise ModelValidationError("horizon and window must be positive integers")
    if information not in {"ex_ante", "ex_post", "scenario"}:
        raise ModelValidationError("information must be ex_ante, ex_post or scenario")
    if (information == "ex_post") != (future_inputs is None):
        raise ModelValidationError(
            "ex_post uses observed inputs; ex_ante/scenario require future_inputs"
        )
    selected_benchmarks = select_names(benchmarks, label="benchmarks")
    if set(selected_benchmarks) - {"naive", "seasonal_naive"}:
        raise ModelValidationError(
            "benchmarks must be a subset of naive and seasonal_naive"
        )
    if set(fit_options) & {"data", "index", "start", "end", "freq"}:
        raise ModelValidationError("fit_options cannot override data or sample")
    calendar = data[target].calendar
    dated = tuple(calendar.period(p) for p in origins)
    if not dated or any(b.ordinal <= a.ordinal for a, b in zip(dated, dated[1:])):
        raise ModelValidationError("origins must be nonempty, unique and increasing")
    rows, estimates = [], {}
    for origin in dated:
        snapshot = data if vintages is None else vintages(origin)
        if not isinstance(snapshot, Dataset) or any(
            s.calendar != calendar for s in snapshot.values()
        ):
            raise ModelValidationError(
                "origin vintages must be datasets on the target calendar"
            )
        history = Dataset(
            {
                name: s.between(s.index.first, origin)
                for name, s in snapshot.items()
                if len(s) and s.index.first.ordinal <= origin.ordinal
            }
        )

        def benchmark_value(name: str, required: Period) -> float:
            try:
                value = float(history[target].at(required))
                if not np.isfinite(value):
                    raise MissingObservation("missing benchmark observation")
                return value
            except (KeyError, IndexError, ValueError) as exc:
                raise ModelValidationError(
                    f"origin {origin}: benchmark {name} requires finite {target} at {required}"
                ) from exc

        if "naive" in selected_benchmarks:
            benchmark_value("naive", origin)
        elif target not in history:
            raise ModelValidationError(f"target missing at origin {origin}")
        sample_first = (
            (
                history[target].index.first
                if estimation_start is None
                else calendar.period(estimation_start)
            )
            if window is None
            else origin.shift(1 - window)
        )
        if sample_first.ordinal < history[target].index.first.ordinal:
            raise ModelValidationError(
                "rolling window extends before available target history"
            )
        fitted = model.fit(
            start=sample_first, end=origin, data=history, **dict(fit_options)
        )
        estimates[origin] = fitted.parameters
        index = PeriodIndex(calendar, origin.shift(1), horizon)
        exogenous = {v.name for v in model.spec.variables if v.role == "exo"}
        if information == "ex_post":
            future = Dataset(
                {
                    name: s.between(index.first, s.index.last)
                    for name, s in data.items()
                    if name in exogenous
                    and len(s)
                    and s.index.first.ordinal + len(s) - 1 >= index.first.ordinal
                }
            )
        else:
            assert future_inputs is not None
            future = future_inputs(history, index)
        if not isinstance(future, Dataset) or set(future) - exogenous:
            raise ModelValidationError(
                "future_inputs must return a Dataset of exogenous paths"
            )
        combined = dict(history)
        for name, s in future.items():
            if s.calendar != calendar or s.index.first.ordinal <= origin.ordinal:
                raise ModelValidationError(
                    "future inputs must start after the origin on its calendar"
                )
            combined[name] = (
                merge(history[name], s, overlap="right") if name in history else s
            )
        solution = model.forecast(index=index, data=combined, fit_result=fitted)

        for h, period in enumerate(index, 1):
            try:
                actual = float(data[target].at(period))
                if not np.isfinite(actual):
                    raise MissingObservation("missing evaluation observation")
            except (KeyError, IndexError, ValueError) as exc:
                raise ModelValidationError(
                    f"origin {origin}: evaluation {target} at {period}, horizon {h}, requires a finite observation"
                ) from exc
            values = {"model": float(solution.trajectory[target].at(period))}
            for name in selected_benchmarks:
                required = (
                    origin if name == "naive" else period.shift(-4 * ((h - 1) // 4 + 1))
                )
                values[name] = benchmark_value(name, required)
            for method, value in values.items():
                rows.append(
                    (origin, period, h, target, method, value, actual, value - actual)
                )
    groups: dict[tuple[str, int, str], list[float]] = {}
    for _, _, h, name, method, _, _, error in rows:
        groups.setdefault((method, h, name), []).append(error)
    metrics = tuple(
        (
            method,
            name,
            h,
            len(errors),
            float(np.mean(errors)),
            float(np.mean(np.abs(errors))),
            float(np.sqrt(np.mean(np.square(errors)))),
        )
        for (method, h, name), errors in groups.items()
    )
    metadata = {
        "information": information,
        "vintages": "origin snapshots"
        if vintages
        else "latest vintage; revision risk not evaluated",
        "refit": "every origin",
        "benchmarks": ", ".join(selected_benchmarks) or "none",
    }
    return BacktestResult(
        ResultTable(
            (
                "origin",
                "period",
                "horizon",
                "variable",
                "method",
                "value",
                "actual",
                "error",
            ),
            tuple(rows),
            metadata,
        ),
        ResultTable(
            ("method", "variable", "horizon", "n", "mean_error", "mae", "rmse"),
            metrics,
            metadata,
        ),
        estimates,
        information,
    )
