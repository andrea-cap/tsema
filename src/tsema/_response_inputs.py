"""Validate response coordinates, finite perturbations and root accuracy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ._name_selection import select_names
from .errors import ModelValidationError
from .numerics import FloatArray, _valid_tolerance, finite_array, frozen_array

if TYPE_CHECKING:
    from .simulation import PreparedProblem, SolverOptions


def _response_options(
    solver: SolverOptions,
    outputs: int,
    inputs: int,
    method: str,
    response_method: str,
    batch_size: int,
    *,
    allow_one_sided: bool = False,
) -> None:
    """Validate output storage and explicit response strategies before solving."""
    if type(batch_size) is not int or batch_size < 1:
        raise ModelValidationError("response batch_size must be a positive integer")
    if not isinstance(response_method, str) or response_method not in {
        "forward",
        "adjoint",
    }:
        raise ModelValidationError("response_method must be forward or adjoint")
    if response_method == "adjoint" and (
        method != "implicit"
        or solver.jacobian not in {"analytic", "hybrid"}
        or solver.input_derivatives != "analytic"
        or allow_one_sided
    ):
        raise ModelValidationError(
            "adjoint responses require implicit, analytic state/input derivatives and ordinary coordinates"
        )
    if 16 * outputs * inputs > solver.memory_budget_bytes:
        raise ModelValidationError("response result exceeds memory_budget_bytes")


def _response_solver(solver: SolverOptions, atol: float, rtol: float) -> SolverOptions:
    if any(not _valid_tolerance(v, positive=True) for v in (atol, rtol)):
        raise ModelValidationError(
            "response residual tolerances must be finite and positive"
        )
    return replace(
        solver,
        residual_atol=min(solver.residual_atol, atol),
        residual_rtol=min(solver.residual_rtol, rtol),
        step_atol=min(solver.step_atol, 1e-13),
        step_rtol=min(solver.step_rtol, 1e-12),
    )


def _probe_steps(base: FloatArray, steps: ArrayLike | None) -> FloatArray:
    h = (
        np.cbrt(np.finfo(float).eps) * np.maximum(1, abs(base))
        if steps is None
        else finite_array(steps, ndim=1)
    )
    if h.shape != base.shape or np.any(h <= 0):
        raise ModelValidationError("one positive step per response coordinate required")
    with np.errstate(over="ignore", invalid="ignore"):
        upper, lower = base + h, base - h
    if not np.isfinite(upper).all() or not np.isfinite(lower).all():
        raise ModelValidationError("response step leaves finite floating-point range")
    if np.any(upper == base) or np.any(lower == base):
        raise ModelValidationError("response step is below floating-point resolution")
    return h


def _central_difference(
    upper: FloatArray,
    lower: FloatArray,
    baseline: FloatArray,
    positive_step: float,
    negative_step: float,
) -> FloatArray:
    """Three-point slope at the baseline using actual representable offsets."""
    ratio = negative_step / positive_step
    weight = ratio / (1 + ratio)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return finite_array(
            weight * ((upper - baseline) / positive_step)
            + (1 - weight) * ((baseline - lower) / negative_step),
            ndim=1,
        )


@dataclass(frozen=True, slots=True)
class _ParameterPlan:
    """Bind parameter names once; every new parameter configuration is validated."""

    problem: PreparedProblem
    names: tuple[str, ...]
    values: FloatArray

    @classmethod
    def bind(
        cls,
        problem: PreparedProblem,
        names: str | Sequence[str],
        *,
        independent: bool = True,
    ) -> _ParameterPlan:
        names = select_names(names, label="response parameters", allow_empty=False)
        if set(names) - set(problem.parameters):
            raise ModelValidationError("response requires distinct declared parameters")
        if independent and any(
            set(r.coefficients) & set(names) for r in problem.model.restrictions
        ):
            raise ModelValidationError(
                "parameter equality requires a feasible reparameterization"
            )
        return cls(problem, names, frozen_array([problem.parameters[n] for n in names]))

    def apply(self, values: FloatArray) -> PreparedProblem:
        values = finite_array(values, ndim=1)
        if values.shape != self.values.shape:
            raise ModelValidationError("parameter value length mismatch")
        return replace(
            self.problem,
            parameters={**self.problem.parameters, **dict(zip(self.names, values))},
        )

    def check_steps(self, h: FloatArray) -> None:
        declared = {p.name: p for p in self.problem.model.parameters}
        for j, n in enumerate(self.names):
            bounds = declared[n].bounds
            if (
                bounds
                and not bounds[0]
                <= self.values[j] - h[j]
                < self.values[j]
                < self.values[j] + h[j]
                <= bounds[1]
            ):
                raise ModelValidationError(
                    "two-sided parameter probe leaves declared bounds"
                )

    def check_interior(self) -> None:
        declared = {p.name: p for p in self.problem.model.parameters}
        for j, n in enumerate(self.names):
            bounds = declared[n].bounds
            if bounds and not bounds[0] < self.values[j] < bounds[1]:
                raise ModelValidationError(
                    "ordinary parameter derivative requires an interior coordinate"
                )

    def check_direction(self, direction: FloatArray, atol: float, rtol: float) -> None:
        by_name = dict(zip(self.names, map(float, direction)))
        for restriction in self.problem.model.restrictions:
            terms = [
                weight * by_name.get(name, 0.0)
                for name, weight in restriction.coefficients.items()
            ]
            if not all(math.isfinite(t) for t in terms):
                raise ModelValidationError(
                    "parameter direction overflows coefficient equalities"
                )
            try:
                residual = math.fsum(terms)
                scale = math.fsum(abs(t) for t in terms)
            except OverflowError as exc:
                raise ModelValidationError(
                    "parameter direction overflows coefficient equalities"
                ) from exc
            if abs(residual) > atol + rtol * scale:
                raise ModelValidationError(
                    "parameter direction is not tangent to coefficient equalities"
                )
