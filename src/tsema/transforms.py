"""Transform observed levels into the units used by equations.

ObservationTransform applies level, logarithmic or temporal transformations
and their inverses. Historical values are required explicitly when the selected
transformation depends on earlier observations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .errors import DomainError, ModelValidationError


@dataclass(frozen=True, slots=True)
class ObservationTransform:
    """A dependent-variable transformation with an explicit inverse and required history.

    Parameters
    ----------
    kind : str, optional
        Response map: "identity", "log", "exp", "difference", "percent_change"
        or "log_difference". Default is 'identity'.
    periods : int, optional
        Positive lag for a temporal transform; point transforms require one.
        Default is 1.

    Notes
    -----
    Disturbances and adjustments are additive in the transformed response units.
    Temporal maps use a strictly positive lag; point maps have no history.
    """

    kind: str = "identity"
    periods: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.kind, str)
            or self.kind
            not in {
                "identity",
                "log",
                "exp",
                "difference",
                "percent_change",
                "log_difference",
            }
            or type(self.periods) is not int
            or self.periods < 1
        ):
            raise ModelValidationError("invalid observation transformation or lag")
        if not self.temporal and self.periods != 1:
            raise ModelValidationError("point transformations do not accept a lag")

    @property
    def temporal(self) -> bool:
        """Whether the map depends on a previous observation."""
        return self.kind in {"difference", "percent_change", "log_difference"}

    @property
    def offsets(self) -> tuple[int, ...]:
        """Required historical offsets in the original variable units."""
        return (-self.periods,) if self.temporal else ()

    def apply(
        self, value: float, *, previous: float | None = None, inverse: bool = False
    ) -> float:
        """Map to/from equation units; reject missing or undefined real inputs.

        Parameters
        ----------
        value : float
            Finite scalar value; None denotes an uncalibrated parameter where
            supported.
        previous : float | None, optional
            Required preceding level for a temporal observation transform. Default
            is None.
        inverse : bool, optional
            Map from equation units back to variable levels when True. Default is
            False.

        Returns
        -------
        float
            Value mapped to equation units, or back to levels when inverse is True.
        """
        if isinstance(value, (bool, np.bool_)) or isinstance(
            previous, (bool, np.bool_)
        ):
            raise DomainError(
                "observation transformations require real numbers, not booleans"
            )
        if not math.isfinite(value):
            raise DomainError("observation transformation requires a finite value")
        if self.temporal and (previous is None or not math.isfinite(previous)):
            raise DomainError(
                "temporal observation transformation requires finite history"
            )
        try:
            if self.kind == "identity":
                result = value
            elif self.kind == "log":
                result = math.exp(value) if inverse else math.log(value)
            elif self.kind == "exp":
                result = math.log(value) if inverse else math.exp(value)
            else:
                assert previous is not None
                if self.kind == "difference":
                    result = value + previous if inverse else value - previous
                elif self.kind == "percent_change":
                    if previous == 0:
                        raise DomainError(
                            "percentage transformation requires nonzero history"
                        )
                    result = (
                        previous * (1 + value / 100)
                        if inverse
                        else 100 * (value / previous - 1)
                    )
                else:
                    log_previous = math.log(previous)
                    result = (
                        math.exp(log_previous + value)
                        if inverse
                        else math.log(value) - log_previous
                    )
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise DomainError(
                "observation transformation outside its real domain"
            ) from exc
        if not math.isfinite(result):
            raise DomainError("non-finite observation transformation result")
        return result

    def _observations(
        self,
        current: NDArray[np.float64],
        *,
        previous: NDArray[np.float64] | None = None,
        inverse: bool = False,
    ) -> NDArray[np.float64]:
        """Map aligned vectors to/from equation units on a selected calendar."""
        if not np.all(np.isfinite(current)):
            raise DomainError("observation transformation requires a finite value")
        if self.temporal and (previous is None or not np.all(np.isfinite(previous))):
            raise DomainError(
                "temporal observation transformation requires finite history"
            )
        with np.errstate(
            over="ignore", invalid="ignore", divide="ignore", under="ignore"
        ):
            if self.kind == "identity":
                result = current
            elif self.kind == "log":
                result = np.exp(current) if inverse else np.log(current)
            elif self.kind == "exp":
                result = np.log(current) if inverse else np.exp(current)
            else:
                assert previous is not None
                if self.kind == "difference":
                    result = current + previous if inverse else current - previous
                elif self.kind == "percent_change":
                    if np.any(previous == 0):
                        raise DomainError(
                            "percentage transformation requires nonzero history"
                        )
                    result = (
                        previous * (1 + current / 100)
                        if inverse
                        else 100 * (current / previous - 1)
                    )
                else:
                    result = (
                        np.exp(np.log(previous) + current)
                        if inverse
                        else np.log(current) - np.log(previous)
                    )
        if not np.all(np.isfinite(result)):
            raise DomainError("observation transformation outside its real domain")
        return result

    def _partials(
        self,
        current: NDArray[np.float64],
        *,
        previous: NDArray[np.float64] | None = None,
        previous_active: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Differentiate the dependent-variable transformation with respect to its level."""
        self._observations(current, previous=previous)
        with np.errstate(
            over="ignore", invalid="ignore", divide="ignore", under="ignore"
        ):
            if self.kind in {"identity", "difference"}:
                own = np.ones(len(current))
            elif self.kind in {"log", "log_difference"}:
                own = 1 / current
            elif self.kind == "exp":
                own = np.exp(current)
            else:
                assert previous is not None
                own = 100 / previous
            lag = None
            if self.temporal:
                assert previous is not None
                active = (
                    np.ones(len(current), dtype=bool)
                    if previous_active is None
                    else previous_active
                )
                lag = np.zeros(len(current))
                lag[active] = (
                    -np.ones(np.count_nonzero(active))
                    if self.kind == "difference"
                    else -1 / previous[active]
                    if self.kind == "log_difference"
                    else -100 * (current[active] / previous[active]) / previous[active]
                )
        if not np.isfinite(own).all() or (
            lag is not None and not np.isfinite(lag).all()
        ):
            raise DomainError("non-finite observation transformation derivative")
        return own, lag

    def observations(
        self, values: ArrayLike, *, history: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Transform an observed response vector, with explicit preceding levels.

        Parameters
        ----------
        values : array_like
            Observed values in period order; numeric series use float64 and NaN for
            missing observations.
        history : array_like | None, optional
            Observed variable levels immediately preceding the response, required
            by temporal transforms.

        Returns
        -------
        NDArray[np.float64]
            Transformed observations with explicit temporal history applied.
        """
        raw = np.asarray(values)
        if raw.ndim != 1 or np.iscomplexobj(raw) or raw.dtype.kind == "b":
            raise DomainError("response observations must be a real vector")
        current = np.asarray(raw, dtype=float)
        if self.temporal:
            if history is None:
                raise ModelValidationError(
                    "temporal response needs observation history"
                )
            old = np.asarray(history)
            if (
                old.shape != (self.periods,)
                or np.iscomplexobj(old)
                or old.dtype.kind == "b"
            ):
                raise ModelValidationError(
                    "observation history must match the transform lag"
                )
            combined = np.r_[old.astype(float), current]
            return self._observations(current, previous=combined[: len(current)])
        if history is not None:
            raise ModelValidationError(
                "point response does not use observation history"
            )
        return self._observations(current).copy()
