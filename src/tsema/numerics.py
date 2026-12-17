"""Numerical building blocks for estimation and time-series calculations.

The helpers validate finite arrays, preserve read-only result storage, check
rank and stationarity, and perform shared filtering and summation operations.
They operate on arrays without application or file-format state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .errors import DomainError, IdentificationError

type FloatArray = NDArray[np.float64]


def _valid_tolerance(value: object, *, positive: bool = False) -> bool:
    """Accept finite real tolerances, excluding boolean and overflowing inputs."""
    try:
        if isinstance(value, bool) or not isinstance(value, Real):
            return False
        number = float(value)
        return math.isfinite(number) and (number > 0 if positive else number >= 0)
    except (OverflowError, ValueError, TypeError):
        return False


def frozen_array(value: ArrayLike) -> FloatArray:
    """Own a truly read-only float64 buffer for a result snapshot."""
    array = np.asarray(value, dtype=float)
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


def finite_array(value: ArrayLike, *, ndim: int | None = None) -> FloatArray:
    """Validate real finite numeric input, without silently dropping observations."""
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise DomainError("real numeric arrays required")
    array = np.asarray(value, dtype=float)
    if (ndim is not None and array.ndim != ndim) or not np.all(np.isfinite(array)):
        raise DomainError("wrong dimensionality or non-finite numeric input")
    return array


def rank(matrix: FloatArray, rtol: float | None = None) -> int:
    """Compute SVD rank with a relative, shape-aware threshold."""
    if not matrix.size:
        return 0
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = max(matrix.shape) * np.finfo(float).eps if rtol is None else rtol
    return int(np.count_nonzero(singular > threshold * singular[0]))


def ar_filter(values: FloatArray, coefficients: FloatArray) -> FloatArray:
    """Apply an AR filter and trim its conditioning rows, preserving column axes."""
    order = len(coefficients)
    result = values[order:].copy()
    for j, weight in enumerate(coefficients, 1):
        result -= weight * values[order - j : len(values) - j]
    return result


def stationary_ar(coefficients: FloatArray, margin: float) -> bool:
    """Check a supplied positive root margin for a finite AR coefficient vector."""
    roots = np.polynomial.polynomial.polyroots(np.r_[1, -coefficients])
    return bool(np.all(np.abs(roots) > 1 + margin))


def instrument_basis(instruments: FloatArray, rtol: float | None = None) -> FloatArray:
    """Return the orthonormal span of an identified instrument matrix."""
    if rank(instruments, rtol) != instruments.shape[1]:
        raise IdentificationError("instruments are rank deficient")
    return np.linalg.qr(instruments, mode="reduced")[0]


def identified_lstsq(
    matrix: FloatArray, rhs: FloatArray, rtol: float | None = None
) -> FloatArray:
    """Solve a full-column-rank least-squares problem using SVD factors."""
    if rank(matrix, rtol) != matrix.shape[1]:
        raise IdentificationError("design is not full column rank")
    return np.asarray(np.linalg.lstsq(matrix, rhs, rcond=rtol)[0], dtype=float)


def window_sums(
    source: FloatArray,
    width: int,
    *,
    method: str,
    cancellation_rtol: float,
    require_complete: bool = False,
) -> tuple[FloatArray, np.ndarray]:
    """Sum contiguous windows with conservative screening and exact missing counts.

    Prefix sums reset in overlapping blocks to limit both accumulated roundoff
    and workspace. Extended precision is an optimization, never a requirement:
    a bound on prefix/difference error triggers math.fsum when needed. Worst
    case work remains O(n*width) for adversarial cancellation. Direct convolution
    is retained for small windows and explicit reproducibility choices.
    """
    finite = ~np.isnan(source)
    clean = np.where(finite, source, 0.0)
    counts = np.r_[0, np.cumsum(finite, dtype=np.int64)]
    count = counts[width:] - counts[:-width]
    if method == "direct":
        with np.errstate(over="ignore", invalid="ignore"):
            total = np.convolve(clean, np.ones(width), mode="valid")
        flagged = ~np.isfinite(total)
        if np.any(clean > 0) and np.any(clean < 0):
            with np.errstate(over="ignore", invalid="ignore"):
                magnitude = np.convolve(abs(clean), np.ones(width), mode="valid")
            threshold = max(cancellation_rtol, 8 * width * np.finfo(float).eps)
            flagged |= (magnitude > 0) & (abs(total) <= threshold * magnitude)
    else:
        length = len(source) - width + 1
        total = np.empty(length)
        flagged = np.zeros(length, dtype=bool)
        block = max(4096, width)
        eps = np.finfo(np.longdouble).eps
        for first in range(0, length, block):
            last = min(length, first + block)
            values = clean[first : last + width - 1]
            with np.errstate(over="ignore", invalid="ignore"):
                prefix = np.r_[np.longdouble(0), np.cumsum(values, dtype=np.longdouble)]
                magnitude = np.r_[
                    np.longdouble(0), np.cumsum(abs(values), dtype=np.longdouble)
                ]
                difference = prefix[width:] - prefix[:-width]
                # Standard gamma_n bounds for value/magnitude prefixes,
                # subtraction, and final float64 rounding.
                gamma = (len(values) + 2) * eps
                bound = (
                    gamma / (1 - gamma) ** 2 * (magnitude[width:] + magnitude[:-width])
                )
                bound += (eps + np.finfo(float).eps) * abs(difference)
                total[first:last] = difference
                window_magnitude = magnitude[width:] - magnitude[:-width]
                threshold = cancellation_rtol * window_magnitude
                local = (
                    (~np.isfinite(difference))
                    | (bound > threshold)
                    | ((window_magnitude > 0) & (abs(difference) <= threshold))
                )
                flagged[first:last] = local
    needed = count == width if require_complete else count > 0
    total[~needed] = 0.0
    for j in np.flatnonzero(flagged & needed):
        try:
            total[j] = math.fsum(float(v) for v in clean[j : j + width])
        except OverflowError as exc:
            raise DomainError("rolling sum exceeds finite numeric range") from exc
    if np.any(~np.isfinite(total)):
        raise DomainError("rolling sum exceeds finite numeric range")
    return total, count


@dataclass(frozen=True, slots=True)
class TestStatistic:
    """A labelled test statistic with explicit reference distribution.

    Attributes
    ----------
    statistic : float
        Computed test statistic.
    pvalue : float
        Tail probability under the stated reference distribution; NaN when
        unavailable. Inspect reference for the test status.
    reference : str
        Statistical reference distribution and interpretation.
    degrees : tuple[int, ...]
        Degrees of freedom of the stated reference distribution.
    """

    statistic: float
    pvalue: float
    reference: str
    degrees: tuple[int, ...]
