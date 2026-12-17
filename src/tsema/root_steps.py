"""Compute local steps for nonlinear root finding.

The scaled dogleg strategy combines Cauchy and Newton directions within a trust
radius. Model evaluation, iteration control and final residual acceptance are
handled by the simulation service."""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csc_matrix

from .errors import ConvergenceError
from .numerics import FloatArray


def dogleg_step(
    matrix: FloatArray | csc_matrix,
    residual: FloatArray,
    newton: FloatArray,
    *,
    radius: float,
    scales: FloatArray,
    tolerance: FloatArray,
) -> FloatArray:
    """Return a scaled Cauchy/Newton dogleg step within the trust ball.

    The Newton direction must come from an identified square factorization;
    this routine never regularizes a singular model or forms normal equations.
    """
    step = newton / scales
    if np.linalg.norm(step) <= radius:
        return newton
    if isinstance(matrix, csc_matrix):
        scaled = matrix.multiply(scales[None, :]).multiply(1 / tolerance[:, None])
        largest = float(np.max(abs(scaled.data))) if scaled.nnz else 0.0
    else:
        scaled = matrix * scales[None, :] / tolerance[:, None]
        largest = float(np.max(abs(scaled)))
    r = residual / tolerance
    normalizer = max(largest, float(np.max(abs(r))), 1.0)
    scaled = scaled / normalizer
    r = r / normalizer
    gradient = np.asarray(scaled.T @ r).ravel()
    length = float(np.linalg.norm(gradient))
    if not math.isfinite(length) or length == 0:
        raise ConvergenceError("trust-region model has no finite descent direction")
    projected = np.asarray(scaled @ gradient).ravel()
    curvature = float(projected @ projected)
    if curvature == 0:
        return -radius * scales * gradient / length
    cauchy = -gradient * (length**2 / curvature)
    if np.linalg.norm(cauchy) >= radius:
        return -radius * scales * gradient / length
    segment = step - cauchy
    a = float(segment @ segment)
    b = 2 * float(cauchy @ segment)
    c = float(cauchy @ cauchy) - radius**2
    discriminant = math.sqrt(max(0.0, b * b - 4 * a * c))
    fraction = -2 * c / (b + discriminant) if b >= 0 else (-b + discriminant) / (2 * a)
    return scales * (cauchy + fraction * segment)
