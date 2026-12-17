"""Factor and solve dense or sparse linear systems.

Reusable LU factors support one or multiple right-hand sides for root solving
and model responses. Backend selection considers system size and a storage
budget; singular factorizations produce an explicit convergence error."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import SuperLU, splu

from .errors import ConvergenceError, ModelValidationError
from .numerics import FloatArray, finite_array


def _sparse_ordering(value: str) -> str:
    """Resolve an explicit column ordering without changing the linear system."""
    choices = {
        "colamd": "COLAMD",
        "natural": "NATURAL",
        "minimum_degree_ata": "MMD_ATA",
        "minimum_degree_at_plus_a": "MMD_AT_PLUS_A",
    }
    if not isinstance(value, str) or value not in choices:
        raise ModelValidationError(f"sparse_ordering must be one of {tuple(choices)}")
    return choices[value]


class LinearFactor(Protocol):
    """Reuse a nonsingular factor for A*x=rhs or A.T*x=rhs (transpose=True)."""

    def solve(self, rhs: FloatArray, *, transpose: bool = False) -> FloatArray: ...

    @property
    def memory_bytes(self) -> int: ...


def _right_hand_side(rhs: FloatArray, size: int, transpose: bool) -> FloatArray:
    if type(transpose) is not bool:
        raise ModelValidationError("transpose must be boolean")
    values = finite_array(rhs)
    if values.ndim not in {1, 2} or values.shape[0] != size:
        raise ModelValidationError("linear right-hand side has incompatible dimensions")
    return values


def _linear_solution(values: FloatArray) -> FloatArray:
    if not np.isfinite(values).all():
        raise ConvergenceError("non-finite linear solution")
    return np.asarray(values, dtype=float)


@dataclass(frozen=True)
class _DenseFactor:
    lu: FloatArray
    pivots: np.ndarray

    @property
    def memory_bytes(self) -> int:
        return self.lu.nbytes + self.pivots.nbytes

    def solve(self, rhs: FloatArray, *, transpose: bool = False) -> FloatArray:
        rhs = _right_hand_side(rhs, self.lu.shape[0], transpose)
        return _linear_solution(
            lu_solve(
                (self.lu, self.pivots), rhs, trans=int(transpose), check_finite=False
            )
        )


@dataclass(frozen=True)
class _SparseFactor:
    factor: SuperLU

    @property
    def memory_bytes(self) -> int:
        return (
            sum(
                a.nbytes
                for m in [self.factor.L, self.factor.U]
                for a in [m.data, m.indices, m.indptr]
            )
            + self.factor.perm_r.nbytes
            + self.factor.perm_c.nbytes
        )

    def solve(self, rhs: FloatArray, *, transpose: bool = False) -> FloatArray:
        rhs = _right_hand_side(rhs, self.factor.shape[0], transpose)
        return _linear_solution(self.factor.solve(rhs, trans="T" if transpose else "N"))


def select_backend(
    size: int, *, backend: str, memory_budget_bytes: int = 256 * 1024 * 1024
) -> str:
    """Auto prefers small dense systems only within a conservative buffer budget."""
    if backend not in {"auto", "dense", "sparse"}:
        raise ModelValidationError("unsupported linear backend")
    return (
        (
            "dense"
            if size <= 64 and 24 * size * size <= memory_budget_bytes
            else "sparse"
        )
        if backend == "auto"
        else backend
    )


def factorize(
    matrix: FloatArray | csc_matrix, *, backend: str, sparse_ordering: str = "colamd"
) -> LinearFactor:
    """Factor a finite square system without forming an inverse.

    sparse_ordering controls column permutations for sparse LU: colamd, natural,
    minimum_degree_ata (the pattern of A.T*A), or minimum_degree_at_plus_a
    (the pattern of A.T+A). Neither option replaces A by those products or
    assumes numerical symmetry. Dense factors ignore this sparse-only option.
    """
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ModelValidationError(
            "linear factorization requires a nonempty square matrix"
        )
    finite_array(matrix if isinstance(matrix, np.ndarray) else matrix.data)
    backend = select_backend(matrix.shape[0], backend=backend)
    ordering = _sparse_ordering(sparse_ordering)
    try:
        if backend == "sparse":
            return _SparseFactor(splu(csc_matrix(matrix), permc_spec=ordering))
        if backend == "dense":
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                lu, pivots = lu_factor(
                    matrix if isinstance(matrix, np.ndarray) else matrix.toarray(),
                    check_finite=False,
                )
            return _DenseFactor(lu, pivots)
    except (RuntimeError, np.linalg.LinAlgError, LinAlgWarning) as exc:
        raise ConvergenceError("singular linear factorization") from exc
    raise ModelValidationError("unsupported linear factorization backend")
