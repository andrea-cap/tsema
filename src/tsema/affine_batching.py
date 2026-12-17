"""Solve many affine scenarios with a reusable factorization.

Eligible models have globally affine, branch-free equations with identity
observation transforms. Input coordinates are labelled by role and period;
each scenario is checked against its original expression and variable domains."""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix

from .errors import ModelValidationError
from .evaluation import _read, _run
from .expressions import (
    Binary,
    Call,
    Constant,
    Expression,
    Offset,
    PolynomialLag,
    Reference,
    Unary,
    is_affine,
    window_bounds,
)
from .interventions import Control
from .linear_solvers import factorize, select_backend
from .numerics import FloatArray
from .simulation import PreparedProblem, SolveResult, SolverOptions

_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
}


class AffineBatch:
    """Run-local exact operator; no mutable workspace is shared between calls."""

    def __init__(self, problem: PreparedProblem, solver: SolverOptions):
        self.problem, self.solver = problem, solver
        self.names = problem.model.endogenous
        self.width = len(self.names)
        self.size = len(problem.index) * self.width
        self.coordinates: list[tuple[str, str, int]] = []
        self._base_values: list[float] = []
        self.lookup: dict[tuple[str, str, int], int] = {}
        self.programs: list[tuple[Any, ...]] = []
        self.nodes = 0
        self._constants: list[float] = []
        self.regimes: list[int] = []
        self.lower = np.tile(
            [
                (problem._variables[n].domain or (-np.inf, np.inf))[0]
                if problem._variables[n].domain
                else -np.inf
                for n in self.names
            ],
            len(problem.index),
        )
        self.upper = np.tile(
            [
                (problem._variables[n].domain or (-np.inf, np.inf))[1]
                if problem._variables[n].domain
                else np.inf
                for n in self.names
            ],
            len(problem.index),
        )
        rows = []
        cols = []
        values = []
        br = []
        bc = []
        bv = []
        for i, period in enumerate(problem.index):
            for j, name in enumerate(self.names):
                row = i * self.width + j
                rows.append(row)
                cols.append(row)
                values.append(1.0)
                fixed = problem.exogenized.get(name)
                active = (
                    fixed is not None
                    and fixed.index.first.ordinal
                    <= period.ordinal
                    <= fixed.index.first.ordinal + len(fixed) - 1
                )
                self.regimes.append(-2 if active else -1)
                if active:
                    assert fixed is not None
                    value = float(fixed.at(period))
                    self.programs.append(("c", value))
                    self._constants.append(value)
                    continue
                eq = problem._equations[name]
                assert eq.expression is not None
                constant, terms, program = self._compile(eq.expression, i, 0)
                # Errors are prepared in equation units and held fixed. Innovation
                # interventions require a separate propagation operator (scalar path).
                disturbance = problem._ar_contributions.get(name)
                additive = disturbance.at(period) if disturbance is not None else 0.0
                key = self._input("adjustment", name, i)
                terms[("u", key)] = terms.get(("u", key), 0.0) + 1.0
                program = ("+", ("+", program, ("u", key)), ("c", additive))
                constant += additive
                self.programs.append(program)
                self._constants.append(constant)
                for (space, k), value in terms.items():
                    if space == "z":
                        rows.append(row)
                        cols.append(k)
                        values.append(-value)
                    else:
                        br.append(row)
                        bc.append(k)
                        bv.append(value)
        self.a = coo_matrix(
            (values, (rows, cols)), shape=(self.size, self.size)
        ).tocsc()
        self.b = coo_matrix(
            (bv, (br, bc)), shape=(self.size, len(self.coordinates))
        ).tocsc()
        self.bases: FloatArray = np.asarray(self._base_values)
        self.constants: FloatArray = np.asarray(self._constants)
        backend = select_backend(
            self.size,
            backend=solver.linear_solver,
            memory_budget_bytes=solver.memory_budget_bytes,
        )
        if (
            backend == "dense"
            and 24 * self.size * self.size > solver.memory_budget_bytes
        ):
            raise ModelValidationError("affine dense factor exceeds memory budget")
        self.factor = factorize(
            self.a, backend=backend, sparse_ordering=solver.sparse_ordering
        )
        self.tolerance = np.tile(
            [
                solver.residual_atol
                + solver.residual_rtol * solver.equation_scales.get(n, 1.0)
                for n in self.names
            ],
            len(problem.index),
        )
        self.memory_bytes = (
            sum(
                a.nbytes
                for m in [self.a, self.b]
                for a in [m.data, m.indices, m.indptr]
            )
            + self.size * 64
            + len(self.coordinates) * 64
            + self.nodes * 128
            + self.factor.memory_bytes
        )

    def _input(self, role: str, name: str, i: int) -> int:
        key = (role, name, i)
        if key not in self.lookup:
            mapping = self.problem.data if role == "exo" else self.problem.adjustments
            value = (
                float(_read(name, mapping, self.problem.index.at(i)))
                if name in mapping
                else 0.0
            )
            if role == "exo" and name not in mapping:
                raise ModelValidationError(f"missing input {name}")
            self.lookup[key] = len(self.coordinates)
            self.coordinates.append(key)
            self._base_values.append(value)
        return self.lookup[key]

    def _compile(
        self, node: Expression, i: int, shift: int
    ) -> tuple[float, dict[tuple[str, int], float], tuple[Any, ...]]:
        self.nodes += 1
        if self.nodes * 128 + self.size * 128 > self.solver.memory_budget_bytes:
            raise ModelValidationError("compiled affine operator exceeds memory budget")
        if isinstance(node, Constant):
            return float(node.value), {}, ("c", float(node.value))
        if isinstance(node, Reference):
            if node.name in self.problem.parameters:
                value = self.problem.parameters[node.name]
                return value, {}, ("c", value)
            k = i + shift
            if (
                node.name in self.names
                and 0 <= k < len(self.problem.index)
                and not (self.problem.mode == "static" and shift < 0)
            ):
                key = ("z", k * self.width + self.names.index(node.name))
                return 0.0, {key: 1.0}, key
            if node.name not in self.names and 0 <= k < len(self.problem.index):
                key = ("u", self._input("exo", node.name, k))
                return 0.0, {key: 1.0}, key
            value = float(
                _read(node.name, self.problem.data, self.problem.index.at(i), shift)
            )
            return value, {}, ("c", value)
        if isinstance(node, Offset):
            return self._compile(node.operand, i, shift + node.steps)
        if isinstance(node, Unary):
            return self._compile(
                Binary(
                    "*", Constant(-1.0 if node.operator == "-" else 1.0), node.operand
                ),
                i,
                shift,
            )
        if isinstance(node, PolynomialLag):
            weights = node.basis.expand(self.problem.parameters)
            tree: Expression = Constant(0.0)
            for lag, weight in enumerate(weights):
                tree = Binary(
                    "+",
                    tree,
                    Binary("*", Constant(float(weight)), Offset(node.operand, -lag)),
                )
            constant, terms, _ = self._compile(tree, i, shift)
            programs = tuple(
                ("*", ("c", float(w)), self._compile(node.operand, i, shift - j)[2])
                for j, w in enumerate(weights)
            )
            return constant, terms, ("sum", programs)
        if isinstance(node, Call) and node.name in {"window_sum", "window_mean"}:
            first, last = window_bounds(node)
            tree = Constant(0.0)
            for lag in range(first, last + 1):
                tree = Binary("+", tree, Offset(node.arguments[0], lag))
            if node.name == "window_mean":
                tree = Binary("/", tree, Constant(last - first + 1))
            constant, terms, _ = self._compile(tree, i, shift)
            divisor = last - first + 1 if node.name == "window_mean" else 1
            programs = tuple(
                (
                    "/",
                    self._compile(node.arguments[0], i, shift + j)[2],
                    ("c", float(divisor)),
                )
                for j in range(first, last + 1)
            )
            return constant, terms, ("sum", programs)
        if isinstance(node, Binary):
            a, x, px = self._compile(node.left, i, shift)
            b, y, py = self._compile(node.right, i, shift)
            if node.operator in {"+", "-"}:
                sign = 1 if node.operator == "+" else -1
                terms = x.copy()
                for coefficient, v in y.items():
                    terms[coefficient] = terms.get(coefficient, 0.0) + sign * v
                return a + sign * b, terms, (node.operator, px, py)
            if node.operator == "*":
                if x and y:
                    raise ModelValidationError("non-affine product")
                terms = {k: v * (b if x else a) for k, v in (x or y).items()}
                return a * b, terms, ("*", px, py)
            if node.operator == "/" and not y and b != 0:
                return a / b, {k: v / b for k, v in x.items()}, ("/", px, py)
            if node.operator == "**" and not y and b in (0.0, 1.0):
                return (
                    (a if b else 1.0),
                    {k: v if b else 0.0 for k, v in x.items()},
                    ("**", px, py),
                )
        value = float(_run(node, self.problem.parameters, None))
        return value, {}, ("c", value)

    def _evaluate(
        self, program: tuple[Any, ...], points: FloatArray, inputs: FloatArray
    ) -> Any:
        op = program[0]
        if op == "sum":
            total = np.zeros(points.shape[1])
            correction = np.zeros_like(total)
            for part in program[1]:
                value = self._evaluate(part, points, inputs)
                updated = total + value
                correction += np.where(
                    abs(total) >= abs(value),
                    (total - updated) + value,
                    (value - updated) + total,
                )
                total = updated
            return total + correction
        if op == "c":
            return program[1]
        if op == "z":
            return points[program[1]]
        if op == "u":
            return inputs[program[1]]
        return _OPS[op](
            self._evaluate(program[1], points, inputs),
            self._evaluate(program[2], points, inputs),
        )

    def inputs(self, count: int) -> FloatArray:
        return np.repeat(self.bases[:, None], count, axis=1)

    def column(self, control: Control) -> int | None:
        i = self.problem.index.position(control.period)
        return self.lookup.get((control.role, control.name, i))

    def solve(self, inputs: FloatArray) -> tuple[FloatArray, NDArray[np.bool_]]:
        with np.errstate(over="ignore", invalid="ignore"):
            rhs = self.constants[:, None] + self.b @ inputs
        finite = np.all(np.isfinite(rhs), axis=0)
        points = np.full_like(rhs, np.nan)
        if np.any(finite):
            points[:, finite] = self.factor.solve(rhs[:, finite])
        if points.ndim == 1:
            points = points[:, None]
        valid = (
            np.all(np.isfinite(points), axis=0)
            & np.all(
                (points >= self.lower[:, None]) & (points <= self.upper[:, None]),
                axis=0,
            )
            & np.all(np.isfinite(inputs), axis=0)
        )
        # Evaluate original trees in their original operation order, not A*x-rhs.
        residuals = np.empty_like(points)
        for row, program in enumerate(self.programs):
            residual = points[row] - self._evaluate(program, points, inputs)
            residuals[row] = residual
            valid &= np.isfinite(residual) & (abs(residual) <= self.tolerance[row])
        self.residuals = residuals
        return points, valid

    def result(self, point: FloatArray, residual: FloatArray) -> SolveResult:
        from .dataset import Dataset
        from .series import Series
        from .simulation import SolveResult

        trajectory = Dataset(
            {
                name: Series(
                    point.reshape(len(self.problem.index), -1)[:, j],
                    index=self.problem.index,
                )
                for j, name in enumerate(self.names)
            }
        )
        norm = float(np.max(abs(residual) / self.tolerance))
        return SolveResult(
            trajectory,
            residual,
            tuple(self.regimes),
            True,
            1,
            "exact affine batch; original trees verified independently",
            (norm,),
            {
                "equation_evaluations": self.size,
                "residual_evaluations": 1,
                "jacobian_evaluations": 0,
                "factorizations": 0,
            },
            self.solver,
            self.problem.parameters,
            self.problem.mode,
        )


def affine_batch(problem: PreparedProblem, solver: SolverOptions) -> AffineBatch | None:
    variables = {v.name for v in problem.model.variables}
    if any(
        eq.branches
        or eq.observation_transform.kind != "identity"
        or eq.expression is None
        or not is_affine(eq.expression, variables)
        for eq in problem.model.equations
    ):
        return None
    if solver.method != "newton":
        return None
    return AffineBatch(problem, solver)
