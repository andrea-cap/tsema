"""Solve a model along a declared sequence of parameter configurations.

Each stage uses the preceding accepted trajectory as its initial guess. The
path is explicit, and every stage uses the same root solver and acceptance
criteria as an individual simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .errors import ModelValidationError
from .evaluation import Value
from .simulation import PreparedProblem, SolveResult, SolverOptions, solve


@dataclass(frozen=True, slots=True)
class ContinuationResult:
    """Ordered stage results; an unsuccessful stage stops the declared path.

    Attributes
    ----------
    stages : tuple[SolveResult, ...]
        Solved continuation stages up to and including a returned failure.
    requested_stages : int
        Number of stages declared in the continuation path.

    Notes
    -----
    No interpolation, stage insertion or path extrapolation is performed.
    Every result retains the complete parameter configuration used at its stage.
    """

    stages: tuple[SolveResult, ...]
    requested_stages: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "stages", tuple(self.stages))

    @property
    def success(self) -> bool:
        """Whether every declared stage satisfied the declared residual tolerances."""
        return len(self.stages) == self.requested_stages and all(
            stage.success for stage in self.stages
        )


def solve_path(
    problem: PreparedProblem,
    parameter_path: Sequence[Mapping[str, float]],
    *,
    solver: SolverOptions = SolverOptions(),
    initial: Mapping[str, Value] | None = None,
    failure: str = "raise",
    max_stages: int = 1000,
) -> ContinuationResult:
    """Warm-start each explicit parameter stage from the preceding accepted root.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    parameter_path : Sequence[Mapping[str, float]]
        Complete parameter mappings, in the declared continuation order.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    failure : str, optional
        Failure policy: "raise" or "return". Returned failures remain marked
        unsuccessful. Default is 'raise'.
    max_stages : int, optional
        Maximum number of declared continuation stages. Default is 1000.

    Returns
    -------
    ContinuationResult
        Ordered stage results and the complete requested stage count.

    Notes
    -----
    Every stage supplies all model parameters and obeys their bounds/equalities.
    Root/domain/regime checks are exactly those of solve; this is not a global
    root guarantee or stochastic expectation solver. failure='return' retains
    an unsuccessful solver result and stops; invalid inputs/domain errors still
    raise, just as in solve. max_stages bounds the number of complete solves.
    """
    if (
        type(max_stages) is not int
        or max_stages < 1
        or failure not in {"raise", "return"}
    ):
        raise ModelValidationError("invalid continuation stage budget/failure policy")
    if not parameter_path or len(parameter_path) > max_stages:
        raise ModelValidationError(
            "provide a nonempty parameter path within max_stages"
        )
    # Validate the complete path before performing numerical work.
    problems = tuple(
        replace(problem, parameters=dict(values)) for values in parameter_path
    )
    stages = []
    guess = initial
    for stage in problems:
        result = solve(stage, solver=solver, initial=guess, failure=failure)
        stages.append(result)
        if not result.success:
            break
        guess = result.trajectory
    return ContinuationResult(tuple(stages), len(problems))
