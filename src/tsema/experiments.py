"""Simulate data scenarios and stochastic model experiments.

Experiments accept explicit draws or an explicit NumPy random generator, report
failures, and accumulate moments with optional trajectory retention. Affine
models can use bounded batches while preserving per-scenario residual checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .dataset import Dataset, Scenario
from .errors import DomainError, ModelValidationError, ResourceLimitError, TsemaError
from .evaluation import Value
from .numerics import FloatArray, finite_array, frozen_array
from .series import Series
from .simulation import (
    PreparedProblem,
    SolveResult,
    SolverOptions,
    _affine_context,
    _InitialGuesses,
    solve,
)

if TYPE_CHECKING:
    from .tables import ResultTable


def solve_scenarios(
    problem: PreparedProblem,
    scenarios: Mapping[str, Scenario],
    *,
    solver: SolverOptions = SolverOptions(),
    failure: str = "raise",
    initial: Mapping[str, Value] | None = None,
    warm_start: bool = False,
) -> Mapping[str, SolveResult]:
    """Solve data scenarios independently with an optional common initial guess.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    scenarios : Mapping[str, Scenario]
        Named data scenarios in the intended execution order.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    failure : str, optional
        Failure policy: "raise" or "return". Returned failures remain marked
        unsuccessful. Default is 'raise'.
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    warm_start : bool, optional
        Use the last successful root to initialize the next ordered scenario or
        realization. False keeps starts independent. Default is False.

    Returns
    -------
    Mapping[str, SolveResult]
        Scenario-to-result mapping in the requested execution order.

    Notes
    -----
    Initial guesses are separate from observations and are not passed from the
    preceding scenario by default. With warm_start=True, the last accepted solution
    initializes the next scenario in mapping iteration order; failures do not
    replace it. This can change root selection in models with multiple equilibria.
    Every scenario retains its own residual acceptance.
    """
    starts = _InitialGuesses(initial, warm_start)
    if not all(isinstance(v, Series) for v in problem.data.values()):
        raise ModelValidationError(
            "data scenarios require Series-valued Dataset inputs"
        )
    data = Dataset({k: v for k, v in problem.data.items() if isinstance(v, Series)})
    results = {}
    for name, scenario in scenarios.items():
        result = solve(
            replace(problem, data=data.apply_scenario(scenario)),
            solver=solver,
            failure=failure,
            initial=starts.guess,
        )
        starts.accept(result)
        results[name] = result
    return MappingProxyType(results)


@dataclass(frozen=True, slots=True)
class ShockSpec:
    """Explicit channels and roles for additive exogenous/equation-unit shocks.

    Parameters
    ----------
    names : tuple[str, ...]
        Ordered selected names; duplicates are rejected.
    role : str
        Additive shock role: "exo", equation "adjustment" or AR
        "innovation".

    """

    names: tuple[str, ...]
    role: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        if (
            self.role not in {"exo", "adjustment", "innovation"}
            or not self.names
            or len(set(self.names)) != len(self.names)
        ):
            raise ModelValidationError(
                "shock channels must be unique and have an explicit role"
            )


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Streaming moments conditional on explicitly reported successful samples.

    Attributes
    ----------
    baseline : SolveResult
        Accepted model solution at the unperturbed inputs and parameters.
    mean : ndarray
        Sample mean in period-major, then endogenous-variable order.
    covariance : ndarray | None
        Covariance matrix in the declared coordinate order.
    successful : int
        Number of successful realizations included in the summaries.
    failures : Mapping[int, str]
        Failed sample indices and their diagnostic messages; failed samples are
        excluded from reported moments.
    trajectories : tuple[Dataset, ...]
        Retained successful paths in sample order, empty when retention is
        disabled.
    covariance_rounding_tolerance : float
        Effective tolerance for covariance roundoff diagnostics.
    provenance : Mapping[str, str]
        Recorded input, random-generation or numerical-method information.

    Notes
    -----
    Vector order is period-major then model endogenous declaration order.
    Baseline is separate and excluded from summaries. Covariance is sample
    covariance with divisor successes-1, or NaN with fewer than two successes.
    """

    baseline: SolveResult
    mean: FloatArray
    covariance: FloatArray | None
    successful: int
    failures: Mapping[int, str]
    trajectories: tuple[Dataset, ...]
    covariance_rounding_tolerance: float
    provenance: Mapping[str, str] = field(default_factory=dict)
    _variance: FloatArray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))
        object.__setattr__(self, "mean", frozen_array(self.mean))
        if self.covariance is not None:
            object.__setattr__(self, "covariance", frozen_array(self.covariance))
        if self._variance is not None:
            object.__setattr__(self, "_variance", frozen_array(self._variance))
        if self._variance is None and self.covariance is None:
            raise ModelValidationError(
                "experiment requires full covariance or variances"
            )
        object.__setattr__(self, "failures", MappingProxyType(dict(self.failures)))

    def quantiles(
        self,
        probabilities: tuple[float, ...] = (0.05, 0.5, 0.95),
        *,
        memory_budget_bytes: int = 256 * 1024**2,
    ) -> ResultTable:
        """Summarize pointwise empirical quantiles of retained successful paths.

        Parameters
        ----------
        probabilities : tuple[float, ...], optional
            Unique quantile probabilities in [0, 1]. Default is (0.05, 0.5, 0.95).

        memory_budget_bytes : int, optional
            Planned stack and interpolation workspace budget, excluding retained
            paths and Python table rows. Default is 256 MiB.

        Returns
        -------
        ResultTable
            Period, variable, probability and value, with success/failure counts.
            Metadata identifies the perturbed channels and fixed quantities.

        Notes
        -----
        Requires run_experiment(retain=True) and at least one successful path.
        Quantiles use NumPy's linear interpolation and exclude failed replications.
        They are pointwise conditional simulation summaries, not simultaneous
        bands, parameter confidence intervals or automatically calibrated forecasts.
        Failures can select the retained distribution; inspect their diagnostics.
        """
        from .tables import ResultTable

        if not self.successful or len(self.trajectories) != self.successful:
            raise ModelValidationError(
                "quantiles require retained successful trajectories; use retain=True"
            )
        if (
            not probabilities
            or any(
                isinstance(p, bool) or not np.isfinite(p) or not 0 <= p <= 1
                for p in probabilities
            )
            or len(set(probabilities)) != len(probabilities)
        ):
            raise ModelValidationError(
                "probabilities must be unique finite values in [0,1]"
            )
        if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
            raise ModelValidationError("memory_budget_bytes must be a positive integer")
        largest = max((len(s) for s in self.baseline.trajectory.values()), default=0)
        required = 8 * largest * (2 * self.successful + len(probabilities))
        if required > memory_budget_bytes:
            raise ResourceLimitError(
                "quantile numerical workspace exceeds memory budget"
            )
        rows = []
        for name, reference in self.baseline.trajectory.items():
            values = np.stack([path[name].values for path in self.trajectories])
            summaries = np.quantile(values, probabilities, axis=0, method="linear")
            for j, period in enumerate(reference.index):
                for i, probability in enumerate(probabilities):
                    rows.append(
                        (
                            period,
                            name,
                            probability,
                            float(summaries[i, j]),
                            self.successful,
                            len(self.failures),
                        )
                    )
        return ResultTable(
            ("period", "variable", "probability", "value", "successful", "failed"),
            tuple(rows),
            {
                "uncertainty_channels": self.provenance.get("channels", "unspecified"),
                "fixed": "parameters, initial observations, terminal conditions and model structure",
                "interpretation": "pointwise quantiles conditional on successful simulations",
                "successful": self.successful,
                "failed": len(self.failures),
            },
        )

    @property
    def variance(self) -> FloatArray:
        """Pointwise sample variances, available without a quadratic-size matrix."""
        if self._variance is not None:
            return self._variance
        assert self.covariance is not None
        return frozen_array(np.diag(self.covariance))


def _shock_problem(
    problem: PreparedProblem, specification: ShockSpec, values: FloatArray
) -> PreparedProblem:
    """Create a new immutable problem, preserving role-specific original inputs."""
    original_mapping = {
        "exo": problem.data,
        "adjustment": problem.adjustments,
        "innovation": problem.innovations,
    }[specification.role]
    mapping = dict(original_mapping)
    allowed = (
        {v.name for v in problem.model.variables if v.role == "exo"}
        if specification.role == "exo"
        else set(problem.model.endogenous)
    )
    if set(specification.names) - allowed:
        raise ModelValidationError("shock names do not match their declared role")
    for j, name in enumerate(specification.names):
        original = mapping.get(name, 0.0)
        base = (
            np.array([original.at(p) for p in problem.index])
            if isinstance(original, Series)
            else np.full(problem.index.length, original)
        )
        domain = (
            problem._variables[name].domain if specification.role == "exo" else None
        )
        if domain is not None and not np.all(
            (base + values[:, j] >= domain[0]) & (base + values[:, j] <= domain[1])
        ):
            raise DomainError("shock is outside its variable domain")
        changed = Series(base + values[:, j], index=problem.index)
        # Retain historical/terminal input observations outside the shock horizon.
        if isinstance(original, Series):
            from .operations import merge

            changed = merge(original, changed, overlap="right")
        mapping[name] = changed
    if specification.role == "exo":
        return replace(problem, data=mapping)
    if specification.role == "innovation":
        return replace(problem, innovations=mapping)
    return replace(problem, adjustments=mapping)


def run_experiment(
    problem: PreparedProblem,
    *,
    shocks: ShockSpec | tuple[ShockSpec, ...] | Mapping[str, tuple[str, ...]],
    samples: int,
    rng: np.random.Generator | None = None,
    covariance: ArrayLike | None = None,
    draws: ArrayLike | None = None,
    solver: SolverOptions = SolverOptions(),
    initial: Mapping[str, Value] | None = None,
    warm_start: bool = False,
    failure: str = "raise",
    retain: bool = False,
    execution: str = "auto",
    batch_size: int = 64,
    covariance_atol: float = 1e-12,
    covariance_rtol: float = 1e-10,
    psd_rtol: float = 100 * np.finfo(float).eps,
    covariance_mode: str = "full",
    memory_budget_bytes: int = 256 * 1024 * 1024,
) -> ExperimentResult:
    """Run explicit shocks or joint-normal draws with streaming mean/covariance.

    Parameters
    ----------
    problem : PreparedProblem
        Prepared model, observations, parameter values and explicit solution
        horizon.
    shocks : ShockSpec | tuple[ShockSpec, ...] | Mapping[str, tuple[str, ...]]
        Explicit shock declarations or role-to-channel-tuples mapping, for example
        {"exo": ("in",)}. Roles are exo, adjustment and innovation.
        Mapping and tuple order determine the channel/covariance coordinates.
    samples : int
        Positive number of realizations to generate.
    rng : numpy.random.Generator | None, optional
        Explicit NumPy Generator. Its state advances when draws are generated.
        Default is None.
    covariance : array_like | None, optional
        Covariance matrix in the declared coordinate order. Default is None.
    draws : array_like | None, optional
        Explicit additive shocks with shape (samples, periods, channels), in
        ShockSpec channel order. Default is None.
    solver : SolverOptions, optional
        Root-solver settings, including residual tolerances and derivative policy.
        Default is SolverOptions().
    initial : Mapping[str, Value] | None, optional
        Explicit initial numerical values. They do not replace observed history
        or calibrated parameters. Default is None.
    warm_start : bool, optional
        Use the last successful root to initialize the next ordered scenario or
        realization. False keeps starts independent. Default is False.
    failure : str, optional
        Use "raise" to stop at the first failed realization or "collect" to
        record failures and summarize successful paths. Default is "raise".
    retain : bool, optional
        Retain every successful trajectory instead of summaries alone. Default
        is False.
    execution : str, optional
        Execution policy: "auto", "scalar" or "batch". Explicit batch mode
        requires structural eligibility. Default is 'auto'.
    batch_size : int, optional
        Maximum number of columns or realizations processed in one numerical
        workspace. Default is 64.
    covariance_atol : float, optional
        Absolute tolerance for covariance symmetry and numerical validation.
        Default is 1e-12.
    covariance_rtol : float, optional
        Relative tolerance for covariance symmetry checks. Default is 1e-10.
    psd_rtol : float, optional
        Relative tolerance for accepting roundoff-sized negative covariance
        eigenvalues. Default is 100 * np.finfo(float).eps.
    covariance_mode : str, optional
        Retain "full" covariance or only "diagonal" pointwise variances.
        Default is 'full'.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.

    Returns
    -------
    ExperimentResult
        Conditional sample moments, counts, diagnostics and optionally retained
        paths.

    Notes
    -----
    Explicit draws have shape (samples, periods, channels) and define their own
    dependence. Generated draws use an explicit Generator and independent time
    innovations with the supplied channel covariance. initial supplies a fixed
    guess separately from observations for the baseline and every sample.
    It selects scalar execution; explicit batch execution rejects initial guesses.
    By default every sample starts independently. warm_start=True explicitly
    starts the first sample at the baseline root and later samples at the last
    accepted solution, in draw order. Failed solves do not replace that root. This
    selects scalar execution and may change root selection or order dependence.
    The effective choice is recorded in result.provenance["warm_start"].
    """
    if (
        execution not in {"auto", "scalar", "batch"}
        or type(batch_size) is not int
        or batch_size < 1
        or not np.isfinite(covariance_atol + covariance_rtol + psd_rtol)
        or min(covariance_atol, covariance_rtol, psd_rtol) < 0
    ):
        raise ModelValidationError(
            "invalid execution, batch size or covariance tolerance"
        )
    if covariance_mode not in {"full", "diagonal"}:
        raise ModelValidationError("covariance_mode must be full or diagonal")
    if type(samples) is not int or samples < 1 or failure not in {"raise", "collect"}:
        raise ModelValidationError("invalid sample count/failure policy")
    if isinstance(shocks, Mapping):
        if any(
            not isinstance(names, tuple) or any(not isinstance(n, str) for n in names)
            for names in shocks.values()
        ):
            raise ModelValidationError(
                "shock mapping values must be tuples of channel names"
            )
        specifications = tuple(ShockSpec(names, role) for role, names in shocks.items())
    else:
        specifications = (shocks,) if isinstance(shocks, ShockSpec) else tuple(shocks)
    if not specifications or any(not isinstance(s, ShockSpec) for s in specifications):
        raise ModelValidationError("provide one or more ShockSpec objects")
    channels = [(s.role, name) for s in specifications for name in s.names]
    if len(set(channels)) != len(channels):
        raise ModelValidationError("shock role/name pairs must be unique")
    for role, name in channels:
        allowed = (
            {v.name for v in problem.model.variables if v.role == "exo"}
            if role == "exo"
            else set(problem.model.endogenous)
        )
        if name not in allowed:
            raise ModelValidationError("shock name does not match its role")
    n, k = problem.index.length, len(channels)
    size = n * len(problem.model.endogenous)
    moment_size = size * size if covariance_mode == "full" else size
    required = (moment_size + 3 * size + (samples * size if retain else 0)) * 8
    if memory_budget_bytes < required:
        raise ModelValidationError("experiment result exceeds explicit memory budget")
    explicit = None if draws is None else finite_array(draws, ndim=3)
    tolerance = 0.0
    factor = np.empty((0, 0))
    if explicit is not None:
        if (
            explicit.shape != (samples, n, k)
            or covariance is not None
            or rng is not None
        ):
            raise ModelValidationError(
                "explicit draws require exact shape and no distribution arguments"
            )
    else:
        if not isinstance(rng, np.random.Generator) or covariance is None:
            raise ModelValidationError(
                "generated shocks require explicit NumPy Generator and covariance"
            )
        matrix = finite_array(covariance, ndim=2)
        if matrix.shape != (k, k) or not np.allclose(
            matrix, matrix.T, atol=covariance_atol, rtol=covariance_rtol
        ):
            raise ModelValidationError(
                "covariance must be symmetric with channel dimensions"
            )
        eigenvalues, eigenvectors = np.linalg.eigh((matrix + matrix.T) / 2)
        tolerance = psd_rtol * max(
            float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny
        )
        if eigenvalues.min() < -tolerance:
            raise ModelValidationError("covariance is not positive semidefinite")
        factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    provenance = {
        "numpy_version": np.__version__,
        "channels": json.dumps(channels),
        "samples": str(samples),
        "input": "explicit draws" if explicit is not None else "generator",
        "covariance_mode": covariance_mode,
    }
    if explicit is not None:
        provenance["draws_sha256"] = hashlib.sha256(explicit.tobytes()).hexdigest()
    else:
        assert rng is not None
        provenance["generator"] = type(rng.bit_generator).__name__
        provenance["state_before"] = json.dumps(
            rng.bit_generator.state, default=lambda value: value.tolist()
        )
    starts = _InitialGuesses(initial, warm_start)
    if (initial is not None or warm_start) and execution == "batch":
        raise ModelValidationError(
            "explicit initialization/warm_start requires scalar experiment execution"
        )
    baseline = solve(problem, solver=solver, initial=starts.guess)
    starts.accept(baseline)
    provenance["warm_start"] = str(warm_start).lower()
    batch = None
    if (
        initial is None
        and not warm_start
        and execution != "scalar"
        and all(role != "innovation" for role, _ in channels)
    ):
        from .affine_batching import affine_batch

        try:
            batch = affine_batch(
                problem,
                replace(
                    solver,
                    memory_budget_bytes=min(
                        solver.memory_budget_bytes, memory_budget_bytes - required
                    ),
                ),
            )
        except TsemaError:
            if execution == "batch":
                raise
    if execution == "batch" and batch is None:
        raise ModelValidationError(
            "batch requires a globally affine identity system and supported shock roles"
        )
    width = batch_size
    if batch is not None:
        available = memory_budget_bytes - required - batch.memory_bytes
        width = min(
            batch_size, available // max(1, 8 * (6 * size + 3 * len(batch.coordinates)))
        )
        if width < 1:
            if execution == "batch":
                raise ModelValidationError("batch workspace exceeds memory budget")
            batch = None
    provenance["execution"] = "batch" if batch is not None else "scalar"
    provenance["batch_size"] = str(width if batch is not None else 1)
    affine = (
        _affine_context(problem, solver, baseline)
        if batch is None and initial is None and not warm_start
        else None
    )
    domain_channels = {}
    for j, (role, name) in enumerate(channels):
        domain = problem._variables[name].domain if role == "exo" else None
        if domain is not None:
            original = problem.data.get(name, 0.0)
            original_values = (
                np.asarray([original.at(p) for p in problem.index])
                if isinstance(original, Series)
                else np.full(n, original)
            )
            domain_channels[j] = (original_values, domain)
    block = None
    valid = None
    block_draws = None
    mean = np.zeros(size)
    moment = np.zeros((size, size) if covariance_mode == "full" else size)
    errors: dict[int, str] = {}
    paths = []
    successful = 0
    for i in range(samples):
        if batch is not None:
            if i % width == 0:
                if explicit is None:
                    assert rng is not None
                length = min(width, samples - i)
                if explicit is not None:
                    block_draws = explicit[i : i + length]
                else:
                    assert rng is not None
                    block_draws = rng.standard_normal((length, n, k)) @ factor.T
                inputs = batch.inputs(length)
                for j, (role, name) in enumerate(channels):
                    for t in range(n):
                        col = batch.lookup.get((role, name, t))
                        if col is not None:
                            inputs[col] += block_draws[:, t, j]
                block, valid = batch.solve(inputs)
                for j, (original_values, domain) in domain_channels.items():
                    values = block_draws[:, :, j] + original_values
                    valid &= np.all(
                        (values >= domain[0]) & (values <= domain[1]), axis=1
                    )
            assert block_draws is not None
            draw = block_draws[i % width]
        elif explicit is not None:
            draw = explicit[i]
        else:
            assert rng is not None
            draw = rng.standard_normal((n, k)) @ factor.T
        if (
            batch is not None
            and valid is not None
            and block is not None
            and valid[i % width]
        ):
            values = block[:, i % width]
            successful += 1
            delta = values - mean
            mean += delta / successful
            moment += (
                np.outer(delta, values - mean)
                if covariance_mode == "full"
                else delta * (values - mean)
            )
            if retain:
                from .dataset import Dataset

                paths.append(
                    Dataset(
                        {
                            name: Series(
                                values.reshape(n, -1)[:, j], index=problem.index
                            )
                            for j, name in enumerate(problem.model.endogenous)
                        }
                    )
                )
            continue
        try:
            changed = problem
            offset = 0
            for specification in specifications:
                stop = offset + len(specification.names)
                changed = _shock_problem(changed, specification, draw[:, offset:stop])
                offset = stop
            result = (
                affine.solve(changed)
                if affine is not None
                else solve(changed, solver=solver, initial=starts.guess)
            )
        except TsemaError as exc:
            if failure == "raise":
                raise
            errors[i] = str(exc)
            continue
        starts.accept(result)
        values = np.column_stack(
            [result.trajectory[name].values for name in problem.model.endogenous]
        ).ravel()
        successful += 1
        delta = values - mean
        mean += delta / successful
        moment += (
            np.outer(delta, values - mean)
            if covariance_mode == "full"
            else delta * (values - mean)
        )
        if retain:
            paths.append(result.trajectory)
    if not successful:
        mean[:] = np.nan
    covariance_result = (
        moment / (successful - 1) if successful > 1 else np.full_like(moment, np.nan)
    )
    return ExperimentResult(
        baseline,
        mean,
        covariance_result if covariance_mode == "full" else None,
        successful,
        errors,
        tuple(paths),
        tolerance,
        provenance,
        _variance=covariance_result if covariance_mode == "diagonal" else None,
    )
