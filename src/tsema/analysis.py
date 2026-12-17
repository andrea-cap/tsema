"""Inspect equation dependencies and required historical or terminal data.

Dependency analysis identifies coupled variable blocks and temporal references
before estimation or simulation. It does not evaluate or solve the equations."""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .errors import ResourceLimitError
from .expressions import temporal_references
from .model import ModelSpec
from .time import Period, PeriodIndex


@dataclass(frozen=True, slots=True)
class ModelBlock:
    """A block of interdependent equations, ordered after the equations it depends on.

    Attributes
    ----------
    variables : tuple[str, ...]
        Endogenous variable names in this equation block.
    cyclic : bool
        Whether the equation block contains a contemporaneous cycle.
    """

    variables: tuple[str, ...]
    cyclic: bool


@dataclass(frozen=True, slots=True)
class DependencyAnalysis:
    """Immutable contemporaneous/temporal dependency and block information.

    Attributes
    ----------
    contemporaneous : Mapping[str, frozenset[str]]
        Contemporaneous equation dependencies, keyed by endogenous variable.
    temporal : Mapping[str, Mapping[str, frozenset[int]]]
        Temporal dependencies with explicit integer offsets for each
        pair consisting of a defining equation and a referenced variable.
    required_offsets : Mapping[str, frozenset[int]]
        Referenced temporal offsets for each variable.
    blocks : tuple[ModelBlock, ...]
        Strongly connected equation groups, ordered after their dependencies.
    """

    contemporaneous: Mapping[str, frozenset[str]]
    temporal: Mapping[str, Mapping[str, frozenset[int]]]
    required_offsets: Mapping[str, frozenset[int]]
    blocks: tuple[ModelBlock, ...]

    @property
    def max_lag(self) -> int:
        """Maximum lag in calendar periods over all structural references."""
        return max(
            (max(0, -x) for offsets in self.required_offsets.values() for x in offsets),
            default=0,
        )

    @property
    def max_lead(self) -> int:
        """Maximum lead in calendar periods over all structural references."""
        return max(
            (max(0, x) for offsets in self.required_offsets.values() for x in offsets),
            default=0,
        )

    def required_boundaries(
        self, index: PeriodIndex, *, max_pairs: int = 1_000_000
    ) -> Mapping[str, tuple[Period, ...]]:
        """List exact variable periods referenced outside the requested horizon.

        Parameters
        ----------
        index : PeriodIndex
            Explicit labelled time support. It determines both calendar and
            observation order.
        max_pairs : int, optional
            Maximum number of variable/period boundary pairs to expand. Default is
            1000000.

        Returns
        -------
        Mapping[str, tuple[Period, ...]]
            Required out-of-horizon variable/period pairs; this is structural
            coverage, not a regime forecast.

        Notes
        -----
        This is structural coverage, not binding or a solve. In-horizon data
        requirements depend on the later simulation mode. Empty horizons have
        no required boundary observations.
        """
        if (
            isinstance(max_pairs, bool)
            or not isinstance(max_pairs, int)
            or max_pairs < 1
        ):
            raise ValueError("max_pairs must be a positive integer")
        if not len(index):
            return MappingProxyType({})
        start, stop = index.first.ordinal, index.first.ordinal + len(index)
        result = {}
        total = 0
        for name, offsets in self.required_offsets.items():
            external: set[int] = set()
            # Only the first/last |offset| positions can cross a boundary.
            for offset in offsets:
                lo, hi = start + offset, stop + offset
                intervals = ((lo, min(hi, start)), (max(lo, stop), hi))
                for a, b in intervals:
                    count = max(0, b - a)
                    total += count
                    if total > max_pairs:
                        raise ResourceLimitError("boundary-pair budget exceeded")
                    external.update(range(a, b))
            if external:
                result[name] = tuple(
                    index.calendar.from_ordinal(i) for i in sorted(external)
                )
        return MappingProxyType(result)


def _components(graph: Mapping[str, frozenset[str]]) -> tuple[tuple[str, ...], ...]:
    """Compute SCCs with iterative graph traversal, not Python recursion."""
    visited: set[str] = set()
    finished = []
    for seed in sorted(graph):
        if seed in visited:
            continue
        visited.add(seed)
        stack = [(seed, iter(sorted(graph[seed])))]
        while stack:
            node, neighbors = stack[-1]
            neighbor = next(neighbors, None)
            if neighbor is None:
                finished.append(node)
                stack.pop()
            elif neighbor not in visited:
                visited.add(neighbor)
                stack.append((neighbor, iter(sorted(graph[neighbor]))))
    reverse: dict[str, set[str]] = {name: set() for name in graph}
    for name, dependencies in graph.items():
        for dependency in dependencies:
            reverse[dependency].add(name)
    components = []
    visited.clear()
    for seed in reversed(finished):
        if seed in visited:
            continue
        group, todo = [], [seed]
        visited.add(seed)
        while todo:
            node = todo.pop()
            group.append(node)
            for neighbor in sorted(reverse[node], reverse=True):
                if neighbor not in visited:
                    visited.add(neighbor)
                    todo.append(neighbor)
        components.append(tuple(sorted(group)))
    return tuple(components)


def analyze_model(model: ModelSpec) -> DependencyAnalysis:
    """Analyze every branch/condition without evaluating or pruning a regime.

    Parameters
    ----------
    model : ModelSpec
        Canonical model declarations, independent of observed data.

    Returns
    -------
    DependencyAnalysis
        Structural dependencies, blocks and required temporal offsets.
    """
    variables = {v.name for v in model.variables}
    endo = set(model.endogenous)
    temporal = {}
    requirements: dict[str, set[int]] = {}
    for equation in model.equations:
        refs: dict[str, set[int]] = {}
        for expression in equation.expressions():
            for name, offsets in temporal_references(
                expression, variables=variables, limits=model.limits
            ).items():
                refs.setdefault(name, set()).update(offsets)
                requirements.setdefault(name, set()).update(offsets)
        for offset in equation.observation_transform.offsets:
            refs.setdefault(equation.output, set()).add(offset)
            requirements.setdefault(equation.output, set()).add(offset)
        temporal[equation.output] = MappingProxyType(
            {n: frozenset(o) for n, o in sorted(refs.items())}
        )
    for constraint in model.path_constraints:
        for name, offsets in temporal_references(
            constraint.expression, variables=variables, limits=model.limits
        ).items():
            requirements.setdefault(name, set()).update(offsets)
    current = {
        name: frozenset(n for n, o in temporal[name].items() if n in endo and 0 in o)
        for name in sorted(endo)
    }
    components = _components(current)
    owner = {n: i for i, block in enumerate(components) for n in block}
    dependencies = {
        i: {owner[n] for v in block for n in current[v] if owner[n] != i}
        for i, block in enumerate(components)
    }
    users: dict[int, set[int]] = {i: set() for i in dependencies}
    for i, required in dependencies.items():
        for dependency in required:
            users[dependency].add(i)
    ready = [(components[i], i) for i, d in dependencies.items() if not d]
    heapq.heapify(ready)
    blocks = []
    while ready:
        members, i = heapq.heappop(ready)
        blocks.append(
            ModelBlock(members, len(members) > 1 or members[0] in current[members[0]])
        )
        for user in sorted(users[i]):
            dependencies[user].remove(i)
            if not dependencies[user]:
                heapq.heappush(ready, (components[user], user))
    return DependencyAnalysis(
        MappingProxyType(current),
        MappingProxyType(temporal),
        MappingProxyType({n: frozenset(o) for n, o in sorted(requirements.items())}),
        tuple(blocks),
    )
