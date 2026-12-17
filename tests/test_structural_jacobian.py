"""Original analytical Jacobians for grouped probes and per-column domain fallback."""

import numpy as np
import pytest

from tsema import (
    Calendar,
    Equation,
    ModelSpec,
    PeriodIndex,
    Variable,
    parse_expression,
    prepare,
)
from tsema.simulation import _jacobian, _system

pytestmark = pytest.mark.requirement("PM-024", "PM-026", "PM-032")


def test_sparse_grouped_probes_match_known_nonlinear_ring_jacobian():
    size, periods = 11, 5
    names = [f"y{j}" for j in range(size)]
    model = ModelSpec(
        tuple(Variable(name, "endo") for name in names),
        tuple(
            Equation(name, parse_expression(f"0.2*{name}**2 + 0.3*y{(j + 1) % size}"))
            for j, name in enumerate(names)
        ),
    )
    horizon = PeriodIndex(Calendar.fixed(4), (2015, 1), periods)
    problem = prepare(model, {}, index=horizon)
    point = 0.7 + np.sin(np.arange(size * periods)) / 5
    matrix = _jacobian(problem, point, _system(problem, point)[0], True).toarray()
    expected = np.diag(1 - 0.4 * point)
    for t in range(periods):
        for j in range(size):
            expected[t * size + j, t * size + (j + 1) % size] = -0.3
    np.testing.assert_allclose(matrix, expected, rtol=2e-6, atol=2e-7)


def test_domain_failure_in_group_retries_independent_probe_directions():
    model = ModelSpec(
        (
            Variable("a", "endo", domain=(0, 1)),
            Variable("b", "endo", domain=(0, 1)),
        ),
        (
            Equation("a", parse_expression("0.4")),
            Equation("b", parse_expression("0.6")),
        ),
    )
    horizon = PeriodIndex(Calendar.fixed(1), (2016, 1), 1)
    problem = prepare(model, {}, index=horizon)
    point = np.array([1.0, 0.0])
    np.testing.assert_allclose(
        _jacobian(problem, point, _system(problem, point)[0], True).toarray(), np.eye(2)
    )
