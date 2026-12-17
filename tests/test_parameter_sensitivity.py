"""Global parameter responses derived by differentiating original recurrences."""

from dataclasses import replace

import numpy as np
import pytest

from tsema import (
    Branch,
    Calendar,
    ConvergenceError,
    Equation,
    LinearRestriction,
    ModelSpec,
    ModelValidationError,
    Output,
    Parameter,
    PeriodIndex,
    Series,
    SolverOptions,
    Variable,
    differentiate_parameters,
    parse_expression,
    prepare,
)

pytestmark = pytest.mark.requirement("PM-022", "PM-023", "PM-026", "PM-027")


def recurrence():
    index = PeriodIndex(Calendar.fixed(1), (2000, 1), 4)
    model = ModelSpec(
        (Variable("y", "endo"), Variable("x", "exo")),
        (Equation("y", parse_expression("a*lag(y,1)+x")),),
        parameters=(Parameter("a", value=0.4, bounds=(-0.9, 0.9)),),
    )
    return prepare(
        model, {"y": Series([0], start=(1999, 1), freq="Y"), "x": 1.0}, index=index
    )


@pytest.mark.parametrize("method", ["implicit", "central"])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_global_recurrence_response_is_not_single_period_intervention(method, backend):
    p = recurrence()
    out = differentiate_parameters(
        p,
        parameters=("a",),
        outputs=tuple(Output("y", t) for t in p.index),
        method=method,
        solver=SolverOptions(linear_solver=backend),
    )
    y, d = 0.0, 0.0
    expected = []
    for _ in p.index:
        d, y = y + 0.4 * d, 1 + 0.4 * y
        expected.append(d)
    np.testing.assert_allclose(out.values[:, 0], expected, rtol=1e-7, atol=1e-8)
    assert out.parameters == ("a",) and p.parameters["a"] == 0.4
    with pytest.raises(ValueError):
        out.values.setflags(write=True)


def test_parameter_sensitivity_rejects_infeasible_probes_and_work_limits():
    p = recurrence()
    outputs = (Output("y", p.index.at(0)),)
    for kwargs in (
        {"parameters": ("missing",)},
        {"parameters": ("a", "a")},
        {"steps": [0]},
        {"steps": [2]},
        {"method": "auto"},
        {"residual_atol": 0},
    ):
        settings = {"parameters": ("a",), **kwargs}
        with pytest.raises(ModelValidationError):
            differentiate_parameters(p, outputs=outputs, **settings)
    for method in ("implicit", "central"):
        with pytest.raises(ConvergenceError):
            differentiate_parameters(
                p, parameters=("a",), outputs=outputs, method=method, max_evaluations=1
            )
    fixed = replace(p.model, restrictions=(LinearRestriction("fixed", {"a": 1}, 0.4),))
    with pytest.raises(ModelValidationError, match="equality"):
        differentiate_parameters(
            replace(p, model=fixed), parameters=("a",), outputs=outputs
        )


def test_parameter_induced_state_regime_crossing_is_rejected():
    model = ModelSpec(
        (Variable("y", "endo"),),
        (
            Equation(
                "y",
                branches=(
                    Branch(parse_expression("y>=0"), parse_expression("p")),
                    Branch(parse_expression("y<0"), parse_expression("p")),
                ),
            ),
        ),
        parameters=(Parameter("p", value=0),),
    )
    index = PeriodIndex(Calendar.fixed(1), (2000, 1), 1)
    p = prepare(model, {}, index=index)
    with pytest.raises(ModelValidationError, match="regime"):
        differentiate_parameters(
            p, parameters=("p",), outputs=(Output("y", index.first),)
        )
