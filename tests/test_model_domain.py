"""Original PM-015 domain/semantic cases, built directly without the frontend."""

import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from tsema import (
    AmbiguousRegime,
    Binary,
    Branch,
    Calendar,
    Constant,
    DomainError,
    Equation,
    ErrorSpec,
    ExpressionLimits,
    LagBasis,
    LinearRestriction,
    ModelSpec,
    ModelValidationError,
    Parameter,
    PathConstraint,
    PolynomialLag,
    Reference,
    RegressionSpec,
    ResourceLimitError,
    evaluate_equation,
)
from tsema import Variable as V

pytestmark = pytest.mark.requirement("PM-015", "PM-016", "PM-017")


def linear_model(**changes):
    """An original affine writer with optional declarations for invalid cases."""
    rhs = Binary("+", Reference("a"), Binary("*", Reference("b"), Reference("x")))
    spec = dict(
        variables=(V("y", "endo"), V("x", "exo")),
        parameters=(Parameter("a", 2), Parameter("b", 3)),
        equations=(Equation("y", rhs),),
    )
    return ModelSpec(**{**spec, **changes})


def test_direct_domain_is_immutable_and_evaluable_without_a_parser():
    variables = [V("y", "endo"), V("x", "exo")]
    model = linear_model(variables=variables)
    variables.clear()
    assert len(model.variables) == 2
    assert model.endogenous == ("y",)
    assert evaluate_equation(model, "y", {"x": 4.0}) == 14
    assert evaluate_equation(model, "y", {"x": 4.0}, parameters={"b": 0.5}) == 4
    with pytest.raises(FrozenInstanceError):
        model.name = "changed"
    with pytest.raises(KeyError):
        model.equation("missing")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tsema.model import ModelSpec; import sys; assert 'tsema.persistence.specification' not in sys.modules; assert 'tsema.expression_parser' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(variables=(V("y", "endo"), V("y", "exo"))),
        dict(parameters=(Parameter("y"),)),
        dict(equations=()),
        dict(equations=(Equation("y", Constant(1)), Equation("y", Constant(2)))),
        dict(equations=(Equation("x", Constant(1)),)),
        dict(equations=(Equation("y", Reference("unknown")),)),
        dict(equations=(Equation("y", Constant(True)),)),
        dict(equations=(Equation("y", branches=(Branch(Constant(1), Constant(2)),)),)),
        dict(variables=(V("x", "exo"),), equations=()),
    ],
)
def test_registry_and_expression_semantic_errors(changes):
    with pytest.raises(ModelValidationError):
        linear_model(**changes)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: V("abs", "exo"),
        lambda: V("x", "unknown"),
        lambda: V("x", "exo", scale=0),
        lambda: Parameter("a", True),
        lambda: Parameter("a", 2, bounds=(0, 1)),
        lambda: Parameter("a", bounds=(2, 1)),
        lambda: Equation("y"),
        lambda: Equation(
            "y", Constant(1), branches=(Branch(Constant(True), Constant(1)),)
        ),
        lambda: Equation("y", Constant(1), transform="unknown"),
        lambda: Equation("y", Constant(1), fallback="observed"),
        lambda: ErrorSpec(order=True),
        lambda: ErrorSpec(order=-1),
        lambda: ErrorSpec(atol=0, rtol=0),
        lambda: RegressionSpec("y", ()),
        lambda: RegressionSpec("y", ("a",), method="iv"),
        lambda: RegressionSpec("y", ("a",), sample_start="2010-P01"),
        lambda: PathConstraint("limit", Constant(1), scale=0),
    ],
)
def test_invalid_domain_configuration(factory):
    with pytest.raises(ValueError):
        factory()


def test_restriction_rows_are_frozen_ranked_and_checked_for_feasibility():
    coefficients = {"a": 1.0, "b": 1.0}
    restriction = LinearRestriction("total", coefficients, 5)
    coefficients["a"] = 9
    assert restriction.coefficients["a"] == 1
    with pytest.raises(TypeError):
        restriction.coefficients["a"] = 2
    model = linear_model(
        restrictions=(restriction, LinearRestriction("double", {"a": 2, "b": 2}, 10))
    )
    system = model.restriction_system()
    assert system.rows == ((1.0, 1.0), (2.0, 2.0))
    assert (
        system.targets == (5.0, 10.0)
        and system.rank == 1
        and system.redundant_rows == 1
    )
    with pytest.raises(ModelValidationError, match="inconsistent"):
        linear_model(
            restrictions=(
                restriction,
                LinearRestriction("conflict", {"a": 2, "b": 2}, 11),
            )
        )
    with pytest.raises(ModelValidationError):
        linear_model(restrictions=(LinearRestriction("bad", {"unknown": 1}, 1),))
    tiny = linear_model(restrictions=(LinearRestriction("small", {"a": 1e-20}, 1e-20),))
    assert tiny.restriction_system().rank == 1
    zero = linear_model(restrictions=(LinearRestriction("zero", {}, 0),))
    assert zero.restriction_system().rank == 0
    with pytest.raises(ModelValidationError):
        linear_model(restrictions=(LinearRestriction("impossible", {}, 1e-30),))


def test_conditional_groups_remain_endogenous_and_switch_at_evaluation():
    branches = (
        Branch(
            Binary(">", Reference("x"), Constant(0)),
            Binary("*", Constant(2), Reference("x")),
        ),
        Branch(
            Binary("<=", Reference("x"), Constant(0)),
            Binary("-", Constant(0), Reference("x")),
        ),
    )
    model = ModelSpec(
        (V("y", "endo"), V("x", "exo")), (Equation("y", branches=branches),)
    )
    assert model.endogenous == ("y",)
    assert evaluate_equation(model, "y", {"x": 3.0}) == 6
    assert evaluate_equation(model, "y", {"x": -3.0}) == 3
    overlap = ModelSpec(
        model.variables,
        (
            Equation(
                "y",
                branches=(
                    Branch(Constant(True), Constant(1)),
                    Branch(Constant(True), Constant(2)),
                ),
            ),
        ),
    )
    with pytest.raises(AmbiguousRegime):
        evaluate_equation(overlap, "y", {})
    uncovered = ModelSpec(
        model.variables,
        (Equation("y", branches=(Branch(Constant(False), Constant(1)),)),),
    )
    with pytest.raises(ModelValidationError, match="no active"):
        evaluate_equation(uncovered, "y", {})
    fallback = ModelSpec(
        model.variables,
        (
            Equation(
                "y",
                branches=(Branch(Constant(False), Constant(1)),),
                fallback="observed",
            ),
        ),
    )
    assert evaluate_equation(fallback, "y", {"y": 17.0}) == 17
    with pytest.raises(ModelValidationError):
        evaluate_equation(fallback, "y", {})


def test_transforms_parameter_bounds_and_output_domain():
    model = ModelSpec(
        (V("y", "endo", domain=(0, 10)),),
        (Equation("y", Constant(2), transform="log"),),
    )
    assert evaluate_equation(model, "y", {}) == pytest.approx(7.38905609893065)
    invalid = ModelSpec(
        model.variables, (Equation("y", Constant(-1), transform="exp"),)
    )
    with pytest.raises(DomainError):
        evaluate_equation(invalid, "y", {})
    outside = ModelSpec(model.variables, (Equation("y", Constant(11)),))
    with pytest.raises(DomainError):
        evaluate_equation(outside, "y", {})
    fallback = ModelSpec(
        model.variables,
        (
            Equation(
                "y",
                branches=(Branch(Constant(False), Constant(1)),),
                fallback="observed",
            ),
        ),
    )
    with pytest.raises(DomainError, match="fallback"):
        evaluate_equation(fallback, "y", {"y": 11.0})
    bounded = linear_model(
        parameters=(Parameter("a", 2, bounds=(0, 3)), Parameter("b", 3))
    )
    with pytest.raises(ModelValidationError):
        evaluate_equation(bounded, "y", {"x": 1.0}, parameters={"a": 4.0})
    with pytest.raises(ModelValidationError):
        evaluate_equation(bounded, "y", {"x": 1.0, "a": 2.0})
    with pytest.raises(ModelValidationError):
        evaluate_equation(bounded, "y", {"x": True})


def test_regression_definitions_validate_affinity_instruments_and_masks():
    regression = RegressionSpec("y", ("a", "b"), error=ErrorSpec(order=2))
    model = linear_model(regressions=(regression,))
    assert model.regressions[0].error.order == 2
    nonlinear = Equation("y", Binary("*", Reference("a"), Reference("b")))
    with pytest.raises(ModelValidationError, match="affine"):
        linear_model(equations=(nonlinear,), regressions=(regression,))
    iv = RegressionSpec(
        "y", ("a", "b"), method="iv", instruments=(Constant(1), Reference("x"))
    )
    assert linear_model(regressions=(iv,)).regressions[0].method == "iv"
    with pytest.raises(ModelValidationError):
        linear_model(
            regressions=(
                RegressionSpec("y", ("a",), method="iv", instruments=(Reference("a"),)),
            )
        )
    with pytest.raises(ModelValidationError):
        linear_model(regressions=(RegressionSpec("y", ("unknown",)),))
    with pytest.raises(ModelValidationError):
        linear_model(regressions=(regression, regression))
    equation = Equation(
        "y",
        branches=(Branch(Binary(">", Reference("x"), Constant(0)), Reference("a")),),
    )
    with pytest.raises(ModelValidationError, match="sample mask"):
        linear_model(equations=(equation,), regressions=(regression,))
    masked = RegressionSpec(
        "y", ("a",), conditional_sample=Binary(">", Reference("x"), Constant(0))
    )
    assert linear_model(equations=(equation,), regressions=(masked,)).regressions
    with pytest.raises(ModelValidationError):
        linear_model(
            equations=(equation,),
            regressions=(
                RegressionSpec(
                    "y",
                    ("a",),
                    conditional_sample=Binary(">", Reference("a"), Constant(0)),
                ),
            ),
        )


def test_polynomial_coefficients_are_parameters_and_global_expansion_is_bounded():
    with pytest.raises(ModelValidationError, match="coefficients"):
        linear_model(
            equations=(
                Equation("y", PolynomialLag(Reference("x"), LagBasis(("x",), 2))),
            )
        )
    with pytest.raises(ResourceLimitError):
        ModelSpec(
            (V("a", "endo"), V("b", "endo")),
            (Equation("a", Constant(1)), Equation("b", Constant(2))),
            limits=ExpressionLimits(expanded_nodes=1),
        )
    assert Calendar.fixed(4).id == "fixed:4"
