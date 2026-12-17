"""Original PM-015/016 expression and numeric-oracle tests, no external fixtures."""

from datetime import date

import numpy as np
import pytest

from tsema import (
    Binary,
    BoundaryError,
    Calendar,
    Constant,
    DomainError,
    ExpressionLimits,
    LagBasis,
    MissingObservation,
    ModelSyntaxError,
    ModelValidationError,
    Offset,
    PeriodIndex,
    PolynomialLag,
    Reference,
    ResourceLimitError,
    Series,
    Unary,
    evaluate,
    evaluate_over,
    is_affine,
    parse_expression,
    temporal_references,
    validate_expression,
)

pytestmark = pytest.mark.requirement("PM-015", "PM-016", "PM-017")


@pytest.mark.parametrize(
    "source,expected",
    [
        ("-2**2", -4),
        ("2**3**2", 512),
        ("2**-2", 0.25),
        ("1+3*4", 13),
        ("(1+3)*4", 16),
        ("+4--2", 6),
        ("log(exp(2)) + sqrt(9) + abs(-3)", 8),
        ("not false and 2 < 3 or false", True),
        ("false or true and false", False),
        ("not (3 == 4)", True),
        ("(3<4)==true", True),
        ("3 != 4", True),
        ("4 >= 4", True),
        ("3 <= 4", True),
        ("4 > 3", True),
        ("true != false", True),
        ("1.25e2/5", 25),
        ("false and log(-1)>0", False),
        ("true or log(-1)>0", True),
    ],
)
def test_precedence_types_and_original_numeric_outputs(source, expected):
    assert evaluate(parse_expression(source), {}) == pytest.approx(expected)


def test_missing_temporal_boundary_is_distinct_from_missing_observation():
    index = PeriodIndex(Calendar.fixed(1), start=(2010, 1), length=2)
    series = Series([4, 5], index=index)
    with pytest.raises(BoundaryError):
        evaluate(parse_expression("lag(x,1)"), {"x": series}, period=index.first)
    with pytest.raises(ModelValidationError):
        evaluate(parse_expression("true or unknown>0"), {})


def test_huge_integer_declarations_fail_as_validation_errors():
    with pytest.raises(ModelValidationError):
        Constant(10**1000)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "__import__('os')",
        "x.real",
        "[x for x in y]",
        "lambda:1",
        "x=2",
        "x[0]",
        "1 < 2 < 3",
        "foo(1)",
        "lag(x)",
        "lag(x,-1)",
        "difference(x,0)",
        "lag(x,1.5)",
        "lag(x,a)",
        "window_sum(x,2,1)",
        "poly_lag(x,2,a,b,c)",
        "poly_lag(x,2,1)",
        "exp(1,2)",
        "1.",
        ".5",
        "1 # comment",
        "true + 1",
        "not 1",
        "1 and true",
        "true < false",
        "1e400",
    ],
)
def test_rejected_syntax_and_semantics(source):
    with pytest.raises(ModelValidationError):
        parse_expression(source)


def test_diagnostic_source_location_and_case_sensitive_symbols():
    with pytest.raises(ModelSyntaxError, match="demo:2:1"):
        parse_expression("1+\n@", source="demo")
    expression = parse_expression("rate + Rate")
    assert evaluate(expression, {"rate": 2.0, "Rate": 3.0}) == 5
    with pytest.raises(ModelValidationError, match="undefined"):
        evaluate(expression, {"rate": 2.0})


def test_direct_ast_matches_independently_written_arithmetic():
    expression = Binary(
        "+", Constant(3), Binary("*", Reference("slope"), Reference("driver"))
    )
    assert evaluate(expression, {"slope": 1.5, "driver": 8.0}) == 15
    assert (
        validate_expression(expression, {"slope": "real", "driver": "real"}) == "real"
    )
    with pytest.raises(ModelValidationError):
        Constant(float("inf"))
    with pytest.raises(ModelValidationError):
        validate_expression(Binary("+", object(), Constant(1)))
    with pytest.raises(ModelValidationError):
        Unary("unknown", Constant(1))
    with pytest.raises(ModelValidationError):
        Binary("unknown", Constant(1), Constant(2))
    with pytest.raises(ModelValidationError):
        Reference("_private")


def test_exact_temporal_offsets_and_whole_expression_shifts():
    expression = parse_expression(
        "lag(lead(x,2),1) + window_sum(y,-2,0) + difference(z,2)"
    )
    assert temporal_references(expression) == {
        "x": frozenset({1}),
        "y": frozenset({-2, -1, 0}),
        "z": frozenset({0, -2}),
    }
    calendar = Calendar.fixed(4)
    index = PeriodIndex(calendar, (2016, 1), 5)
    x = Series([2, 4, 7, 11, 16], index=index)
    context = {"x": x, "scale": 3.0}
    p = calendar.period((2016, 3))
    assert evaluate(parse_expression("lag(scale*x,1)"), context, period=p) == 12
    assert evaluate(parse_expression("window_sum(x,-2,0)"), context, period=p) == 13
    assert evaluate(
        parse_expression("window_mean(x,-1,1)"), context, period=p
    ) == pytest.approx(22 / 3)
    assert evaluate(Offset(Reference("scale"), -2), context) == 3
    output = evaluate_over(
        parse_expression("difference(x,1)"),
        context,
        index=PeriodIndex(calendar, (2016, 2), 4),
    )
    np.testing.assert_equal(output.values, [2, 3, 4, 5])
    truth = evaluate_over(parse_expression("x >= 7"), context, index=index)
    assert truth.values == (False, False, True, True, True)
    assert (
        len(evaluate_over(Constant(2), {}, index=PeriodIndex(calendar, (2016, 1), 0)))
        == 0
    )


def test_polynomial_lag_basis_and_scalar_parameters():
    basis = LagBasis(("intercept", "trend"), 3)
    assert basis.expand({"intercept": 2.0, "trend": -1.0}) == (2.0, 1.5, 1.0)
    x = Series([1, 2, 3], index=PeriodIndex(Calendar.fixed(1), (2010, 1), 3))
    expression = PolynomialLag(Reference("x"), basis)
    assert (
        evaluate(
            expression, {"x": x, "intercept": 2.0, "trend": -1.0}, period=x.period_at(2)
        )
        == 10
    )
    assert temporal_references(expression, variables={"x"}) == {
        "x": frozenset({0, -1, -2})
    }
    with pytest.raises(ModelValidationError):
        evaluate(
            expression, {"x": x, "intercept": x, "trend": -1.0}, period=x.period_at(2)
        )


@pytest.mark.parametrize(
    "source", ["1/0", "log(-1)", "sqrt(-1)", "exp(10000)", "(-2)**0.5", "10**10000"]
)
def test_real_domain_errors(source):
    with pytest.raises(DomainError):
        evaluate(parse_expression(source), {})


def test_missing_values_and_explicit_period_requirement():
    x = Series(
        [np.nan, 2], index=PeriodIndex(Calendar.gregorian_day(), date(2016, 1, 1), 2)
    )
    with pytest.raises(MissingObservation):
        evaluate(Reference("x"), {"x": x}, period=x.period_at(0))
    with pytest.raises(ModelValidationError):
        evaluate(Reference("x"), {"x": x})
    with pytest.raises(DomainError):
        evaluate(Reference("x"), {"x": float("inf")})


@pytest.mark.parametrize(
    "source,estimated,expected",
    [
        ("a+b*x", {"a", "b"}, True),
        ("a*b*x", {"a", "b"}, False),
        ("a*b*x", {"b"}, True),
        ("log(a)+x", {"a"}, False),
        ("x/a", {"a"}, False),
        ("a**1+x", {"a"}, True),
        ("a**0+x", {"a"}, True),
        ("window_mean(a*x,-1,0)", {"a"}, True),
        ("poly_lag(x,3,a,b)", {"a", "b"}, True),
        ("poly_lag(a*x,3,a,b)", {"a", "b"}, False),
    ],
)
def test_structural_parameter_linearity(source, estimated, expected):
    assert is_affine(parse_expression(source), estimated) is expected


def test_limits_apply_before_expansion_and_to_direct_asts():
    with pytest.raises(ResourceLimitError):
        parse_expression("1+2", limits=ExpressionLimits(expression_bytes=2))
    with pytest.raises(ResourceLimitError):
        parse_expression("12345", limits=ExpressionLimits(literal_digits=4))
    with pytest.raises(ResourceLimitError):
        parse_expression("(" * 129 + "1" + ")" * 129)
    with pytest.raises(ResourceLimitError):
        parse_expression(
            "window_sum(x,0,10000)", limits=ExpressionLimits(expanded_nodes=50)
        )
    with pytest.raises(ResourceLimitError):
        parse_expression("lead(x,10001)")
    with pytest.raises(ResourceLimitError):
        parse_expression("window_sum(window_sum(x,0,1000),0,1000)")
    node = Constant(1)
    for _ in range(129):
        node = Unary("-", node)
    with pytest.raises(ResourceLimitError):
        evaluate(node, {})
    with pytest.raises(ModelValidationError):
        ExpressionLimits(nesting=129)
