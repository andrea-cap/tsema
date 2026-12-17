"""Original TOML and parameter-row examples for PM-015/016 validation."""

import pytest

from tsema import (
    Calendar,
    ExpressionLimits,
    ModelSyntaxError,
    ModelValidationError,
    PeriodIndex,
    ResourceLimitError,
    Series,
    analyze_model,
    evaluate_equation,
    parse_model_spec,
    read_model_spec,
)

pytestmark = pytest.mark.requirement("PM-015", "PM-016", "PM-017")

DOCUMENT = """name="inventory-example"
[[variables]]
name="inventory"
role="endo"
domain=[0,100]
[[variables]]
name="inflow"
role="exo"
[[parameters]]
name="drift"
value=1.0
[[parameters]]
name="decay"
value=0.25
bounds=[0,0.9]
[[equations]]
output="inventory"
expression="drift + decay * lag(inventory,1) + inflow"
[[restrictions]]
name="balance"
expression="2*drift+decay+1"
equals=3.25
[[regressions]]
equation="inventory"
estimate=["drift","decay"]
method="ols"
error_order=1
sample_start="2010-P01"
sample_end="2020-P04"
restrictions=["balance"]
[[path_constraints]]
name="ceiling"
expression="inventory-40"
relation="le"
scale=40
aggregation="each"
"""


def test_complete_document_and_file_have_same_domain_and_point_output(tmp_path):
    model = parse_model_spec(DOCUMENT)
    file = tmp_path / "inventory.toml"
    file.write_text(DOCUMENT)
    assert read_model_spec(file) == model
    assert model.name == "inventory-example"
    assert model.restrictions[0].coefficients == {"drift": 2.0, "decay": 1.0}
    assert model.restrictions[0].equals == 2.25
    assert model.restriction_system().rank == 1
    assert model.regressions[0].error.order == 1
    assert model.path_constraints[0].aggregation == "each"
    stock = Series([8, 10], index=PeriodIndex(Calendar.fixed(4), (2016, 1), 2))
    assert (
        evaluate_equation(
            model,
            "inventory",
            {"inventory": stock, "inflow": 3.0},
            period=stock.period_at(1),
        )
        == 6
    )
    assert analyze_model(model).required_offsets["inventory"] == frozenset({-1, 0})


@pytest.mark.parametrize(
    "replace,value",
    [
        ('role="exo"', 'role="unknown"'),
        ("value=0.25", "value=nan"),
        ("value=0.25", "value=true"),
        ("bounds=[0,0.9]", "bounds=[0.9,0]"),
        ('estimate=["drift","decay"]', 'estimate=["unknown"]'),
        ('method="ols"', 'method="iv"'),
        ("drift + decay * lag(inventory,1) + inflow", "drift*decay*inflow"),
        ("2*drift+decay+1", "drift*decay"),
        ("2*drift+decay+1", "inflow+1"),
        ("equals=3.25", "equals=true"),
        ("error_order=1", "error_order=-1"),
    ],
)
def test_semantically_invalid_documents(replace, value):
    with pytest.raises(ModelValidationError):
        parse_model_spec(DOCUMENT.replace(replace, value))


def test_unknown_fields_and_malformed_toml_do_not_fall_back_to_compatibility():
    with pytest.raises(ModelValidationError):
        parse_model_spec("include='other.toml'\n" + DOCUMENT)
    with pytest.raises(ModelSyntaxError):
        parse_model_spec('name="first"\nname="second"\n')
    with pytest.raises(ModelSyntaxError, match="equations\\[0\\].expression"):
        parse_model_spec(
            DOCUMENT.replace(
                "drift + decay * lag(inventory,1) + inflow", "__import__('os')"
            ),
            source="case.toml",
        )
    with pytest.raises(ModelValidationError):
        parse_model_spec(
            DOCUMENT.replace("[[variables]]", "variables='not-an-array'", 1)
        )


@pytest.mark.parametrize(
    "expression,expected_row,target",
    [
        ("drift-decay", {"drift": 1.0, "decay": -1.0}, 3.25),
        ("-drift+decay/2", {"drift": -1.0, "decay": 0.5}, 3.25),
        ("2*(drift+decay)", {"drift": 2.0, "decay": 2.0}, 3.25),
        ("(drift+decay)*2", {"drift": 2.0, "decay": 2.0}, 3.25),
        ("lag(drift,1)+decay", {"drift": 1.0, "decay": 1.0}, 3.25),
        ("window_sum(drift,0,2)+decay", {"drift": 3.0, "decay": 1.0}, 3.25),
        ("poly_lag(2,3,drift,decay)", {"drift": 6.0, "decay": 3.0}, 3.25),
        ("drift**1+decay**0", {"drift": 1.0}, 2.25),
        ("log(exp(1))+drift", {"drift": 1.0}, 2.25),
    ],
)
def test_affine_restriction_conversion_is_numerical_not_string_rewriting(
    expression, expected_row, target
):
    model = parse_model_spec(DOCUMENT.replace("2*drift+decay+1", expression))
    assert model.restrictions[0].coefficients == expected_row
    assert model.restrictions[0].equals == pytest.approx(target)


def test_conditional_document_and_polynomial_lag_frontend():
    text = """name="branch-example"
[[variables]]
name="y"
role="endo"
[[variables]]
name="x"
role="exo"
[[parameters]]
name="level"
value=2
[[parameters]]
name="slope"
value=-1
[[equations]]
output="y"
fallback="observed"
branches=[{when="x>0",expression="poly_lag(x,3,level,slope)"}]
"""
    model = parse_model_spec(text)
    x = Series([1, 2, 3], index=PeriodIndex(Calendar.fixed(1), (2016, 1), 3))
    assert evaluate_equation(model, "y", {"x": x}, period=x.period_at(2)) == 10
    assert evaluate_equation(model, "y", {"x": -1.0, "y": 19.0}) == 19


def test_document_byte_and_utf8_limits_apply_before_parsing(tmp_path):
    with pytest.raises(ResourceLimitError):
        parse_model_spec(DOCUMENT, limits=ExpressionLimits(document_bytes=12))
    file = tmp_path / "input.toml"
    file.write_text(DOCUMENT)
    with pytest.raises(ResourceLimitError):
        read_model_spec(file, limits=ExpressionLimits(document_bytes=12))
    file.write_bytes(b"\xff")
    with pytest.raises(ModelSyntaxError):
        read_model_spec(file)
