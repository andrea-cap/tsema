"""Lag/lead shift complete expressions and serialize through the canonical offset node."""

import numpy as np
import pytest

from tsema import (
    Calendar,
    Dataset,
    Model,
    ModelSyntaxError,
    ModelValidationError,
    Offset,
    PeriodIndex,
    Reference,
    Series,
    analyze_model,
    evaluate,
    evaluate_over,
    format_expression,
    parse_expression,
    temporal_references,
)

pytestmark = pytest.mark.requirement("PM-015", "PM-016", "PM-017")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("lag(income - taxes, 1)", 9.0),
        ("lead(income - taxes, 1)", 73.0),
        ("lag(income * taxes, 1)", 10.0),
        ("lag(scale * (income - taxes), 1)", 27.0),
        ("lag(difference(income, 1), 1)", 6.0),
        ("lag(lead(income, 2), 1)", 80.0),
        ("lead(lag(income, 2), 1)", 10.0),
        ("lag(income - taxes, 0)", 25.0),
        ("lead(income - taxes, 0)", 25.0),
    ],
)
def test_complete_expression_moves_by_calendar_periods(text, expected):
    index = PeriodIndex(Calendar.fixed(4), (2024, 3), 5)
    values = {
        "income": Series([4, 10, 30, 80, 200], index=index),
        "taxes": Series([1, 1, 5, 7, 10], index=index),
        "scale": 3.0,
    }
    period = index.calendar.period((2025, 1))
    expression = parse_expression(text)
    assert evaluate(expression, values, period=period) == pytest.approx(expected)
    restored = parse_expression(format_expression(expression))
    assert temporal_references(restored) == temporal_references(expression)
    assert evaluate(restored, values, period=period) == pytest.approx(expected)


def test_array_and_scalar_evaluation_agree_on_a_shifted_composite():
    index = PeriodIndex(Calendar.daily(), (2019, 365), 4)
    values = {"x": Series([2, 5, 11, 17], index=index), "scale": 3.0}
    horizon = PeriodIndex(index.calendar, (2019, 366), 2)
    expression = parse_expression("lag(scale*x, 1) + lead(x, 1)")
    actual = evaluate_over(expression, values, index=horizon)
    assert actual.index.at(0).label == (2019, 366)
    assert actual.index.at(1).label == (2020, 1)
    np.testing.assert_array_equal(actual.values, [17, 32])
    np.testing.assert_array_equal(
        actual.values, [evaluate(expression, values, period=p) for p in horizon]
    )


@pytest.mark.parametrize("name", ["lag", "lead"])
@pytest.mark.parametrize(
    "arguments", ["x", "x, -1", "x, 1.5", "x, n", "x, true", "x, 1, 2"]
)
def test_period_count_is_explicit_nonnegative_and_literal(name, arguments):
    with pytest.raises(ModelValidationError):
        parse_expression(f"{name}({arguments})")


@pytest.mark.parametrize("name", ["past", "future"])
def test_retired_temporal_calls_are_not_aliases(name):
    with pytest.raises(ModelSyntaxError, match=name):
        parse_expression(f"{name}(x, 1)")


def test_temporal_names_are_reserved_and_offsets_format_canonically():
    for name in ("lag", "lead"):
        with pytest.raises(ModelValidationError, match="reserved"):
            Model.from_equations(f"{name} = 1")
    assert format_expression(Offset(Reference("x"), -2)) == "lag(x, 2)"
    assert format_expression(Offset(Reference("x"), 2)) == "lead(x, 2)"
    assert format_expression(Offset(Reference("x"), 0)) == "lag(x, 0)"


@pytest.mark.parametrize("layout", ["inline", "split"])
def test_model_round_trip_preserves_dynamic_lags_and_terminal_leads(tmp_path, layout):
    model = Model.from_equations(
        "y = persistence*lag(y, 1) + lead(x, 1)",
        inputs=("x",),
        parameters={"persistence": 0.5},
        data=Dataset(
            {
                "y": Series([2, 0, 0], start=(2024, 4), freq="Q"),
                "x": Series([1, 3, 5], start=(2025, 1), freq="Q"),
            }
        ),
    )
    analysis = analyze_model(model.spec)
    assert (analysis.max_lag, analysis.max_lead) == (1, 1)
    assert not hasattr(analysis, "max_past")
    assert not hasattr(analysis, "max_future")
    result = model.solve(start=(2025, 1), end=(2025, 2))
    np.testing.assert_allclose(result.trajectory["y"].values, [4, 7], atol=1e-10)
    path = model.to_file(tmp_path / "model.toml", layout=layout)
    text = "\n".join(
        p.read_text() for p in tmp_path.rglob("*") if p.suffix in {".toml", ".eq"}
    )
    assert "lag(" in text and "lead(" in text
    assert "past(" not in text and "future(" not in text
    restored = Model.from_file(path)
    np.testing.assert_array_equal(
        restored.solve(start=(2025, 1), end=(2025, 2)).trajectory["y"].values,
        result.trajectory["y"].values,
    )
