"""Original analytical recurrence: evaluate supplied observations, without solving."""

from pathlib import Path

from tsema import (
    Calendar,
    Series,
    analyze_model,
    evaluate_equation,
    read_model_spec,
)


def main() -> None:
    """Load a model, derive 0.75 * 8 + 3 = 9, and inspect temporal support."""
    model = read_model_spec(Path(__file__).with_name("model.toml"))
    period = Calendar.from_frequency("Q").period((2018, 2))
    data = {
        "inventory": Series([8], start=(2018, 1), freq="Q"),
        "delivery": Series([3], start=(2018, 2), freq="Q"),
    }
    result = evaluate_equation(model, "inventory", data, period=period)
    assert abs(result - 9.0) < 1e-12
    print(f"Inventory at {period.label}: {result:.1f}")
    structure = analyze_model(model)
    assert (structure.max_lag, structure.max_lead) == (1, 0)
    print(f"Lag periods required: {structure.max_lag}")
    print(f"Lead periods required: {structure.max_lead}")
    # Expected: Inventory at (2018, 2): 9.0; past 1; future 0.


if __name__ == "__main__":
    main()
