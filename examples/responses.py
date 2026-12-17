"""Ordinary income responses and one-sided responses at a production floor."""

import numpy as np

import tsema as ts


def main() -> None:
    """Check transparent analytical expectations using only the public API."""
    options = ts.SolverOptions(jacobian="analytic", input_derivatives="analytic")
    model = ts.Model.from_equations(
        "consumption = autonomous + propensity*income",
        inputs="income",
        parameters={"autonomous": 2.0, "propensity": 0.8},
        data=ts.Dataset({"income": ts.Series([10, 12, 14], start=(2024, 1), freq="Q")}),
    )
    problem = model.prepare(start=(2024, 1), end=(2024, 3))
    outputs = [ts.Output("consumption", problem.index.last)]
    response = ts.differentiate(
        problem,
        outputs=outputs,
        controls=[ts.Control("income", problem.index.last)],
        solver=options,
    )
    parameters = ts.differentiate_parameters(
        problem,
        outputs=outputs,
        parameters=["propensity", "autonomous"],
        response_method="adjoint",
        batch_size=1,
        solver=options,
    )
    np.testing.assert_allclose(response.values, [[0.8]], atol=1e-13)
    np.testing.assert_allclose(parameters.values, [[14, 1]], atol=1e-13)
    print("Income response:", response.values.tolist())
    print("Parameter responses:", parameters.values.tolist())

    floor = ts.ModelSpec(
        (
            ts.Variable("production", "endo", domain=(0, 1e9)),
            ts.Variable("demand", "exo"),
        ),
        (
            ts.Equation(
                "production",
                branches=(
                    ts.Branch(
                        ts.parse_expression("demand>=0"), ts.parse_expression("demand")
                    ),
                    ts.Branch(
                        ts.parse_expression("demand<0"), ts.parse_expression("0")
                    ),
                ),
            ),
        ),
    )
    horizon = ts.PeriodIndex(ts.Calendar.fixed(4), (2024, 4), 1)
    problem = ts.prepare(floor, {"demand": 0.0}, index=horizon)
    for direction, expected in [(1.0, 1.0), (-1.0, 0.0)]:
        result = ts.directional_response(
            problem,
            outputs=[ts.Output("production", horizon.first)],
            controls=[ts.Control("demand", horizon.first)],
            direction=[direction],
        )
        assert result.success
        np.testing.assert_allclose(result.values, [expected], atol=1e-12)
        print("Demand direction", direction, "response:", result.values.tolist())


if __name__ == "__main__":
    main()
