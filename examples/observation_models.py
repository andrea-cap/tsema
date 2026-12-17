"""An original percentage-response fit and forecast, preserving error units."""

import numpy as np

from tsema import (
    Calendar,
    Equation,
    ModelSpec,
    ObservationTransform,
    Parameter,
    PeriodIndex,
    RegressionSpec,
    Series,
    Variable,
    fit,
    parse_expression,
    prepare,
    solve,
)


def main() -> None:
    index = PeriodIndex(Calendar.fixed(1), (2030, 1), 3)
    # Observations for estimation and the preceding level needed for percent changes.
    # No level is supplied inside the later forecast horizon.
    levels = Series([10, 20, 10, 30], index=PeriodIndex(index.calendar, (2029, 1), 4))
    model = ModelSpec(
        (Variable("level", "endo"),),
        (
            Equation(
                "level",
                parse_expression("mean_rate"),
                transform=ObservationTransform("percent_change"),
            ),
        ),
        parameters=(Parameter("mean_rate"),),
        regressions=(RegressionSpec("level", ("mean_rate",)),),
    )
    fitted = fit(model, {"level": levels}, index=index)
    np.testing.assert_allclose(fitted.parameters["mean_rate"], 250 / 3)
    horizon = PeriodIndex(index.calendar, (2033, 1), 1)
    forecast = solve(
        prepare(
            model,
            {"level": levels},
            index=horizon,
            mode="forecast",
            parameters=fitted.parameters,
        )
    )
    np.testing.assert_allclose(forecast.trajectory["level"].values, [55])
    print("Mean percentage change:", round(fitted.parameters["mean_rate"], 6))
    print("Forecast level:", round(forecast.trajectory["level"].values[0], 6))


if __name__ == "__main__":
    main()
