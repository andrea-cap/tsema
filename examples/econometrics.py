"""Estimate a linear model, simulate a response and solve an inverse target."""

import numpy as np

from tsema import (
    Calendar,
    Control,
    Dataset,
    Model,
    Output,
    PeriodIndex,
    Series,
    differentiate,
    solve,
    target,
)


def main() -> None:
    """Use analytical data authored for tsema; no external model or dataset."""
    index = PeriodIndex(Calendar.fixed(1), start=(2010, 1), length=4)
    data = {
        "x": Series([-3, -1, 1, 3], index=index),
        "y": Series([-4, -1, 3, 8], index=index),
    }
    model = Model.from_equations(
        "y = a + b*x",
        inputs=("x",),
        parameters={"a": None, "b": None},
        data=Dataset(data),
    )
    estimated = model.fit(index=index, estimate=("a", "b"))
    print({name: round(value, 6) for name, value in estimated.parameters.items()})
    # {'a': 1.5, 'b': 2.0}
    horizon = PeriodIndex(index.calendar, start=(2014, 1), length=1)
    problem = model.prepare(
        data={"x": 2.0}, index=horizon, parameters=estimated.parameters
    )
    print(
        "Simulated y:",
        np.round(
            solve(problem, solver=model.solver).trajectory["y"].values, 6
        ).tolist(),
    )
    # Simulated y: [5.5]
    instruments = [Control("x", horizon.first)]
    outputs = [Output("y", horizon.first)]
    print(
        "Sensitivity:",
        np.round(
            differentiate(
                problem, outputs=outputs, controls=instruments, solver=model.solver
            ).values,
            6,
        ).tolist(),
    )
    # Sensitivity: [[2.0]]
    achieved = target(
        problem,
        outputs=outputs,
        desired=[11.5],
        controls=instruments,
        solver=model.solver,
    )
    print("Required x:", np.round(achieved.values, 6).tolist())
    # Required x: [5.0]


if __name__ == "__main__":
    main()
