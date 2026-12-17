"""Original two-flow system with analytically known moments and inverse targets."""

import numpy as np

from tsema import (
    Calendar,
    Control,
    Equation,
    ModelSpec,
    Output,
    PathConstraint,
    PeriodIndex,
    ShockSpec,
    SolverOptions,
    Variable,
    parse_expression,
    prepare,
    run_experiment,
    search_policy,
    target,
)


def main():
    index = PeriodIndex(Calendar.fixed(4), (2028, 1), 3)
    model = ModelSpec(
        tuple(
            Variable(n, role)
            for n, role in [
                ("flow", "endo"),
                ("buffer", "endo"),
                ("driver", "exo"),
                ("reserve", "exo"),
            ]
        ),
        (
            Equation("flow", parse_expression("1.2*driver+0.1*buffer")),
            Equation("buffer", parse_expression("0.2*flow+reserve")),
        ),
    )
    problem = prepare(model, {"driver": 2.0, "reserve": 1.0}, index=index)
    solver = SolverOptions(linear_solver="sparse")
    shocks = (ShockSpec(("driver",), "exo"), ShockSpec(("buffer",), "adjustment"))
    draws = np.tile(
        np.array([[-1, 2], [0, 0], [1, -2]], dtype=float)[:, None, :],
        (1, len(index), 1),
    )
    result = run_experiment(
        problem,
        shocks=shocks,
        samples=3,
        draws=draws,
        solver=solver,
        covariance_mode="diagonal",
    )
    np.testing.assert_allclose(result.mean[::2], 125 / 49)
    np.testing.assert_allclose(result.variance[::2], 2500 / 2401)
    assert result.covariance is None
    instruments = [Control(n, index.first) for n in ["driver", "reserve"]]
    inverse = target(
        problem,
        outputs=[Output(n, index.first) for n in ["flow", "buffer"]],
        desired=[3, 2],
        controls=instruments,
        method="simultaneous",
        solver=solver,
    )
    np.testing.assert_allclose(inverse.values, [7 / 3, 1.4], rtol=1e-8)
    admissible = PathConstraint(
        "budget",
        parse_expression("driver+reserve < 5"),
        relation="predicate",
        scope="controls",
    )
    policy = search_policy(
        problem,
        controls=instruments,
        bounds=([0, 0], [4, 3]),
        objective=parse_expression("flow"),
        candidates=[[1, 0], [2, 1], [3, 2]],
        constraints=[admissible],
        solver=solver,
    )
    np.testing.assert_allclose(policy.values, [2, 1])
    print("Mean flow:", result.mean[0])
    print("Flow variance:", result.variance[0])
    print("Target instruments:", inverse.values.tolist())
    print("Feasible sampled policy:", policy.values.tolist())


if __name__ == "__main__":
    main()
