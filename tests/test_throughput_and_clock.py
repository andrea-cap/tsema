"""Original analytical oracles for the annual clock and exact batch execution."""

import math
from datetime import date

import numpy as np
import pytest

import tsema as ts


def affine_problem(domain=None):
    cal = ts.Calendar.fixed(4)
    idx = ts.PeriodIndex(cal, (2000, 1), 4)
    model = ts.ModelSpec(
        (
            ts.Variable("y", "endo", domain=domain),
            ts.Variable("z", "endo"),
            ts.Variable("x", "exo"),
            ts.Variable("u", "exo"),
        ),
        (
            ts.Equation("y", ts.parse_expression("1+2*x+0.2*lag(y,1)")),
            ts.Equation("z", ts.parse_expression("0.25*y+u")),
        ),
    )
    history = ts.Series(np.zeros(5), index=ts.PeriodIndex(cal, (1999, 4), 5))
    return ts.prepare(model, {"y": history, "x": 1.0, "u": 2.0}, index=idx)


def test_annual_slots_are_not_silently_converted_to_dates():
    cal = ts.Calendar.daily()
    idx = ts.PeriodIndex(cal, (2019, 365), 3)
    assert [p.label for p in idx] == [(2019, 365), (2019, 366), (2020, 1)]
    assert cal.containing(date(2019, 12, 31)).label == (2019, 365)
    with pytest.raises(ts.InvalidIndex, match="no civil date"):
        cal.bounds((2019, 366))
    assert cal.bounds((2020, 366)) == (date(2020, 12, 31),) * 2
    assert ts.Calendar.weekly().period((2021, 53)).shift(1).label == (2022, 1)
    s = ts.Series(np.ones(366), index=ts.PeriodIndex(cal, (2019, 1), 366))
    assert len(s["2019"]) == 366
    assert len(s["2019-12"]) == 32
    assert s.cumulative(reduction="sum", reset="month").values[-1] == 32
    assert (
        len(ts.PeriodIndex(ts.Calendar.gregorian_day(), date(2019, 1, 1), 365)) == 365
    )


def test_daily_clock_interpolation_counts_the_extra_slot():
    s = ts.Series(
        [10.0, 42.0], index=ts.PeriodIndex(ts.Calendar.fixed(12), (2019, 12), 2)
    )
    result = ts.resample(
        s,
        calendar=ts.Calendar.daily(),
        interpolation="linear_begin",
        observed_at=[date(2019, 12, 1), date(2020, 1, 1)],
        evaluation="begin",
    )
    assert result.at((2019, 365)) == 40.0
    assert result.at((2019, 366)) == 41.0
    assert result.at((2020, 1)) == 42.0
    with pytest.raises(ValueError, match="annual"):
        ts.resample(
            s,
            calendar=ts.Calendar.daily(),
            interpolation="repeat",
            flow_allocation="level",
            coordinates="civil",
        )


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("missing", ["skip", "propagate"])
@pytest.mark.parametrize("offsets", [[-2, -1, 0], [1, 0, -1], [-3, 0, 2]])
def test_rolling_matches_independent_fsum(reduction, missing, offsets):
    a = np.array([1e20, 1, 2, np.nan, 4, 5, np.nan, 7, 8, 9, 10.0])
    s = ts.Series(a, index=ts.PeriodIndex(ts.Calendar.fixed(12), (2000, 1), len(a)))
    actual = s.rolling(offsets, reduction=reduction, missing=missing)
    expected = []
    for i in range(max(0, -min(offsets)), min(len(a), len(a) - max(offsets))):
        values = [a[i + j] for j in offsets]
        finite = [v for v in values if not np.isnan(v)]
        expected.append(
            np.nan
            if not finite or (missing == "propagate" and len(finite) != len(values))
            else math.fsum(finite) / (len(finite) if reduction == "mean" else 1)
        )
    np.testing.assert_allclose(actual.values, expected, equal_nan=True, rtol=1e-14)


@pytest.mark.parametrize("batch_size", [1, 3, 64])
@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_mixed_batch_shocks_match_scalar_and_recurrence(batch_size, mode):
    problem = affine_problem()
    draws = np.arange(7 * 4 * 2).reshape(7, 4, 2) / 100.0
    kwargs = dict(
        shocks=(ts.ShockSpec(("x",), "exo"), ts.ShockSpec(("y",), "adjustment")),
        samples=7,
        draws=draws,
        retain=True,
        covariance_mode=mode,
    )
    batch = ts.run_experiment(
        problem, **kwargs, execution="batch", batch_size=batch_size
    )
    scalar = ts.run_experiment(problem, **kwargs, execution="scalar")
    for i, path in enumerate(batch.trajectories):
        expected = []
        past = 0.0
        for t in range(4):
            past = 1 + 2 * (1 + draws[i, t, 0]) + 0.2 * past + draws[i, t, 1]
            expected.append(past)
        np.testing.assert_allclose(path["y"].values, expected, atol=1e-9)
        np.testing.assert_allclose(
            path["z"].values, 0.25 * np.asarray(expected) + 2, atol=1e-9
        )
    np.testing.assert_allclose(batch.mean, scalar.mean, atol=1e-9)
    np.testing.assert_allclose(batch.variance, scalar.variance, atol=1e-9)
    assert batch.provenance["execution"] == "batch"


def test_batch_generator_and_independent_failure_accounting():
    problem = affine_problem(domain=(0.0, 100.0))
    kwargs = dict(
        shocks=ts.ShockSpec(("x",), "exo"),
        samples=11,
        covariance=[[0.2]],
        failure="collect",
    )
    a = np.random.default_rng(712)
    b = np.random.default_rng(712)
    batch = ts.run_experiment(problem, **kwargs, rng=a, execution="batch", batch_size=3)
    scalar = ts.run_experiment(problem, **kwargs, rng=b, execution="scalar")
    np.testing.assert_allclose(batch.mean, scalar.mean, atol=1e-8)
    assert a.bit_generator.state == b.bit_generator.state
    draws = np.zeros((3, 4, 1))
    draws[1, :, 0] = -10.0
    result = ts.run_experiment(
        problem,
        shocks=ts.ShockSpec(("x",), "exo"),
        samples=3,
        draws=draws,
        execution="batch",
        failure="collect",
    )
    assert result.successful == 2 and set(result.failures) == {1}
    with pytest.raises(ts.ModelValidationError, match="memory|budget"):
        ts.run_experiment(
            problem,
            **kwargs,
            rng=np.random.default_rng(1),
            execution="batch",
            memory_budget_bytes=2,
        )


def test_batch_policy_absolute_coordinates_match_scalar():
    p = affine_problem()
    instruments = [ts.Control("x", t) for t in p.index]
    candidates = [[1.0] * 4, [2.0] * 4, [3.0] * 4]
    kwargs = dict(
        controls=instruments,
        bounds=([0.0] * 4, [4.0] * 4),
        objective=ts.parse_expression("z"),
        candidates=candidates,
    )
    a = ts.search_policy(p, **kwargs, execution="batch", batch_size=2)
    b = ts.search_policy(p, **kwargs, execution="scalar")
    np.testing.assert_allclose(a.values, [3.0] * 4)
    np.testing.assert_allclose(a.objective, b.objective, atol=1e-8)


def test_implicit_and_central_are_explicit_and_agree():
    p = affine_problem()
    kwargs = dict(
        outputs=[ts.Output("z", p.index.last)],
        controls=[ts.Control("x", p.index.first)],
    )
    a = ts.differentiate(p, **kwargs, method="implicit")
    b = ts.differentiate(p, **kwargs, method="central")
    np.testing.assert_allclose(a.values, [[0.25 * 2 * 0.2**3]], atol=1e-9)
    np.testing.assert_allclose(a.values, b.values, atol=1e-8)
    assert a.method == "implicit"
    with pytest.raises(ts.ModelValidationError, match="steps"):
        ts.differentiate(p, **kwargs, steps=[1e-4])


def test_implicit_rejects_a_switch_in_solved_endogenous_state():
    idx = ts.PeriodIndex(ts.Calendar.fixed(1), (2000, 1), 1)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"), ts.Variable("x", "exo")),
        (
            ts.Equation(
                "y",
                branches=(
                    ts.Branch(ts.parse_expression("y>=0"), ts.parse_expression("x")),
                    ts.Branch(ts.parse_expression("y<0"), ts.parse_expression("2*x")),
                ),
            ),
        ),
    )
    problem = ts.prepare(model, {"x": 0.0, "y": 0.0}, index=idx)
    with pytest.raises(ts.ModelValidationError, match="regime crossing"):
        ts.differentiate(
            problem,
            outputs=[ts.Output("y", idx.first)],
            controls=[ts.Control("x", idx.first)],
        )


def test_year_day_roundtrip_preserves_non_civil_slot(tmp_path):
    values = ts.Series(
        [1.0, 2.0, 3.0], index=ts.PeriodIndex(ts.Calendar.daily(), (2019, 365), 3)
    )
    ts.write_csv(ts.Dataset({"x": values}), tmp_path / "data")
    restored = ts.read_csv(tmp_path / "data")["x"]
    assert restored.index == values.index
    np.testing.assert_array_equal(restored.values, values.values)


def test_year_day_non_civil_slot_cannot_be_exported_to_a_civil_frame():
    pytest.importorskip("pandas")
    values = ts.Series(
        [1.0, 2.0, 3.0], index=ts.PeriodIndex(ts.Calendar.daily(), (2019, 365), 3)
    )
    with pytest.raises(ts.InvalidIndex):
        ts.to_frame(ts.Dataset({"x": values}), index="datetime")


def test_ar_error_policy_is_independent_of_lag_mode():
    idx = ts.PeriodIndex(ts.Calendar.fixed(1), (2001, 1), 3)
    model = ts.ModelSpec(
        (ts.Variable("y", "endo"),), (ts.Equation("y", ts.Constant(0.0)),)
    )
    errors = ts.ErrorState(
        (0.5,),
        ts.Series([2.0, 4.0, 6.0], index=ts.PeriodIndex(idx.calendar, (2000, 1), 3)),
    )
    for mode in ["static", "dynamic", "forecast"]:
        propagated = ts.solve(
            ts.prepare(
                model,
                {},
                index=idx,
                mode=mode,
                error_state={"y": errors},
                error_policy="propagate",
            )
        )
        observed = ts.solve(
            ts.prepare(
                model,
                {},
                index=idx,
                mode=mode,
                error_state={"y": errors},
                error_policy="observed",
            )
        )
        np.testing.assert_allclose(propagated.trajectory["y"].values, [1.0, 0.5, 0.25])
        np.testing.assert_allclose(observed.trajectory["y"].values, [1.0, 2.0, 3.0])


def test_year_period_index_includes_the_annual_padding_slot():
    s = ts.Series([7.0, 8.0], index=ts.PeriodIndex(ts.Calendar.daily(), (2019, 365), 2))
    assert s[[2019, 366]] == 8.0
    assert s[[2019, 365]] == 7.0


def test_contiguous_rolling_recovers_small_residual_inside_cancellation():
    s = ts.Series(
        [1e20, 1.0, -1e20], index=ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 3)
    )
    assert s.rolling([-2, -1, 0], reduction="sum").values[0] == 1.0


def test_declared_input_domains_apply_to_scalar_and_batch_evaluations():
    index = ts.PeriodIndex(ts.Calendar.fixed(4), (2000, 1), 1)
    model = ts.ModelSpec(
        (
            ts.Variable("y", "endo"),
            ts.Variable("x", "exo", domain=(0.0, 2.0)),
        ),
        (ts.Equation("y", ts.parse_expression("2*x")),),
    )
    with pytest.raises(ts.DomainError):
        ts.solve(ts.prepare(model, {"x": 3.0}, index=index))
    p = ts.prepare(model, {"x": 1.0}, index=index)
    for execution in ["batch", "scalar"]:
        result = ts.run_experiment(
            p,
            shocks=ts.ShockSpec(("x",), "exo"),
            samples=3,
            draws=np.array([0.0, 2.0, -2.0]).reshape(3, 1, 1),
            execution=execution,
            failure="collect",
        )
        assert result.successful == 1 and set(result.failures) == {1, 2}
