"""Offline US consumption backtests and optional empirical ECM diagnostics.

Run python examples/us_consumption.py; add --ecm for the statsmodels diagnostics
installed by examples/requirements.txt. Data sources and hashes accompany the CSV.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from tsema import BacktestResult, Dataset, Model, Series, backtest, fit_linear, read_csv

FILES = Path(__file__).resolve().parent / "models" / "us-consumption"


def observations() -> Dataset:
    """Return log levels from the pinned public-domain historical snapshot."""
    levels = read_csv(FILES / "data.csv")
    return Dataset(
        {name: Series(np.log(s.values), index=s.index) for name, s in levels.items()}
    )


def evaluate(information: str = "ex_ante") -> BacktestResult:
    """Refit at 1990 Q4–2008 Q3; score horizons 1–4 through 2009 Q3."""
    levels = observations()
    growth = Dataset(
        {f"{name}_growth": 100 * s.difference() for name, s in levels.items()}
    )
    index = growth["consumption_growth"].index
    origins = tuple(p for p in index if (1990, 4) <= p.label <= (2008, 3))

    def future_inputs(history: Dataset, horizon):
        # A random walk in the income level implies zero future log growth.
        return Dataset({"income_growth": Series(np.zeros(len(horizon)), index=horizon)})

    return backtest(
        Model.from_file(FILES / "growth.toml"),
        growth,
        target="consumption_growth",
        origins=origins,
        horizon=4,
        information=information,
        future_inputs=future_inputs if information == "ex_ante" else None,
        fit_options={"estimate": ("a", "persistence", "income_effect")},
        estimation_start=(1959, 3),
    )


def empirical_ecm() -> dict:
    """Fit a conditional two-step ECM and inspect long-run and residual hypotheses.

    Optional statsmodels supplies predeclared unit-root/cointegration and residual
    tests; their results are evidence to assess, not imposed pass/fail conditions.
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
    from statsmodels.tsa.stattools import adfuller, coint

    data = observations()
    # Fix the estimation interval before testing: do not choose it to get rejection.
    end = (1990, 4)
    y = data["consumption"].between((1959, 1), end)
    x = data["income"].between((1959, 1), end)
    design = np.column_stack([np.ones(len(x)), x.values])
    long_run = fit_linear(y.values, design)
    model = Model.from_file(FILES / "ecm.toml")
    calibrated = dict(
        zip(
            ("long_run_intercept", "long_run"),
            map(float, long_run.coefficients),
            strict=True,
        )
    )
    model = replace(
        model,
        spec=replace(
            model.spec,
            parameters=tuple(
                replace(
                    parameter, value=calibrated.get(parameter.name, parameter.value)
                )
                for parameter in model.spec.parameters
            ),
        ),
    )
    fitted = model.fit(
        start=(1959, 2),
        end=end,
        data=data,
        estimate=("a", "adjustment", "short_run"),
    )
    equation = fitted.equations["consumption"]
    sample = equation.sample
    assert sample is not None
    # The retained response excludes the calibrated lagged-level offset.
    auxiliary = OLS(sample.response, sample.design, hasconst=True).fit()
    np.testing.assert_allclose(auxiliary.resid, equation.residuals, atol=1e-10)
    return {
        "fitted": fitted,
        "long_run": long_run.coefficients,
        "adf_consumption": adfuller(
            y.values, maxlag=4, regression="ct", autolag=None, result_object=True
        ),
        "adf_income": adfuller(
            x.values, maxlag=4, regression="ct", autolag=None, result_object=True
        ),
        "adf_dconsumption": adfuller(
            np.diff(y.values),
            maxlag=4,
            regression="c",
            autolag=None,
            result_object=True,
        ),
        "adf_dincome": adfuller(
            np.diff(x.values),
            maxlag=4,
            regression="c",
            autolag=None,
            result_object=True,
        ),
        "cointegration": coint(y.values, x.values, trend="c", maxlag=4, autolag=None),
        "serial_correlation": acorr_breusch_godfrey(
            auxiliary, nlags=4, result_object=True
        ),
        "heteroskedasticity": het_breuschpagan(
            equation.residuals, sample.design, robust=True
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ecm", action="store_true", help="Run optional statsmodels ECM diagnostics"
    )
    args = parser.parse_args()
    for information in ("ex_ante", "ex_post"):
        result = evaluate(information)
        print(
            f"\n{information}: method horizon n MAE RMSE (quarterly log percentage points)"
        )
        for method, _, h, n, _, mae, rmse in result.accuracy.rows:
            print(f"{method:<16} {h} {n} {mae:.4f} {rmse:.4f}")
    if args.ecm:
        report = empirical_ecm()
        print("\nLong-run intercept and slope:", report["long_run"])
        for name, value in report.items():
            if name.startswith("adf_"):
                print(name, "statistic/pvalue:", (value.statistic, value.pvalue))
            elif name == "serial_correlation":
                print(name, "statistic/pvalue:", (value.lm, value.lmpval))
            elif name == "cointegration":
                print(name, "statistic/pvalue:", (value.coint_t, value.pvalue))
            elif name == "heteroskedasticity":
                print(name, "statistic/pvalue:", value[:2])
        print(
            "\nInterpretation: classical reference p-values are conditional on each test's assumptions."
        )
        print(
            "The level/difference ADF and Engle-Granger tests depend on integration, deterministic terms and lag specification."
        )
        print(
            "The Breusch-Godfrey p-value assumes a valid conditional auxiliary regression; it flags remaining serial dependence here."
        )
        print(
            "Koenker-Breusch-Pagan robust=True relaxes normality, not serial independence: its p-value is only indicative when serial dependence is present."
        )
        print(
            "\nConditional OLS summary: the estimated first-stage long-run relation is treated as fixed; its uncertainty is excluded."
        )
        print(
            "OLS coefficient p-values use a conventional covariance/reference; detected serial dependence and possible heteroskedasticity limit nominal coefficient p-values."
        )
        print(
            "The adjustment-coefficient p-value is NOT a cointegration test; a negative estimate does not establish a long-run equilibrium."
        )
        print(report["fitted"].summary())


if __name__ == "__main__":
    main()
