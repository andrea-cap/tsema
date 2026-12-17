# US real consumption and disposable income

`data.csv` contains 203 quarterly observations, 1959 Q1–2009 Q3, selected from
[statsmodels macrodata at tag v0.14.6](https://github.com/statsmodels/statsmodels/blob/v0.14.6/statsmodels/datasets/macrodata/macrodata.csv).
The upstream dataset description identifies FRED, maintained by the Federal
Reserve Bank of St. Louis, as the source for these two series and records an
access date of December 15, 2009. The dataset carries a public-domain declaration.
The bundled CSV is one historical snapshot used for every forecast origin.
See the [upstream dataset notes](https://github.com/statsmodels/statsmodels/blob/v0.14.6/statsmodels/datasets/macrodata/data.py).

- `consumption`: `realcons`, real personal consumption expenditures.
- `income`: `realdpi`, real disposable personal income.
- Units: billions of chained 2005 US dollars, seasonally adjusted annual rates.
- The TSEMA CSV keeps the numeric values and writes each series as an integer
  year, an integer quarter and a value. Both series cover the same 203 quarters.
- The upstream CSV was retrieved on December 4, 2026. The example reads the
  bundled copy directly.
- Source CSV SHA-256: `d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708`.
- Native CSV SHA-256: `b175e49d57941262b6ed6cccacd2052020bc43bdcf864ea9a49a111d0fe9513c`.

## Run the examples

From the project directory, run `.venv/bin/python examples/us_consumption.py`
for the quarterly backtest. The growth rates are `100 * diff(log(level))`.
Forecast origins run from 1990 Q4 through 2008 Q3. The exercise uses four-quarter
horizons, with the final outcome in 2009 Q3. See the
[backtest guide](../../../docs/user-guide/forecasting/backtesting.md).

Install the [optional example requirements](../../requirements.txt) and add
`--ecm` to run the error-correction example. It uses log levels and unscaled
first differences. The long-run regression uses 1959 Q1 through 1990 Q4. The
short-run fit starts one quarter later to allow for lags. See the
[ECM guide](../../../docs/user-guide/estimation/error-correction.md).
