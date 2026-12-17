# Prepare, aggregate and exchange time-series data

<!-- executable-example -->

We will read monthly observations, choose an explicit missing-value treatment,
produce quarterly flows and stocks, and export a new table. For data workflows
we do not need an econometric model or equations.

## Read the source observations

Save this CSV in your working directory. It is also bundled in
[examples/models/data-preparation](../../../examples/models/data-preparation).
`flow` and `backup` are monthly amounts in the same units, `stock` is a level
observed at the end of month. A missing cell is not zero.

**`monthly.csv`**:

```csv
year,M,flow,year,M,stock,year,M,backup
2024,1,10,2024,1,100,2024,1,10
2024,2,20,2024,2,110,2024,2,20
2024,3,NA,2024,3,NA,2024,3,30
2024,4,40,2024,4,130,2024,4,40
2024,5,50,2024,5,140,2024,5,50
2024,6,60,2024,6,150,2024,6,60
```

```python
import numpy as np
from tsema import Calendar, Dataset, read_csv, resample, write_csv

monthly = read_csv("monthly.csv")
assert np.isnan(monthly["flow"].at((2024, 3)))
quarterly = Calendar.from_frequency("Q")
unfilled = resample(monthly["flow"], calendar=quarterly, reduction="sum")
np.testing.assert_array_equal(unfilled.values, [np.nan, 150])
```

The first quarter includes all three calendar months but contains a missing value.
Missingness and an incomplete period are separate issues. A sum propagates that
missing value by default; no observation is filled automatically.

## Select an explicit fallback source

```python
flow = monthly.coalesce(("flow", "backup"))
np.testing.assert_array_equal(flow.values, [10, 20, 30, 40, 50, 60])
flows = resample(flow, calendar=quarterly, reduction="sum")
np.testing.assert_array_equal(flows.values, [60, 150])
assert np.isnan(monthly["flow"].at((2024, 3)))
```

`coalesce` takes the first finite value in the specified source order. However, using a
backup is a tricky data decision and a application should try to preserve its
source and quality information. The original dataset remains unchanged. An
alternative `missing="skip"` sum would use only available amounts, giving 30
for Q1 rather than reconstructing its missing monthly flow.

## Distinguish an endpoint stock from the last available stock

```python
endpoints = resample(
    monthly["stock"], calendar=quarterly, reduction="stock", stock_policy="endpoint",
)
available = resample(
    monthly["stock"], calendar=quarterly, reduction="stock", stock_policy="last_observed",
)
np.testing.assert_array_equal(endpoints.values, [np.nan, 150])
np.testing.assert_array_equal(available.values, [110, 150])
```

The March endpoint is missing. February's 110 is the latest observed level in
Q1, but it is not a March observation. Choose the stock policy to match the
question; summing monthly stock levels does not produce a quarterly stock.

## Calculate a rolling mean and combine comparable flows

```python
rolling = flow.rolling(window=3, reduction="mean")
np.testing.assert_allclose(rolling.values, [20, 30, 40, 50])
components = Dataset({"domestic": flows, "foreign": 0.1 * flows})
total = components.combine(("domestic", "foreign"), reduction="sum")
np.testing.assert_allclose(total.values, [66, 165])
```

`window=3` includes the current month and the two preceding months. The result
begins in March because all three months must exist. To choose a custom window,
pass `offsets` instead of `window`. Offsets can select **nonconsecutive** periods.
For example, `flow.rolling(offsets=(-2, 0), reduction="mean")` averages each month
with the one two months earlier, skipping the intervening month.

The combined components have matching calendars, units and quarterly observation periods.
Weighted combinations and missing-value policies are explicit API options.

## Export the result

```python
write_csv(Dataset({"total": total}), "quarterly.csv")
restored = read_csv("quarterly.csv")
assert restored["total"].index == total.index
np.testing.assert_array_equal(restored["total"].values, total.values)
```

Each series occupies a `year,frequency,name` triplet. Frequency is read from
the header, using the [supported codes and counts](../../concepts-and-methods/time-and-data.md#supported-frequencies).
CSV preserves each series' calendar, observation periods and missing values;
descriptive metadata can be stored in a model TOML. See
[calendar and missing-value assumptions](../../concepts-and-methods/time-and-data.md) and
[dataset exchange](../model-specification/files.md#exchange-datasets-without-a-model).

## Choose a rolling calculation method

For contiguous rolling sum/mean, `method="auto"` uses direct convolution below
width 1024 and screened block prefixes for wider windows. `"direct"` and
`"prefix"` are explicit alternatives. Irregular windows use the general reducer.
`cancellation_rtol` screens roundoff; uncertain sums are recomputed accurately.
It is not an econometric acceptance tolerance, and the crossover is a heuristic.

## Combine and transport observations

`combine_series` supports sum/mean/min/max with explicit choice of common observation periods and
missing-value policy. A weighted mean uses the available weights when missing
values are skipped; zero-weight inputs are inactive. `coalesce_series` uses
the first finite observation in the named order. `merge` precedence instead
preserves the selected value even when it is missing.

Series and datasets support deepcopy and trusted Python pickle transport,
restoring read-only values and metadata. Do not use Pickle as a safe interchange format
for untrusted input. For files, use [TOML and CSV](../model-specification/files.md).
