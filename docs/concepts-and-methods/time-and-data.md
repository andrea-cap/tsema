# Time indices, observation periods and missing values

A regular time series consists of a calendar, a starting period and consecutive
observations. Its time index is distinct from array positions or civil dates.
Positions count from zero; year/period labels identify observations; named
period intervals include both endpoints.

Real-valued observations and calculations use float64. Undefined real arithmetic
fails; missing observations are not zeros. Series and datasets retain metadata
alongside their immutable observations.

## Frequency and explicit indices

`Series(values, start=(year, period), freq="Q")` derives its regular index from
the length of the observations. Supply the start and frequency explicitly.

### Supported frequencies

`freq` accepts the following case-insensitive codes or positive integer counts.
A dash means there is no letter code: pass the integer count instead.

| Code | Periods per year / integer `freq` | Meaning |
|---|---|---|
| `Y` | 1 | Annual |
| `S` | 2 | Half-yearly |
| `Q` | 4 | Quarterly |
| `M` | 12 | Monthly |
| — | 24 | Half-monthly: days 1–15 and the rest of each month |
| — | 36 | Ten-day partitions: days 1–10, 11–20 and the rest of each month |
| `W` | 53 | Annual weekly slots |
| `D` | 366 | Annual daily slots |
| — | Any other positive integer `n` | Fixed annual partitions; for example, `freq=6` gives six periods per year |

For example, `freq="Q"`, `freq="q"` and `freq=4` select the same calendar.
CSV uses these codes or counts in the period-column header of each series;
`read_csv(path)` reads the declaration without guessing frequency from rows.
Explicit calendar identifiers distinguish Gregorian days and ISO weeks;
see the [CSV format](../user-guide/model-specification/files.md#exchange-datasets-without-a-model).
Daily and weekly codes use the fixed annual counts above, not actual Gregorian
days or ISO weeks; see [civil calendars](#annual-clocks-and-civil-calendars).

### Labels and explicit indices

Printed series, estimation summaries and diagnostic messages use `(year, period)`
for annual partitions, including the 53-week and 366-day calendars. Civil dates
and ISO weeks retain ISO notation, such as `2026-01-15` and `2026-W03`.
TOML and pandas string indices use parseable labels such as `2026-P01`.
Native CSV stores the year and period in separate columns.

Position `i` belongs to `index.first.shift(i)`. Positional slices exclude their
stop; labelled period ranges include both endpoints.

`series.start` and `series.end` return labels, not array positions or Period
objects. An empty series retains its origin and has `end=None`. `series.freq`
returns the integer annual count; for actual Gregorian days and ISO weeks it
returns None because the annual count varies. Use `series.calendar` for the
full calendar semantics, and `series.index` for typed periods and positions.
Equal frequency counts alone do not establish calendar compatibility.

For advanced calendars, construct a `PeriodIndex` explicitly and pass it as
`index` instead of `start`/`freq`; mixing the two descriptions is an error.
Labels are validated without overflowing periods into the following year.

## Changes, growth and window support

For lag `k`, `difference(x)[t] = x[t] - x[t-k]`; repeated differences apply that
operator repeatedly. Log growth is `log(x[t]) - log(x[t-k])`, requiring positive
values. Percent growth is `100*(x[t]/x[t-k] - 1)`, requiring a nonzero denominator.
Annualized percent growth at `m` periods per year is
`100*((x[t]/x[t-k])**(m/k) - 1)`, requiring a positive ratio. `annualize=True`
applies only to percent growth on calendars with a constant number of periods
per year.

Window reductions require complete window support. Skipping missing values
uses available finite observations; an all-missing window remains missing.
A cumulative skip policy stays missing until the first available observation.
Aggregation completeness is distinct from missingness. Flows, period-end stocks
and duration-weighted means therefore need different explicit policies.

## Annual clocks and civil calendars

With `Calendar.daily()`, a non-leap year's slot 366 is a valid annual coordinate
without a corresponding civil date. It does not create an observation or imply
carry-forward. `Calendar.weekly()` counts seven-day slots from January 1, with
the final civil span truncated at year end; these are not ISO week labels.

Use `Calendar.gregorian_day()` for actual Gregorian days (365 or 366 per year),
or `Calendar.iso_week()` for ISO week-years (52 or 53 weeks). Neither has a
`freq` code or a constant `series.freq`; construct an explicit `PeriodIndex`.
Choose the calendar before aligning or aggregating data. A shared numeric
ordinal is not a calendar conversion.

## Three different forms of absence

Here, a series' **time support** is the set of periods represented by its index;
it is not the support of a probability distribution. An empty series has no
indexed observations but retains its starting period. A missing observation has
an indexed period but no observed value. A required initial or terminal value
outside those indexed periods is unavailable. These distinctions affect window
operations, forecasts and serialization.

Arithmetic aligns series with matching calendars over the selected periods. An
outer alignment creates missing values for periods absent from either series.
In three-valued boolean logic, `False AND missing` is `False` and
`True OR missing` is `True`. An unknown operand propagates when the other
operand does not determine the result.

## Aggregation and stock observations

Flows aggregate over an interval; stocks describe a position in time. A stock
at a period endpoint is different from the latest finite observation anywhere
inside that period. `stock_policy="endpoint"` and `"last_observed"` express that choice.

Missing-value policy and period completeness answer different questions.
Skipping missing values cannot make an incomplete period complete. Likewise,
interpolation uses explicit anchors and an extrapolation policy; no civil date
is invented for an abstract annual slot.

## Rolling sums and roundoff

Subtracting large prefixes can lose information even when observations inside
a window are small and positive. The prefix method screens accumulated error
as well as within-window cancellation, and recomputes uncertain sums with
`math.fsum`. Counts use integer arithmetic; complete-window support and missing
policies are the same for both rolling methods.
[NumPy's cumulative-sum notes](https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html)
explain why cumulative and pairwise sums can differ in floating-point arithmetic.

See [calendar API](../api-reference/api.md) and the [series introduction](../user-guide/getting-started/series.md).
