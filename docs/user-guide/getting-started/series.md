# Create a series and calculate changes

<!-- executable-example -->

Suppose a quarterly activity index doubles each quarter. We will label the
observations, select a date range and calculate its changes.

## Define time-indexed observations

```python
from tsema import Series

activity = Series([5, 10, 20, 40], start=(2021, 2), freq="Q")
print(activity.start, activity.end)
# (2021, 2) (2022, 1)
assert activity.freq == 4
```

A label such as `(2024, 2)` means year 2024, period 2. For quarterly data that is
the second quarter. The four numbers cover four consecutive quarters, beginning in 2021 Q2.
`freq="Q"` means quarterly; `freq=4` means the same thing.

Other codes are: `Y` (annual), `S` (half-yearly), `M` (monthly), `W` (weekly) and `D` (daily).

Weekly and daily codes use 53 and 366 labelled slots per year. If your analysis
requires actual Gregorian days or ISO weeks instead, choose the corresponding
[calendar explicitly](../../concepts-and-methods/time-and-data.md).

## Read values and a date range

```python
print(activity.at((2021, 3)))
# 10.0
selected = activity.between((2021, 3), (2021, 4))
assert selected.values.tolist() == [10, 20]
assert activity[0] == 5
```

`at` reads a year/period label. `between` includes both endpoints. An integer
inside square brackets is an array position, starting from zero.
`.values` gives the NumPy array; `.tolist()` displays it as an ordinary list.

## Calculate changes

```python
changes = activity.difference()
growth = activity.growth(kind="percent")
print(changes.values.tolist())
# [5.0, 10.0, 20.0]
assert growth.values.tolist() == [100, 100, 100]
```

The changes are 5, 10 and 20 index points; the growth rates are all 100 percent.
The first observation has no predecessor in the supplied series, so the result
starts one quarter later.

## Make a correction without losing the original

```python
corrected = activity.replace_periods((2021, 3), (2021, 4), values=12)
assert corrected.values.tolist() == [5, 12, 12, 40]
assert activity.values.tolist() == [5, 10, 20, 40]
```

TSEMA returns a new series so that original values, labels and metadata remain
unchanged.

## Compare series by period

```python
from tsema import Dataset

print(activity)
print(Dataset({"activity": activity, "change": changes}))
```

The header shows `Q` for quarterly observations. The first change appears as
`—` because the change series starts in 2021 Q3. A missing observation within
a series appears as `NaN`. For large datasets, `…` marks omitted rows or columns.

If the series use different calendars, the table lists each series' frequency,
start, end and observation count. Printing leaves the data unchanged.

Next, [solve a model](models.md) that generates an activity path.
