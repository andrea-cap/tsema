# Load and save models with TOML, .eq and CSV

<!-- executable-example -->

Use `Model.from_file()` to load model declarations, observations and solver
settings. Use `model.to_file()` to save them. Call `fit()` or `solve()` to
estimate parameters or calculate a trajectory.

From the project directory, run the bundled four-quarter model and check that
saving it in split format preserves the solution.

```python
import numpy as np
from tsema import Model

model = Model.from_file("examples/models/single.toml")
result = model.solve(start=(2020, 1), end=(2020, 4))
model.to_file("saved.toml")
model.to_file("portable.toml", layout="split")
restored = Model.from_file("portable.toml")
replayed = restored.solve(start=(2020, 1), end=(2020, 4))
np.testing.assert_allclose(
    replayed.trajectory["out"].values, result.trajectory["out"].values, atol=1e-10,
)
```

The model uses `out = 2` in 2019 Q4 as history and reads the driver over the
four quarters of 2020. It calculates `out` as 4, 6, 8 and 10.
The bundled split example uses `history.csv` for the historical `out` value
and `drivers.csv` for the inputs. The split writer groups series in one CSV by
default, even when their periods differ. The TOML file's parent directory must
already exist. Pass `overwrite=True` to replace existing output files.
Saved models retain calibrated values, data, metadata and solver settings.
Keep fitted results separately from the model file.

## Choose one file or several

| Layout | Contents |
|---|---|
| `inline` (default) | One TOML file containing declarations, equations and observations |
| `split` | TOML with relative references to `.eq` files for eligible equations and CSV files for observations, when present |

Both layouts use the same format, with optional data, metadata and solver
settings. `read_model_spec()` returns the mathematical declarations and loads
any referenced `.eq` files. For in-memory TOML text that references equation
files, pass their base directory to `parse_model_spec(text, base_path=...)`.
Both specification readers skip external observation files. See the
[format reference](../../api-reference/model-format.md).

## Write equations inline or in a text file

The following is a model fragment; input and parameter declarations are
still required. Put root keys before TOML tables:

```toml
name = "response"
equations = ["out = a + persistence * lag(out, 1) + driver"]
```

For a separate equation file, use `equation_files = ["system.eq"]` instead of
the inline equation. The `.eq` file uses the same expression language:

```text
# A quarterly activity equation
out = (
    a + persistence * lag(out, 1)
    + driver
)
```

Each assignment declares one endogenous output: do not repeat it in
`[[variables]]` unless it needs custom properties. The same rule applies to
inline and structured TOML equations. Inputs still need an explicit
`role = "exo"`; each coefficient must appear in `estimate` or `[[parameters]]`.
Unknown names in expressions are rejected, including names present only in data.

For example, optionally declare an output's units and bounds without repeating
its role:

```toml
[[variables]]
name = "out"
unit = "index"
domain = [0.0, 1000.0]
```

An explicitly supplied role must agree with the equation. Loading keeps the
order of explicit variable declarations and appends omitted outputs in equation
order. Saving writes complete variable declarations to preserve their order and
properties through subsequent round-trips.

In `.eq` files, comments begin with `#` and parentheses let you continue an
equation across lines. Use a structured TOML equation to attach an observation
transformation, branches or a fallback policy.

```toml
[[equations]]
output = "out"
expression = "a + persistence * lag(out, 1) + driver"
transform = "identity"
```

Use `lag(expression, periods)` and `lead(expression, periods)` for temporal
references. The complete expression is shifted: `lag(income - taxes, 2)` reads
both inputs two calendar periods earlier. Use an explicit nonnegative integer
for the period count. Scalar parameters remain constant under the shift. The
[expression grammar](../../api-reference/model-format.md#expression-grammar-ebnf)
uses Extended Backus–Naur Form (EBNF) to describe valid expressions.

A split save writes unconditional equations with the `identity` observation
transformation to `.eq`. Transformed responses and conditional equations stay
in TOML. The optional `equation_order` lists each output once to preserve the
declaration order across files.

## Store observations or refer to a CSV

Inline observations specify a calendar, first period and values. For a fixed
calendar, TOML uses a string such as `"2020-P01"` for the first period of 2020.
CSV stores these two components in separate columns.

```toml
[[data.series]]
name = "driver"
calendar = { kind = "fixed", freq = 4 }
start = "2020-P01"
values = [2.0, 3.0, 4.0, 5.0]
metadata = { unit = "index" }
```

Alternatively, refer to a column in a CSV:

```toml
[[data.series]]
name = "driver"
file = "drivers.csv"
column = "stimulus"
csv = { delimiter = ";", decimal_separator = ",", missing_values = ["", "NA"] }
```

```csv
year;Q;stimulus
2020;1;2,0
2020;2;3,0
2020;3;4,0
2020;4;5,0
```

`column` defaults to the series name. Select exactly one of `values` or `file`.
Inline values require `calendar` and `start`. CSV supplies both; optional TOML
`calendar`, `start` and `length` assert the header, first period and observation
count without changing the observations. Missing inline values use TOML `nan`;
booleans, infinity and numeric-looking strings are rejected as observations.

CSV options are `delimiter`, `decimal_separator`, `missing_values` and `gaps`.
The default rejects gaps; `gaps="fill"` inserts missing periods without filling
values forward. Each series has independent year/period/value columns, so one
CSV can hold different frequencies and observation intervals. The period-column
header is a frequency code or count, as described under
[dataset exchange](#exchange-datasets-without-a-model).

Grouped split output writes one dataset CSV. `csv_layout="individual"` writes
one file per series. Neither layout aligns or extends observations. Metadata
stays in TOML.

## Set solver, regression and metadata fields

`[solver]` accepts the fields of `SolverOptions`, including scales, derivative
policies, tolerances, sparse ordering and memory budget. Stored settings are
used by `Model.solve` and `Model.forecast`. When calling `solve(problem)`
directly, pass `solver=model.solver` to use those stored settings.

For a model with `y = a + b*x`, use the following table to select coefficients
without fixing an estimator. Call `model.fit(...)` for OLS or select a suitable
system or nonlinear estimator. The parameter table adds bounds to `b`.

```toml
[estimate]
y = ["a", "b"]

[[parameters]]
name = "b"
bounds = [0.0, 1.0]
```

TSEMA 1.0.x requires explicit `[[parameters]]` entries for every coefficient.
To share a model with those releases, omit the `[estimate]` table and select
coefficients when fitting, or provide full `[[regressions]]` declarations
alongside the parameters. Check saved files before sharing them because
`to_file()` can omit redundant parameter entries.

For instruments or AR errors, use `[[regressions]]` instead of `[estimate]`.
Regression declarations accept either `error_order` or an `error` table, never
both. For example, an IV-AR fragment with instruments in levels is:

```toml
[[regressions]]
equation = "y"
estimate = ["a", "b"]
method = "iv"
instruments = ["1", "z"]
[regressions.error]
order = 2
instrument_policy = "levels"
convergence = "joint"
atol = 1e-10
rtol = 1e-8
```

The regression declares `a` and `b`. Declare the inputs and supply observations
before fitting.
The instrument `"1"` adds a constant column explicitly. The default policy
`"filtered"` filters the instruments along with the response and regressors.
`"levels"` uses the instruments in levels and requires IV with positive AR order.
`ar_atol`/`ar_rtol` may override the AR update thresholds. See
[AR configuration](../estimation/linear-models.md#configure-ar-errors-and-iv-moments).

Metadata accepts strings, booleans and finite numbers. Integers must fit a
signed 64-bit integer. Use `metadata_nulls=["key"]` for metadata keys whose
value is `None` and omit those keys from the metadata table.

## Resolve paths and diagnose errors

References resolve relative to the TOML directory, so a split model can be moved
with its files. External paths are rejected unless
`allow_external_paths=True` explicitly permits them. Loading accepts no network
resources, imports, environment interpolation or executable code.

Unknown fields, duplicate names, incomplete records and invalid domains
produce source/field diagnostics. `limits=ExpressionLimits(...)` sets finite
syntax, expansion and cumulative file-byte budgets. A document may tighten its
own limits, but cannot relax the caller's limits. Semantic round-trips preserve
model behavior, not source comments, original filenames or formatting.

## Exchange datasets without a model

`read_csv` and `write_csv` use one self-contained CSV, with no companion files:

```csv
year,Q,gdp,year,M,prices
2024,1,100,2024,1,110
2024,2,102,2024,2,111
,,,2024,3,112
```

Each triplet has headers for the year, the frequency and the series name. Use
a [frequency code or annual count](../../concepts-and-methods/time-and-data.md#supported-frequencies)
as the second header. Within each triplet, the default requires consecutive
periods in increasing order. Separate triplets may cover different dates. Pad
shorter series with blank trailing triplets. To mark a missing observation,
keep its year and period and leave only the value blank.
`columns={"income": "gdp"}` selects and renames a series on reading.

For advanced calendars, use `gregorian-day` or `iso-week` in the frequency header.
Gregorian period numbers are actual days of the year; ISO period numbers are ISO
weeks. Conventional `D` and `W` retain 366 and 53 annual slots. `24` and `36`
select within-month partitions. A qualified header such as `fixed:24` explicitly
selects uniform annual slots instead. Writers choose the corresponding header
automatically, preserving the calendar distinction.

An empty series is represented by a single `year,period,EMPTY` record, retaining
its origin; this marker is not a missing observation. An empty dataset has only
a blank header row. The CSV preserves names, calendars, individual observation
intervals, numeric values and missing masks. Arbitrary descriptive metadata is
not included: keep it in a model TOML or use `to_frame`/`from_frame` for in-memory
pandas exchange. Loading CSV never guesses frequency from observations.

See the [complete inline model](../../../examples/models/single.toml) and
[split model](../../../examples/models/split/model.toml). The
[joint-estimation example](../estimation/systems-and-nonlinear.md) shows separate
model/equation files; the [forward-looking example](../simulation/forward-looking.md)
adds CSV inputs and a terminal condition.

## Load a model before supplying observations

A model may be loaded before its data or parameter values are available.
Without `[data]`, `model.data` is empty. A declared parameter without `value`
remains unvalued: `model.fit(estimate=..., data=...)` can estimate it, or
`model.solve(parameters=..., data=...)` can use explicitly supplied values.
Neither loading nor an absent value silently selects an estimation method.
Missing data is not filled; required observations and lag/lead boundaries are
checked for the requested computation. See [missing-information diagnostics](../../api-reference/model-format.md#missing-information-and-diagnostics).

## Reuse externally sourced models and data

Treat model mathematics, source text, numerical observations, scenario code and
explanatory prose as separate assets. Their reuse conditions can differ.

1. Obtain equations and data from an authoritative source with applicable reuse
   terms. Record the URL, version/date, checksum, notices and any third-party
   exceptions before including files in a distribution.
2. State the mathematical problem independently: variables, calibrated or
   estimated parameters, observation transforms, boundaries and scenarios.
3. Express it as `ModelSpec`/`Dataset` or native TOML/.eq/CSV. A format conversion
   does not remove the input material's copyright or notices. Keep source-specific
   conversion tools separate from the numerical engine.
4. Declare calendar and units explicitly. Distinguish historical observations
   from mechanical extrapolations and forecasts; missing boundaries are not
   implicitly filled.
5. Test small independently derived identities and original residuals before
   relying on a large simulation checksum. Preserve both source provenance and
   the changes made in the native model.

For example, consult the Federal Reserve Board's [FRB/US model page](https://www.federalreserve.gov/econres/us-models-python.htm)
and [reuse notices](https://www.federalreserve.gov/disclaimer.htm) before selecting
model files or data. Check the notices of the specific materials, preserve any
required attribution and distinguish modifications from the source model.

The bundled examples include [original analytical inputs](../../../examples/README.md)
and a [public-domain US macroeconomic dataset](../../../examples/models/us-consumption/README.md)
with source and checksum information. No model or data download is required.
