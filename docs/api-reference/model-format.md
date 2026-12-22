# Model files and equation language

One TOML model format accepts mathematical declarations and optional data,
metadata and solver configuration. Equations may be inline or in referenced
`.eq` files. Expressions use the grammar below, not Python `eval` or `exec`.

`Model.from_file`/`load_model` construct a `Model` with its supplied observations
and settings. `read_model_spec`/`parse_model_spec` return only the `ModelSpec`:
known optional sections are validated, but external observation files are not
opened. Referenced `.eq` files are needed in both cases. Text parsing requires
an explicit `base_path` for those files; file readers use the TOML directory.
Loading never estimates parameters or runs a simulation.

## Minimal model declaration

```toml
name = "activity-response"

[[variables]]
name = "driver"
role = "exo"

[[parameters]]
name = "persistence"
value = 0.4

[[equations]]
output = "activity"
expression = "persistence * lag(activity, 1) + driver"
transform = "identity"
```

## Model declarations

Unknown keys fail, so misspellings are not silently ignored. Names are unique
case-sensitive identifiers across variables and parameters; builtin names are reserved.

- Root: required `name` and at least one equation, supplied through `equations[]`
  or `equation_files[]`. Optional `variables[]`, `parameters[]`, `restrictions[]`,
  `estimate`, `regressions[]`, `path_constraints[]`, `equation_order[]`, `metadata`,
  `metadata_nulls`, `solver`, `limits` and `data`. There are no executable import directives.
- Variable: `name`, `role` (`endo`/`exo` for endogenous/exogenous), optional
  `unit`, positive `scale` and a finite two-element `domain` interval (inclusive bounds). Equation outputs
  declare endogenous variables automatically, with the usual default properties.
  Their entries can be omitted; when an entry supplies custom properties, `role`
  defaults to endogenous for an equation output only. Other variables require
  an explicit exogenous role. A parameter or exogenous name cannot also be an
  equation output. Unknown RHS names are never inferred from data or expressions.
  Explicit variable order is preserved; omitted outputs are appended in equation
  order. Saving retains complete declarations, including defaults and order.
- Parameter: `name`, optional finite `value`, optional two-element finite `bounds`.
  A coefficient listed in a regression or in `[estimate]` needs a separate
  declaration only to specify properties. Explicit parameters retain their order.
  Missing declarations are appended once in order of first selection, before
  checking restrictions. Saving omits redundant declarations when the same
  order can be recovered.
- `[estimate]` maps equation outputs to nonempty arrays of distinct coefficient
  names. Each must occur in the corresponding equation. This default applies
  to linear, system and nonlinear fitting. It cannot coexist with
  `[[regressions]]`. A call-level selection takes precedence for that fit.
- Equation: `output`, `transform` (point-map name, default `identity`, or a
  table with `kind` and optional `periods`; see the observation transforms in the API reference), either
  `expression` or `branches[]`. A branch has `when` (boolean expression) and
  `expression`. Optional `fallback` is `error` or `observed`. `observed` requires data at
  run time for uncovered periods. One group per endogenous variable.
- Restriction: `name`, `expression` (arithmetic affine in parameters), `equals`
  (finite scalar). No inequalities are accepted as linear coefficient equalities.
- Regression: `equation` (output name), `estimate` (parameter-name array),
  `method` (`ols`/`iv`), `sample_start`/`sample_end` (period label strings),
  optional `instruments` (expression array), `restrictions` (restriction-name
  array), `error_order` (integer `p >= 0`) and `conditional_sample` (optional
  boolean expression on observed data). IV requires `instruments`. Alternatively `error={order=..., max_iterations=...,
  atol=..., rtol=..., stationarity_margin=..., instrument_policy="filtered"}`
  persists full `ErrorSpec` settings. `instrument_policy` accepts `filtered` or
  `levels`. `levels` requires IV and positive AR order. The `error` table and
  `error_order` are mutually exclusive.

Each `instruments` entry is one expression evaluated on the estimation sample,
not necessarily a series name. For example, `["1", "lag(z, 1)", "z**2"]`
creates constant, lagged and squared instrument columns. The constant must be
included explicitly when required; no instrument intercept is added automatically.
See [instrument expressions](../user-guide/estimation/linear-models.md#declare-an-instrumental-variable-regression)
for data requirements and interpretation.

Use optional root `path_constraints` entries to declare feasibility conditions
for `search_policy()`. Each entry has a `name`, an `expression`, a `relation`
(`le`, `eq` or `predicate`), a positive `scale`, an `aggregation` (`each`, `sum`,
`mean` or `terminal`) and an optional `scope`. The default scope `trajectory`
evaluates the expression on the solved path. Use `controls` to evaluate it on
the candidate control path. Boolean predicates support sampled feasibility
checks with `each` or `terminal` aggregation. Local optimizer refinement
requires numerical equality or inequality residuals.

`search_policy()` uses the model's declared constraints by default. Passing
the `constraints` parameter replaces them for that search. `solve()` and
`target()` do not apply model-level path constraints. To bound controls in
`target()`, pass its `bounds` parameter. Supply weights for weighted policy
objectives through the Python API. See the [policy search guide](../user-guide/scenario-analysis/targets-and-policy.md).

## Expression grammar (EBNF)

```ebnf
expression    = disjunction ;
disjunction   = conjunction, { "or", conjunction } ;
conjunction   = negation, { "and", negation } ;
negation      = "not", negation | comparison ;
comparison    = sum, [ comparator, sum ] ;
comparator    = "==" | "!=" | "<=" | ">=" | "<" | ">" ;
sum           = product, { ("+" | "-"), product } ;
product       = unary, { ("*" | "/"), unary } ;
unary         = ("+" | "-"), unary | power ;
power         = primary, [ "**", unary ] ;
primary       = number | boolean | identifier | call | "(", expression, ")" ;
call          = identifier, "(", [ expression, { ",", expression } ], ")" ;
boolean       = "true" | "false" ;
identifier    = letter, { letter | digit | "_" } ;
number        = digits, [ ".", digits ], [ exponent ] ;
exponent      = ("e" | "E"), [ "+" | "-" ], digits ;
digits        = digit, { digit } ;
digit         = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;
letter        = "A".."Z" | "a".."z" ;
```

Whitespace is insignificant between tokens. Strings, attribute access, indexing,
comprehensions, lambdas, assignment, chained comparisons and user-defined calls
are not expression syntax. Minus is unary, not part of number tokens; `-2**2`
means `-(2**2)`, and exponentiation is right-associative. Number literals must
be finite and representable. Whole-document comments use TOML syntax only;
comments are not permitted inside expression strings.

## Types, functions and temporal semantics

Arithmetic accepts scalar/series real values; broadcasting means repeating a
scalar over the evaluation domain. Comparisons produce boolean/mask values.
Logical operators accept only boolean/mask, not numeric truthiness. Conditions
must be boolean expressions; unknown observations in a required condition fail.
`and` and `or` short-circuit at evaluation, but both operands are validated
statically. Separate branch conditions are all evaluated to detect overlap.

The complete call allowlist is:

| Function | Arity and meaning |
|---|---|
| `abs`, `exp`, `log`, `sqrt` | one numeric expression; real-domain checks |
| `lag`, `lead` | expression and compile-time nonnegative integer `k`. Evaluate the whole expression at `t-k` or `t+k`. |
| `difference` | expression and compile-time positive integer `k`. Compute `x[t] - x[t-k]`. |
| `window_sum`, `window_mean` | expression and integer offsets `first_offset`, `last_offset`. Both endpoints are included and `first_offset <= last_offset`. |
| `poly_lag` | expression, compile-time positive length `q` and one or more declared parameter references. The normalized polynomial basis has degree `parameter_count - 1 < q`. |

Temporal offsets are recursively expanded; constants are shift-invariant.
`lag(expression, k)` evaluates the complete expression at `t-k`.
`lead(expression, k)` evaluates it at `t+k`. For example, `lag(income - taxes, 2)`
means `income[t-2] - taxes[t-2]`, and `lag(difference(x, 1), 2)` means
`x[t-2] - x[t-3]`. Scalar parameters retain their calibrated values. Both calls
require an explicit nonnegative integer count; zero uses the current period.
Offsets count periods in the declared calendar and cross year boundaries;
they do not select rows by Python array position. Required history and terminal
observations must be supplied explicitly.
Compile-time integer controls are restricted to signed integer-valued literals;
general arithmetic expressions in these controls are not accepted.
Parameters may not depend on time. Windows in models require finite complete
support; missing skipping is a data transformation performed explicitly before
model evaluation. A call to `lag(lead(x,2),1)` refers to `x[t+1]`.
Conditions participate in dependency/offset analysis like equation expressions.
Polynomial-lag parameters are the basis coefficients; resulting expanded lag
coefficients are reported separately. Restriction expressions may reference
parameters only and must be affine in them.

## Validation and resource limits

The loader checks the TOML schema, expression syntax/types, symbol resolution,
one defining equation per endogenous variable, linearity in estimated
coefficients for regressions, and temporal offsets. Loading
does not evaluate conditions against arbitrary initial data or execute a solve.
Diagnostics identify the source document and the affected field or expression position.

Default budgets: document bytes<=10 MiB, expression bytes<=64 KiB, AST nodes
per expression<=10000, nesting<=128, number literal digits<=256, absolute
temporal expansion<=10000 periods, total expanded expression nodes<=1000000.
Limits are configurable but finite and enforced before large expansions.
Nesting may be reduced but not raised above 128, bounding recursive evaluation.
Expanded-node budgets also apply across a whole model. The equality-consistency
check separately limits the number of dense restriction-matrix cells.
Parsing exponent syntax must not evaluate exponentiation; numeric operations
at run time must fail on overflow/domain violations with bounded evaluation work.

Programmatic Python callables are a trusted-only API extension for objectives;
the declarative language cannot import or name them. Domain objects do not
retain raw text as executable code and can be constructed without this parser.

A temporal response can use `transform={kind="percent_change", periods=1}`.
All observation-transform kinds are available in a table; unknown keys fail.
The transformation belongs to the observed response and residual units, not to
an automatic rewrite of the RHS. Its history participates in dependency analysis.

## Optional data and configuration

`Model` combines the mathematical `ModelSpec` with a `Dataset`, metadata and
`SolverOptions`. Optional sections add this content without changing the model
declarations or expression language. Explicit variable entries set properties
such as units, scales and bounds.
TOML remains the document envelope. Equation assignment statements in inline
strings and `.eq` files use exactly the same expression grammar and expression trees;
there is no second expression parser. An equation file has one `out = rhs`
statement per logical line, `#` comments, and parenthesized line continuations.
Branches and observation maps use structured TOML declarations.

Restrictions also accept a `coefficients` table instead of an affine expression,
using the same `LinearRestriction` validation.

Optional sections are `metadata`, `metadata_nulls`, `solver`, `limits` and
`data`. The keys `equation_files` and `equation_order` control equation layout.
Each `data.series` record requires `name` and exactly one of `values` or `file`.

| Data source | Required fields in addition to `name` | Calendar, origin and length |
|---|---|---|
| Inline observations | `values`, `calendar`, `start` | The number of values sets the length. An optional `length` must match that count. |
| External CSV | `file` | The CSV supplies the calendar, origin and length. Optional `calendar`, `start` and `length` must match the CSV. |

Metadata remains in TOML. Calendars
declare `kind` and, for constant annual counts, `freq` (a count or a code
`Y`, `S`, `Q`, `M`, `W` or `D`). Gregorian-day and ISO-week calendars omit `freq`.

Each CSV series occupies a year/frequency/name triplet. Frequencies and support
can differ within one file. Configuration accepts `delimiter`, `decimal_separator`,
`missing_values` and `gaps`. See the [CSV format](../user-guide/model-specification/files.md#exchange-datasets-without-a-model)
for padding, missing observations, empty series and advanced calendar headers.

`Model.from_file` and `model.to_file` adapt the canonical objects. Loading does
not estimate parameters or run a simulation. `read_model_spec` and
`parse_model_spec` return the `ModelSpec` from the same document. Paths resolve relative to the TOML file,
including after relocation. Referenced paths must stay inside its directory
unless the caller explicitly permits external paths. No imports, eval, exec,
network resources, environment interpolation or caller code are accepted.
Byte budgets apply cumulatively to the TOML and referenced text/CSV inputs.
Unknown keys, duplicate declarations and invalid field values fail with
source/field diagnostics. Numeric domains and syntax share the model and expression validators.
Serialization preserves expression semantics, all model families and numerical
policies; it does not promise preservation of comments or source formatting.

## Missing information and diagnostics

| Information | Loading and subsequent computation |
|---|---|
| Model name or all equations absent | Loading fails with the source and missing field. |
| Input or parameter name undeclared in an equation | Loading rejects the undefined symbol; names are not inferred from data. |
| Parameter declared without a value | Loading succeeds. Select it for estimation or supply its value when solving; otherwise the error names the missing parameter. |
| No data section | Loading creates an empty dataset. Supply observations through `data` when fitting or solving. |
| No solver section | Loading uses `SolverOptions()` defaults. |
| Missing required observations or lag/lead boundaries | Computation reports the variable and required period. Future endogenous observations are unnecessary unless the chosen mode explicitly requires them. |
| Data record has neither `values` nor `file`, declares both, or supplies inline observations without `calendar` or `start` | Loading rejects the invalid record and identifies its `data.series[i]` entry. |
| Referenced equation file missing | Both readers fail, since the mathematical model cannot be constructed. |
| Referenced CSV missing or invalid | `Model.from_file` fails with the data record and path; specification-only readers do not open it. |

Unknown optional fields are rejected even by specification-only readers. External
CSV contents and assertions depending on those contents are validated when the
observations are loaded. `model.check_data(...)` can inspect structural coverage
before simulation; it does not prove numerical convergence or statistical validity.
