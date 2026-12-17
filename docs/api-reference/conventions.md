# API conventions and reproducibility

The documented public names, arguments and return fields define the supported
interface. Import public objects from `tsema`; private modules and caches are
implementation details.

For published releases, patch versions preserve public argument meanings and
defaults; planned incompatible changes require a new major version. Numerical
corrections include regression tests. Bitwise identity across platforms or
dependency versions is not promised.

## Object roles

For statistical meanings and their relation to API names, see
[econometric terminology](../concepts-and-methods/terminology.md).

- `ModelSpec` contains mathematical declarations. `Model` adds data, solver
  settings and metadata. A `PreparedProblem` holds the model and the inputs
  needed to solve it over a specified horizon.
  `Model.from_equations(text, inputs=..., parameters=...)` provides a compact
  entry point for simple models, using the same expression parser and validation.
- `Variable.role` accepts `endo` and `exo`. Experiment shock channels use `exo`
  for an input, `adjustment` for an equation adjustment and `innovation` for an
  AR innovation.
- `Series(values, start=..., freq=...)` is the ordinary observation interface.
  `PeriodIndex` and `Calendar` make advanced time semantics explicit.
- `ErrorSpec` configures AR estimation. `ErrorState` holds disturbance history
  for simulation. A disturbance and an innovation are different quantities.
- `LinearFit` describes one regression; `FitResult` groups equation fits;
  `JointFit` describes jointly estimated linear or nonlinear equations.
- A `Control` identifies a supplied input (`exo`) or an equation adjustment
  (`adjustment`) at one period. Pass these objects through `controls` in model
  analysis. IV-regression instruments are expressions or matrix columns supplied
  through `instruments` to an estimator.
- `Output` identifies an endogenous name and period, not an additional variable.

## Explicit options

`model.fit(estimate=("a", "b"))` estimates `a` and `b` by OLS for one equation.
The form `estimate={"y": ("a", "b")}` maps each equation to the coefficients
to estimate. `fit_system` accepts the same forms for joint estimation with
potentially shared coefficients. `fit_nonlinear` also supports a
map, while its global tuple can span several equations. Advanced regression
declarations remain explicit and cannot be silently overwritten by shorthand.
`run_experiment(shocks={"exo": ("x",)})` names the shock role explicitly.

Name selectors accept either a single string or an ordered sequence: for example,
`inputs="income"`, `variables="consumption"`, `endogenous="income_effect"`,
`benchmarks="naive"` or `dataset.select("income")`. A string denotes one complete
name, never a sequence of characters. Duplicates, empty names, unordered sets
and non-string elements are rejected. Residual-output and parameter-response
selectors follow the same rule. Coefficient-estimation shorthand `estimate`
retains its explicit tuple/map contract; these declarations also select methods
and equations and are not ordinary name-only selectors.

Passing a dataset through `data` replaces the stored observations for that
call. `data=None` uses the model's stored observations. When supplying future
inputs, include the historical observations required by the model's lags.

`initial` is a numerical guess, separate from observations and boundaries.
With `warm_start=True`, each subsequent case uses the most recent accepted
solution as its starting guess. If the model has multiple equilibria, changing
the order of the cases can change which equilibrium the solver finds.

`response_method="forward"` or `"adjoint"` selects how the same implicit local
response system is solved. `"adjoint"` requires an ordinary implicit response
with analytic state and input derivatives. `jacobian` and `input_derivatives`
select state and input derivative policies independently.

`read_csv` and `write_csv` exchange series names, calendars, observation ranges,
values and missing-value masks in a self-contained CSV. Use model TOML or the
in-memory pandas adapters `to_frame` and `from_frame` to retain descriptive
metadata. See the [observation CSV format](../user-guide/model-specification/files.md#exchange-datasets-without-a-model).
`Model.from_file` loads TOML models and `model.to_file` saves them.
`parse_expression` reads equation text; `evaluate` calculates a value from an
expression tree. Loading, fitting, evaluating and solving remain separate tasks.

Options and result objects are immutable. Fitting returns estimates without
changing model parameters or observations. Application methods and explicit
functions use the same numerical services. Unsupported combinations raise an
error instead of silently selecting a different estimator.

## Result contracts

Signatures, returned fields and numerical failure policies are documented in
[the generated API](api.md). Summary formatting and generated filenames are
presentation details; read structured result fields in programs.

## Numerical reproducibility

Save the model declarations and the data, including observation periods and
missing-value masks. Record the initial values, estimation and solver options,
and dependency versions. The last bits of floating-point results can vary with
the BLAS implementation and platform.

For stochastic runs, save the random generator state or the actual draws. A
seed alone does not guarantee identical draws across engines or dependency
versions. For quasi-Monte Carlo (QMC) sampling, also record the scrambling
settings and any inverse-CDF transformation used.

`Model.from_file` and specification-only readers accept the same TOML fields;
the chosen API determines whether external observations are loaded. Semantic
round-trips preserve model behavior, not comments, filenames or source formatting.
Pickle transport of trusted Series/Dataset objects is Python
transport, not a stable cross-version persistence format.

## Tabular reports

`compare_scenarios()` and `ExperimentResult.quantiles()` return a `ResultTable`.
`backtest()` returns a `BacktestResult` whose `errors` and `accuracy` fields are
each a `ResultTable`. These tables expose immutable `columns`, `rows` and
interpretation metadata without pandas.

The optional pandas adapter `to_frame(table)` converts `Period` cells in
explicit table columns to year/period tuples or civil dates and records
per-row calendar identifiers in `frame.attrs["tsema_result_calendars"]`. For
CSV export, `include_calendar=True` adds a `<column>_calendar` column for each
column containing periods. This distinguishes quarterly `(2024, 1)` from
monthly `(2024, 1)`, even in the same report. For example, export forecast errors
from a `BacktestResult` named `result` with
`to_frame(result.errors, include_calendar=True).to_csv(path, index=False)`.
Report CSV and the observation triplets used by `read_csv` and `write_csv` use
different layouts.
