# API Reference

Signatures, defaults and descriptions of the supported public API.
See [API conventions](conventions.md) and [model files](model-format.md).

## API by topic

| Topic | Public objects |
|---|---|
| Time series, dates and data exchange | [BooleanSeries](#booleanseries), [Calendar](#calendar), [Dataset](#dataset), [Period](#period), [PeriodIndex](#periodindex), [Scenario](#scenario), [Series](#series), [Update](#update), [align](#align), [coalesce_series](#coalesce_series), [combine_series](#combine_series), [extend](#extend), [from_frame](#from_frame), [merge](#merge), [read_csv](#read_csv), [resample](#resample), [splice](#splice), [to_frame](#to_frame), [write_csv](#write_csv) |
| Model specification and files | [Binary](#binary), [Branch](#branch), [Call](#call), [Constant](#constant), [DependencyAnalysis](#dependencyanalysis), [Equation](#equation), [ErrorSpec](#errorspec), [Expression](#expression), [ExpressionInfo](#expressioninfo), [ExpressionLimits](#expressionlimits), [LagBasis](#lagbasis), [LinearRestriction](#linearrestriction), [Model](#model), [ModelBlock](#modelblock), [ModelSpec](#modelspec), [ObservationTransform](#observationtransform), [Offset](#offset), [Parameter](#parameter), [PathConstraint](#pathconstraint), [PolynomialLag](#polynomiallag), [Reference](#reference), [RegressionSpec](#regressionspec), [RestrictionSystem](#restrictionsystem), [Unary](#unary), [Variable](#variable), [analyze_model](#analyze_model), [evaluate](#evaluate), [evaluate_equation](#evaluate_equation), [evaluate_over](#evaluate_over), [format_expression](#format_expression), [inspect_expression](#inspect_expression), [is_affine](#is_affine), [load_model](#load_model), [parse_equations](#parse_equations), [parse_expression](#parse_expression), [parse_model_spec](#parse_model_spec), [read_model_spec](#read_model_spec), [save_model](#save_model), [temporal_references](#temporal_references), [validate_expression](#validate_expression) |
| Parameter estimation | [FitResult](#fitresult), [JointFit](#jointfit), [LinearFit](#linearfit), [NonlinearOptions](#nonlinearoptions), [RegressionSample](#regressionsample), [SystemOptions](#systemoptions), [fit](#fit), [fit_linear](#fit_linear), [fit_linear_system](#fit_linear_system), [fit_nonlinear](#fit_nonlinear), [fit_nonlinear_arrays](#fit_nonlinear_arrays), [fit_system](#fit_system) |
| Diagnostics, inference and fit summaries | [CoefficientSummary](#coefficientsummary), [EquationSummary](#equationsummary), [FitSummary](#fitsummary), [IVDiagnostics](#ivdiagnostics), [InferenceResult](#inferenceresult), [chow_test](#chow_test), [coefficient_stability_test](#coefficient_stability_test), [coefficient_tests](#coefficient_tests), [goodness_of_fit](#goodness_of_fit), [infer_parameters](#infer_parameters), [iv_diagnostics](#iv_diagnostics), [nested_model_test](#nested_model_test), [predictive_stability_test](#predictive_stability_test), [summarize_fit](#summarize_fit) |
| Simulation and continuation | [ContinuationResult](#continuationresult), [ErrorState](#errorstate), [PreparedProblem](#preparedproblem), [SolveResult](#solveresult), [SolverOptions](#solveroptions), [evaluate_residuals](#evaluate_residuals), [prepare](#prepare), [solve](#solve), [solve_path](#solve_path), [tracking_adjustments](#tracking_adjustments) |
| Forecast evaluation and input checks | [BacktestResult](#backtestresult), [InputCheck](#inputcheck), [InputIssue](#inputissue), [backtest](#backtest), [check_inputs](#check_inputs) |
| Scenarios, simulation uncertainty and resampling | [BootstrapResult](#bootstrapresult), [ExperimentResult](#experimentresult), [ResultTable](#resulttable), [ShockDraws](#shockdraws), [ShockSpec](#shockspec), [bootstrap_parameters](#bootstrap_parameters), [compare_scenarios](#compare_scenarios), [run_experiment](#run_experiment), [sample_shocks](#sample_shocks), [solve_scenarios](#solve_scenarios) |
| Sensitivities, targets and policy | [Control](#control), [DirectionalResponse](#directionalresponse), [Output](#output), [ParameterSensitivity](#parametersensitivity), [PolicyResult](#policyresult), [SensitivityResult](#sensitivityresult), [TargetResult](#targetresult), [differentiate](#differentiate), [differentiate_parameters](#differentiate_parameters), [directional_response](#directional_response), [search_policy](#search_policy), [target](#target) |
| Numerical test results and exceptions | [AmbiguousRegime](#ambiguousregime), [BoundaryError](#boundaryerror), [CalendarMismatch](#calendarmismatch), [ConvergenceError](#convergenceerror), [DomainError](#domainerror), [IdentificationError](#identificationerror), [InvalidIndex](#invalidindex), [MissingObservation](#missingobservation), [ModelSyntaxError](#modelsyntaxerror), [ModelValidationError](#modelvalidationerror), [ResourceLimitError](#resourcelimiterror), [TestStatistic](#teststatistic), [TsemaError](#tsemaerror) |

## analysis

### DependencyAnalysis

Source: [analysis](../../src/tsema/analysis.py).

Immutable contemporaneous/temporal dependency and block information.

**Attributes**


- **`contemporaneous`** (Mapping[str, frozenset[str]])
  Contemporaneous equation dependencies, keyed by endogenous variable.

- **`temporal`** (Mapping[str, Mapping[str, frozenset[int]]])
  Temporal dependencies with explicit integer offsets for each
  pair consisting of a defining equation and a referenced variable.

- **`required_offsets`** (Mapping[str, frozenset[int]])
  Referenced temporal offsets for each variable.

- **`blocks`** (tuple[ModelBlock, ...])
  Strongly connected equation groups, ordered after their dependencies.

#### DependencyAnalysis.max_lag

```text
max_lag (property)
```

Maximum lag in calendar periods over all structural references.

#### DependencyAnalysis.max_lead

```text
max_lead (property)
```

Maximum lead in calendar periods over all structural references.

#### DependencyAnalysis.required_boundaries

```text
required_boundaries(index: PeriodIndex, *, max_pairs: int=1000000) -> Mapping[str, tuple[Period, ...]]
```

List exact variable periods referenced outside the requested horizon.

**Parameters**


- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`max_pairs`** (int, optional)
  Maximum number of variable/period boundary pairs to expand. Default is
  1000000.

**Returns**


- **`Mapping[str, tuple[Period, ...]]`**
  Required out-of-horizon variable/period pairs; this is structural
  coverage, not a regime forecast.

**Notes**

This is structural coverage, not binding or a solve. In-horizon data
requirements depend on the later simulation mode. Empty horizons have
no required boundary observations.

### ModelBlock

Source: [analysis](../../src/tsema/analysis.py).

A block of interdependent equations, ordered after the equations it depends on.

**Attributes**


- **`variables`** (tuple[str, ...])
  Endogenous variable names in this equation block.

- **`cyclic`** (bool)
  Whether the equation block contains a contemporaneous cycle.

### analyze_model

Source: [analysis](../../src/tsema/analysis.py).

```text
analyze_model(model: ModelSpec) -> DependencyAnalysis
```

Analyze every branch/condition without evaluating or pruning a regime.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

**Returns**


- **`DependencyAnalysis`**
  Structural dependencies, blocks and required temporal offsets.

## application

### Model

Source: [application](../../src/tsema/application.py).

A ModelSpec plus observed data, descriptive metadata and solver policy.

**Parameters**


- **`spec`** (ModelSpec)
  Canonical model declarations, without file-format details.

- **`data`** (Dataset, optional)
  Observed Dataset. Omitted data creates an empty dataset; method-level
  data overrides are explicit complete mappings.

- **`solver`** (SolverOptions, optional)
  Default root-solver settings for this model. Omission creates
  SolverOptions().

- **`metadata`** (Mapping[str, Scalar], optional)
  Descriptive scalar metadata, copied into an immutable mapping.

**Notes**

No source paths or format-specific records are retained. Loading does not
estimate parameters or execute a solve. Computational methods delegate to
the explicit numerical services; ModelSpec remains usable on its own.
data overrides replace the observation mapping for one call only. Horizons
are explicit: pass index or start/end with an unambiguous calendar.

**Examples**

```pycon
>>> model = Model.from_equations("y = 2*x", inputs=("x",))
>>> result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y", data={"x": 3.0})
>>> result.success and abs(result.trajectory["y"][0] - 6.0) < 1e-8
True
```

#### Model.fit

```text
fit(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, regressions: tuple[RegressionSpec, ...] | None=None, rank_rtol: float | None=None, restriction_atol: float=1e-10, restriction_rtol: float=1e-09) -> FitResult
```

Estimate declared equations on an explicit observation sample.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  OLS coefficient selection without AR-error settings: a tuple for one equation,
  or an equation-to-coefficient-tuples mapping. Cannot replace stored
  regression settings or bypass coefficient restrictions. Mutually
  exclusive with regressions. Omit both to use the model defaults.

- **`regressions`** (tuple[RegressionSpec, ...] | None, optional)
  Regression declarations selecting estimated coefficients, instruments,
  errors and samples. Default is None.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

- **`restriction_atol`** (float, optional)
  Absolute feasibility tolerance for coefficient equalities in their
  original units. Default is 1e-10.

- **`restriction_rtol`** (float, optional)
  Relative feasibility tolerance for coefficient equalities. Default is
  1e-09.

**Returns**


- **`FitResult`**
  Estimated scalar parameters, equation fits and the actual observed
  sample periods.

**Notes**

An omitted freq uses the single calendar of the supplied observations;
mixed calendars require an explicit index/frequency. Overrides replace
the complete data mapping for this call, without modifying the model.

#### Model.fit_system

```text
fit_system(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, regressions: tuple[RegressionSpec, ...] | None=None, error_covariance: ArrayLike | None=None, options: SystemOptions | None=None) -> JointFit
```

Estimate a linear equation system jointly on a common observation sample.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  Coefficient tuples by equation, or a tuple for a single-equation
  model. Shared names are estimated jointly. Cannot replace stored
  regressions; mutually exclusive with regressions. Global equalities
  remain enforced. Omit both arguments to use the model defaults.

- **`regressions`** (tuple[RegressionSpec, ...] | None, optional)
  Complete call-level replacement of stored declarations. Must be
  OLS without AR errors. Default is None.

- **`error_covariance`** (array_like | None, optional)
  Known positive-definite equation-error covariance in equation order.
  None estimates feasible SUR weights. Default is None.

- **`options`** (SystemOptions | None, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is None.

**Returns**


- **`JointFit`**
  Joint coefficients and covariance with equation-level samples and the
  effective weighting covariance.

#### Model.fit_nonlinear

```text
fit_nonlinear(*, initial: Mapping[str, float], index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, equations: tuple[str, ...] | None=None, options: NonlinearOptions | None=None) -> JointFit
```

Estimate parameters of smooth observed nonlinear equations.

**Parameters**


- **`initial`** (Mapping[str, float])
  Starting parameter values for nonlinear least squares. Supply exactly
  the selected coefficient names.

- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  Coefficient tuple for the selected equations, or a mapping from each
  equation to its coefficient tuple.
  A mapping selects equations too and must list each shared estimated
  name wherever used. When both estimate and equations are omitted,
  the model selection applies if present. Otherwise initial supplies
  the coefficient names. Calibrate other parameters.

- **`equations`** (tuple[str, ...] | None, optional)
  Endogenous equation names in residual order. None selects all equations
  unless estimate is a mapping. Default is None.

- **`options`** (NonlinearOptions | None, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is None.

**Returns**


- **`JointFit`**
  Local nonlinear estimates, labelled covariance and diagnostics under
  the declared assumptions.

#### Model.prepare

```text
prepare(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, parameters: Mapping[str, float] | None=None, mode: str='dynamic', adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, error_policy: str='propagate') -> PreparedProblem
```

Prepare a model and observations for an explicit solution horizon.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`mode`** (str, optional)
  Simulation information mode: "dynamic", "static" or "forecast". Default
  is 'dynamic'.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths. Partial paths fix only the periods they
  cover. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Structural AR error histories keyed by endogenous output. Omitted
  histories imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Future innovations in the AR error recurrence, in equation units.
  Default is None.

- **`error_policy`** (str, optional)
  Use "propagate" for conditioned AR disturbances or "observed" for
  observed errors. Default is 'propagate'.

**Returns**


- **`PreparedProblem`**
  Immutable problem ready for an explicit solve; no equations have been
  solved.

#### Model.solve

```text
solve(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, parameters: Mapping[str, float] | None=None, mode: str='dynamic', adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, error_policy: str='propagate', solver: SolverOptions | None=None, initial: Mapping[str, Value] | None=None, failure: str='raise') -> SolveResult
```

Prepare and solve with the model's solver policy or an explicit override.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`mode`** (str, optional)
  Simulation information mode: "dynamic", "static" or "forecast". Default
  is 'dynamic'.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths. Partial paths fix only the periods they
  cover. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Structural AR error histories keyed by endogenous output. Omitted
  histories imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Future innovations in the AR error recurrence, in equation units.
  Default is None.

- **`error_policy`** (str, optional)
  Use "propagate" for conditioned AR disturbances or "observed" for
  observed errors. Default is 'propagate'.

- **`solver`** (SolverOptions | None, optional)
  Root-solver settings. None uses the settings stored on this Model. Default
  is None.

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

**Returns**


- **`SolveResult`**
  Accepted solution path, convergence status, active regimes and numerical
  diagnostics.

#### Model.forecast

```text
forecast(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, fit_result: FitResult | JointFit | None=None, parameters: Mapping[str, float] | None=None, adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, solver: SolverOptions | None=None, initial: Mapping[str, Value] | None=None, failure: str='raise') -> SolveResult
```

Solve a deterministic forecast path with propagated AR disturbances.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`fit_result`** (FitResult | JointFit | None, optional)
  Explicit fit supplying parameters and sample AR histories. Mutually
  exclusive with `parameters` and `error_state`. Default is None.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths. Partial paths fix only the periods they
  cover. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Structural AR error histories keyed by endogenous output. Omitted
  histories imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Future innovations in the AR error recurrence, in equation units.
  Default is None.

- **`solver`** (SolverOptions | None, optional)
  Root-solver settings. None uses the settings stored on this Model. Default
  is None.

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

**Returns**


- **`SolveResult`**
  Deterministic forecast path with propagated disturbances; it is not a
  predictive distribution.

**Notes**

fit_result explicitly requests fitted parameters and sample error states;
it is exclusive with parameters/error_state. Newer conditioning data
require explicitly reconstructed states. Without fitted/error states,
disturbances are zero. Zero future innovations do not generally give E[y] for nonlinear models.
This returns a path, not a predictive interval.

#### Model.check_data

```text
check_data(*, index: PeriodIndex | None=None, start: object | None=None, end: object | None=None, freq: int | str | None=None, data: Mapping[str, Value] | None=None, mode: str | None=None, fit_result: FitResult | JointFit | None=None, parameters: Mapping[str, float] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, max_checks: int=100000) -> InputCheck
```

Inspect required observation coverage without fitting or solving.

**Parameters**


- **`index`** (PeriodIndex | None, optional)
  Complete labelled horizon. Mutually exclusive with start, end and freq.
  Default is None.

- **`start`** (object | None, optional)
  Inclusive first label. Supply both start and end unless index is given.
  Default is None.

- **`end`** (object | None, optional)
  Inclusive final period label. Default is None.

- **`freq`** (int | str | None, optional)
  Annual frequency count or Y/S/Q/M/W/D code. None uses the single
  observed calendar; absent or mixed calendars require an explicit
  choice.

- **`data`** (Mapping[str, Value] | None, optional)
  Observed series or scalar inputs keyed by variable name. A call-level
  override replaces the complete stored mapping. Default is None.

- **`mode`** (str | None, optional)
  "dynamic", "static" or "forecast". None selects forecast when a fit
  or error state is supplied, otherwise dynamic.

- **`fit_result`** (FitResult | JointFit | None, optional)
  Same fitted parameters and sample AR histories as forecast().
  Exclusive with parameters and error_state. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Explicit AR histories. Required pre-horizon periods are checked per
  equation; omitted states imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Supplied future innovations, checked on the horizon. Default is None.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths, with the same representation/name/calendar
  validation as forecast(). Covered equations need no ordinary inputs
  at imposed dates; missing imposed values are reported. Default is None.

- **`max_checks`** (int, optional)
  Maximum number of structural requirements to inspect. Default is
  100000.

**Returns**


- **`InputCheck`**
  Structural observation coverage; readiness does not establish
  solvability or convergence. Supplied names, scalar representations
  and calendars follow the same structural validation as forecast(),
  even when a supplied mapping is unused at imposed dates.

#### Model.from_equations

```text
from_equations(equations: str, *, inputs: str | Sequence[str]=(), parameters: Mapping[str, float | None | _ParameterOptions] | None=None, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, data: Dataset | None=None, name: str='model', limits: ExpressionLimits | None=None) -> Model
```

Build a model from readable equations and explicit input names.

**Parameters**


- **`equations`** (str)
  One out = expression assignment per line. Supports the same
  comments, multiline expressions and temporal operators as .eq files.

- **`inputs`** (str | Sequence[str], optional)
  Exogenous variable names, in declaration order. Defaults to no inputs.
  Equation outputs declare endogenous variables; other names must be
  listed here, in parameters or in estimate. Supply one name as "income" or several
  names as an ordered sequence such as ("income", "spending").

- **`parameters`** (mapping, optional)
  Map names to calibrated numbers, None for unvalued coefficients,
  or mappings with value and/or bounds, e.g. {"b": {"bounds": (0, 1)}}.
  Linear fits check bounds after estimation. Nonlinear least squares
  can enforce bounds during optimization. Default is None.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  Declare coefficients and select them by default when fitting.
  Use ("a", "b") for one equation or {"y": ("a", "b")} to select
  equations by output name. Explicit parameter properties are retained.
  A selected calibrated coefficient is re-estimated without changing
  the model. None stores no selection.

- **`data`** (Dataset | None, optional)
  Observed data to store with the model. None creates an empty dataset;
  data can also be supplied to computational methods.

- **`name`** (str, optional)
  Model identifier. Default is 'model'.

- **`limits`** (ExpressionLimits | None, optional)
  Shared parsing and model-validation budgets. None uses the standard
  ExpressionLimits.

**Returns**


- **`Model`**
  Immutable application model backed by the canonical ModelSpec.

**Raises**


- **`ModelValidationError`**
  If declarations are invalid, collide or leave names undeclared.

- **`ModelSyntaxError`**
  If an equation is outside the supported expression language.

- **`ResourceLimitError`**
  If parsing or model expansion exceeds the configured budgets.

**Notes**

Uses the existing equation parser and canonical validation. No Python
code is executed. For branches, variable bounds or observation
transformations, construct ModelSpec directly or load a TOML model.
Call-level selections override the default for one fit. Supply explicit
regressions for instruments, AR errors or equation-specific samples.

**Examples**

```pycon
>>> model = Model.from_equations("out = a + b*in", inputs=("in",),
...                              parameters={"a": 2.0, "b": 3.0})
>>> result = model.solve(start=(2024, 1), end=(2024, 1), freq="Y",
...                      data={"in": 4.0})
>>> round(result.trajectory["out"][0], 6)
14.0
```

#### Model.from_file

```text
from_file(path: str | Path, *, limits: ExpressionLimits | None=None, allow_external_paths: bool=False) -> Model
```

Load a TOML model with optional observations and solver configuration.

**Parameters**


- **`path`** (str | Path)
  Local input or output file path.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

- **`allow_external_paths`** (bool, optional)
  Allow referenced local files outside the TOML directory. The default
  restricts files to that directory. Default is False.

**Returns**


- **`Model`**
  Validated application model with data, metadata and solver settings.

**Notes**

Equation outputs declare endogenous variables automatically; their TOML
entries are only needed for custom properties. Inputs and parameters
remain explicit. Observations, metadata and solver settings are optional;
omitted observations give an empty dataset and omitted solver settings
use the documented defaults. Parameters may remain unvalued until
estimation or simulation explicitly supplies them.
Referenced .eq/CSV files resolve against the TOML directory, including
symlinks. References outside it require allow_external_paths=True.

#### Model.to_file

```text
to_file(path: str | Path, *, layout: str='inline', overwrite: bool=False, csv_layout: str='grouped') -> Path
```

Save a self-contained TOML or TOML/.eq/CSV set with layout='split'.

**Parameters**


- **`path`** (str | Path)
  Local input or output file path.

- **`layout`** (str, optional)
  Model layout: "inline" stores one TOML file; "split" writes TOML,
  equations and CSV. Default is 'inline'.

- **`overwrite`** (bool, optional)
  Permit replacing existing output files. False protects existing files.
  Default is False.

- **`csv_layout`** (str, optional)
  Split CSV layout: "grouped" in one dataset or "individual". Default is
  'grouped'.

**Returns**


- **`Path`**
  Path to the saved TOML model document.

**Notes**

Source syntax/comments are not retained. Every new CSV is standalone:
each series retains its own calendar, origin and length. Descriptive
metadata stays in TOML. Series share a dataset CSV by default; csv_layout='individual'
writes one per series in split layout. No support alignment is performed.
Existing outputs require overwrite=True; all outputs are preflighted.

## backtesting

### BacktestResult

Source: [backtesting](../../src/tsema/backtesting.py).

Out-of-sample errors, horizon summaries and estimates at every origin.

**Attributes**


- **`errors`** (ResultTable)
  Origin, target period, horizon, variable, method, value, actual and error
  (forecast minus actual), including the explicitly selected benchmarks.

- **`accuracy`** (ResultTable)
  Method/variable/horizon count, mean error, MAE and RMSE.

- **`parameters`** (Mapping[Period, Mapping[str, float]])
  Coefficients re-estimated independently at each origin.

- **`information`** (str)
  Declared ex_ante, ex_post or scenario input convention.

### backtest

Source: [backtesting](../../src/tsema/backtesting.py).

```text
backtest(model: Model, data: Dataset, *, target: str, origins: Sequence[object], horizon: int=4, information: str, fit_options: Mapping[str, Any], future_inputs: Callable[[Dataset, PeriodIndex], Dataset] | None=None, vintages: Callable[[Period], Dataset] | None=None, window: int | None=None, estimation_start: object | None=None, benchmarks: str | Sequence[str]=('naive', 'seasonal_naive')) -> BacktestResult
```

Refit and evaluate a model at explicit rolling quarterly origins.

**Parameters**


- **`model`** (Model)
  Model declarations and solver settings; stored data are replaced explicitly.

- **`data`** (Dataset)
  Evaluation observations. Without vintages these also supply historical
  samples, representing a latest-vintage pseudo-out-of-sample exercise.

- **`target`** (str)
  Observed endogenous series to score, with quarterly frequency.

- **`origins`** (Sequence[object])
  Increasing, unique last-observed quarterly labels. Forecasting starts next quarter.

- **`horizon`** (int, optional)
  Positive number of forecast quarters. Default is 4.

- **`information`** (str)
  'ex_ante' uses only history and caller-supplied future inputs; 'ex_post'
  uses observed future exogenous regressors; 'scenario' uses imposed inputs.
  These labels record assumptions, not proof of data availability.

- **`fit_options`** (Mapping[str, Any])
  Arguments forwarded to Model.fit, e.g. estimate=('a', 'b'). Data and sample
  are controlled by this function; index/start/end/data overrides are rejected.

- **`future_inputs`** (Callable[[Dataset, PeriodIndex], Dataset] | None, optional)
  Required for ex_ante/scenario. Receives only origin-truncated observations
  and the required forecast index. Return future exogenous input paths,
  including any required leads. Historical values cannot be overwritten.

- **`vintages`** (Callable[[Period], Dataset] | None, optional)
  Actual data snapshot available at each origin. None uses final-vintage
  history and cannot assess revision or publication-lag risk.

- **`window`** (int | None, optional)
  Rolling estimation window in quarters; None uses an expanding sample.
  Earlier history is retained for lags. Default is None.

- **`estimation_start`** (object | None, optional)
  First estimation period for expanding samples. Keep earlier observations
  in data for required lags. None uses the target series' first observation.

- **`benchmarks`** (str | Sequence[str], optional)
  One name or an ordered unique subset of 'naive' (last observed value) and 'seasonal_naive'
  (last observed same-quarter value). Default selects both. An empty tuple
  scores only the model. Only selected benchmarks require history. Invalid
  element types are rejected before checking names or duplicates.

**Returns**


- **`BacktestResult`**
  Per-origin errors, per-horizon accuracy and independently fitted coefficients.

**Notes**

Errors propagate: failed origins are never silently discarded. Missing truth
or benchmark history is rejected. Evaluation errors name the origin, target
variable, period and horizon, including observations outside support.
Future endogenous observations are never
supplied to the model. lead() in estimation may access later data inside the
vintage but cannot access data after the origin; use an explicit fitting/forecasting workflow
if leads require a different estimation endpoint or disturbance conditioning. Input
providers can still leak future information through closures: availability
must be audited by the caller. Scoring uses data, not origin vintages.

## bootstrap

### BootstrapResult

Source: [bootstrap](../../src/tsema/bootstrap.py).

Successful draws, explicit failures and marginal bootstrap intervals.

**Attributes**


- **`names`** (tuple[str, ...])
  Ordered selected names; duplicates are rejected.

- **`estimates`** (ndarray)
  One-sided response estimates for the recorded positive perturbations.

- **`draws`** (ndarray)
  Successful coefficient draws with shape (successful samples,
  coefficients).

- **`intervals`** (ndarray)
  Lower and upper marginal parameter bounds, in parameter order.

- **`standard_errors`** (ndarray)
  Marginal coefficient standard errors in original parameter units.

- **`failures`** (Mapping[int, str])
  Failed sample indices and their diagnostic messages; failed samples are
  excluded from reported moments.

- **`requested_samples`** (int)
  Number of requested bootstrap replications, including failures.

- **`confidence_level`** (float)
  Coverage level for marginal parameter intervals, strictly between zero
  and one.

- **`interval_method`** (str)
  Recorded bootstrap interval convention.

- **`rng_state_sha256`** (str)
  Digest of the generator state used to identify the random input.

**Notes**

Intervals describe individual parameters using successful refits. With
fewer than two successes, intervals and standard errors are NaN. Collecting
failures can change the distribution represented by the successful draws.

### bootstrap_parameters

Source: [bootstrap](../../src/tsema/bootstrap.py).

```text
bootstrap_parameters(result: LinearFit, *, samples: int=1000, rng: np.random.Generator, confidence_level: float=0.95, interval: str='percentile', failure: str='raise', refit: Callable[[np.random.Generator, LinearFit], LinearFit] | None=None, memory_budget_bytes: int=256 * 1024 ** 2) -> BootstrapResult
```

Refit Gaussian fixed-design OLS/AR samples or a user-declared generator.

**Parameters**


- **`result`** (LinearFit)
  Fitted linear regression with its retained estimation sample.

- **`samples`** (int, optional)
  Number of bootstrap replications. Default is 1000.

- **`rng`** (numpy.random.Generator)
  Explicit NumPy Generator. Its state advances when draws are generated.

- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

- **`interval`** (str, optional)
  Bootstrap interval: "percentile" or "basic". Default is 'percentile'.

- **`failure`** (str, optional)
  Use "raise" to stop at a failed refit or "collect" to retain explicit
  failure diagnostics. Default is "raise".

- **`refit`** (Callable[[numpy.random.Generator, LinearFit], LinearFit] | None, optional)
  Explicit data-generation/refit callback. None selects the supported
  fixed-design parametric bootstrap. Default is None.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

**Returns**


- **`BootstrapResult`**
  Successful coefficient draws, marginal intervals and explicit failed-
  refit diagnostics.

**Notes**

Default regressors must be fixed/exogenous: lagged responses, endogenous
regressors and IV need refit(rng, result) to regenerate/refit their complete
design. The caller asserts exogeneity by selecting this fixed-design API.
Initial p residuals are held fixed; restrictions and AR policy are retained.
The supplied Generator advances. Intervals are percentile or basic marginal
intervals; neither studentization nor BCa correction is implicit.

## continuation

### ContinuationResult

Source: [continuation](../../src/tsema/continuation.py).

Ordered stage results; an unsuccessful stage stops the declared path.

**Attributes**


- **`stages`** (tuple[SolveResult, ...])
  Solved continuation stages up to and including a returned failure.

- **`requested_stages`** (int)
  Number of stages declared in the continuation path.

**Notes**

No interpolation, stage insertion or path extrapolation is performed.
Every result retains the complete parameter configuration used at its stage.

#### ContinuationResult.success

```text
success (property)
```

Whether every declared stage satisfied the declared residual tolerances.

### solve_path

Source: [continuation](../../src/tsema/continuation.py).

```text
solve_path(problem: PreparedProblem, parameter_path: Sequence[Mapping[str, float]], *, solver: SolverOptions=SolverOptions(), initial: Mapping[str, Value] | None=None, failure: str='raise', max_stages: int=1000) -> ContinuationResult
```

Warm-start each explicit parameter stage from the preceding accepted root.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`parameter_path`** (Sequence[Mapping[str, float]])
  Complete parameter mappings, in the declared continuation order.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

- **`max_stages`** (int, optional)
  Maximum number of declared continuation stages. Default is 1000.

**Returns**


- **`ContinuationResult`**
  Ordered stage results and the complete requested stage count.

**Notes**

Every stage supplies all model parameters and obeys their bounds/equalities.
Root/domain/regime checks are exactly those of solve; this is not a global
root guarantee or stochastic expectation solver. failure='return' retains
an unsuccessful solver result and stops; invalid inputs/domain errors still
raise, just as in solve. max_stages bounds the number of complete solves.

## dataset

### Dataset

Source: [dataset](../../src/tsema/dataset.py).

A frozen mapping of unique series names; mixed calendars are explicit.

**Parameters**


- **`data`** (Mapping[str, Series])
  Mapping from unique series names to immutable Series objects.

- **`metadata`** (Mapping[str, Scalar] | None, optional)
  Descriptive scalar metadata, copied into an immutable mapping. Default
  is None.

**Notes**

Printing shows up to 12 periods and 6 series on a shared calendar.
NaN denotes a missing observation and an em dash denotes a period
outside a series' support. Mixed calendars show up to 12 series with
their frequencies, support and counts. An ellipsis marks omissions.

**Examples**

```pycon
>>> from tsema import Series
>>> data = Dataset({"income": Series([10, 12], start=(2024, 1), freq="Q")})
>>> data["income"].at((2024, 2))
12.0
```

#### Dataset constructor

```text
__init__(data: Mapping[str, Series], *, metadata: Mapping[str, Scalar] | None=None) -> None
```

#### Dataset.select

```text
select(names: str | Sequence[str]) -> Dataset
```

Select unique names in the requested order.

**Parameters**


- **`names`** (str | Sequence[str])
  One series name or an ordered sequence; duplicates are rejected.

**Returns**


- **`Dataset`**
  New dataset in the requested name order.

#### Dataset.rename

```text
rename(mapping: Mapping[str, str]) -> Dataset
```

Rename existing keys, rejecting collisions or nonexistent sources.

**Parameters**


- **`mapping`** (Mapping[str, str])
  Explicit replacement names or series, keyed by existing or added name.

**Returns**


- **`Dataset`**
  New dataset preserving series order under the explicit name mapping.

#### Dataset.with_series

```text
with_series(mapping: Mapping[str, Series]) -> Dataset
```

Return a new dataset with explicit additions/replacements.

**Parameters**


- **`mapping`** (Mapping[str, Series])
  Explicit replacement names or series, keyed by existing or added name.

**Returns**


- **`Dataset`**
  New dataset containing the explicit additions and replacements.

#### Dataset.combine

```text
combine(names: str | Sequence[str], *, reduction: str, join: str='outer', missing: str='propagate', weights: Sequence[float] | None=None) -> Series
```

Combine selected series without changing the dataset.

**Parameters**


- **`names`** (str | Sequence[str])
  One series name or an ordered sequence; duplicates are rejected.

- **`reduction`** (str)
  Pointwise "sum", "mean", "min" or "max" of the selected named series.

- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'outer'.

- **`missing`** (str, optional)
  Missing-value policy: "propagate" or "skip"; an all-missing reduction
  remains missing. Default is 'propagate'.

- **`weights`** (Sequence[float] | None, optional)
  One weight per input series: nonnegative for means, signed for sums. Weights
  are not accepted for min/max. Default is None.

**Returns**


- **`Series`**
  Combined series on the selected common support.

#### Dataset.coalesce

```text
coalesce(names: str | Sequence[str], *, join: str='outer') -> Series
```

Select the first available observation in the named priority order.

**Parameters**


- **`names`** (str | Sequence[str])
  One series name or an ordered sequence; duplicates are rejected.

- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'outer'.

**Returns**


- **`Series`**
  First finite observation at each period, following the declared series
  priority.

#### Dataset.align

```text
align(*, join: str='outer', calendar: Calendar | None=None) -> Dataset
```

Align all same-calendar series; no implicit frequency conversion.

**Parameters**


- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'outer'.

- **`calendar`** (Calendar | None, optional)
  Calendar that validates labels and defines period succession. No
  frequency conversion is inferred. Default is None.

**Returns**


- **`Dataset`**
  Inputs projected onto the requested common support, without frequency
  conversion.

#### Dataset.apply_scenario

```text
apply_scenario(scenario: Scenario) -> Dataset
```

Validate every original selection before applying ordered updates.

**Parameters**


- **`scenario`** (Scenario)
  Ordered immutable set of explicit data updates.

**Returns**


- **`Dataset`**
  New dataset after all original selections have been validated and
  updates applied.

### Scenario

Source: [dataset](../../src/tsema/dataset.py).

An ordered tuple of data updates, applied atomically to a Dataset.

**Parameters**


- **`updates`** (tuple[Update, ...])
  Ordered data updates to apply atomically.

### Update

Source: [dataset](../../src/tsema/dataset.py).

One explicit range replacement or addition, frozen on construction.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

- **`values`** (array_like)
  Observed values in period order; numeric series use float64 and NaN for
  missing observations.

- **`action`** (str, optional)
  Update operation: "replace" or "add". Default is 'replace'.

#### Update constructor

```text
__init__(name: str, start: object, end: object, *, values: ArrayLike, action: str='replace') -> None
```

## diagnostics

### chow_test

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
chow_test(y: ArrayLike, x: ArrayLike, *, split: int, restrictions: tuple[ArrayLike, ArrayLike] | None=None) -> TestStatistic
```

Test a declared sample split using the classical Chow F statistic.

**Parameters**


- **`y`** (array_like)
  Observed response vector with shape (observations,).

- **`x`** (array_like)
  Regressor matrix with shape (observations, coefficients). No intercept
  is added.

- **`split`** (int)
  Zero-based row boundary separating the two estimation segments.

- **`restrictions`** (tuple[array_like, array_like] | None, optional)
  Declared coefficient equalities or matrix/vector `(R, r)` defining
  `R @ beta = r`. Default is None.

**Returns**


- **`TestStatistic`**
  Classical Chow F statistic and its Gaussian OLS reference degrees of
  freedom.

**Notes**

The pooled and segment fits use the supplied restrictions and a common
independent Gaussian error variance. split is a zero-based row boundary.

### coefficient_stability_test

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
coefficient_stability_test(left: LinearFit, right: LinearFit) -> TestStatistic
```

Asymptotic Wald stability on covariance-supported free directions.

**Parameters**


- **`left`** (LinearFit)
  First operand; its role and support follow the selected operation.

- **`right`** (LinearFit)
  Second operand; its role and support follow the selected operation.

**Returns**


- **`TestStatistic`**
  Asymptotic Wald statistic on covariance-supported coefficient
  directions.

**Notes**

Assumes independent/appropriately separated segments; conditional AR
covariance ignores uncertainty from estimating error coefficients.

### coefficient_tests

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
coefficient_tests(result: LinearFit) -> tuple[FloatArray, FloatArray]
```

Return coefficient test ratios and p values in coefficient order.

**Parameters**


- **`result`** (LinearFit)
  Fitted regression or system result; point estimates are not changed by
  this operation.

**Returns**


- **`tuple[ndarray, ndarray]`**
  Coefficient test ratios and p-value arrays, both in fitted coefficient
  order.

**Notes**

Classical OLS uses Student t; IV/AR uses an asymptotic normal reference.

Zero standard errors produce NaN, not an infinite significance claim.

### goodness_of_fit

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
goodness_of_fit(result: LinearFit, y: ArrayLike, *, centered: bool, observation_history: ArrayLike | None=None, transformed: bool=False) -> dict[str, float | str]
```

Report R² using declared observation transforms and centering.

**Parameters**


- **`result`** (LinearFit)
  Fitted regression or system result; point estimates are not changed by
  this operation.

- **`y`** (array_like)
  Observed response vector with shape (observations,).

- **`centered`** (bool)
  Use deviations from the response mean when True, or the uncentered
  response sum of squares when False. Supply a boolean explicitly.

- **`observation_history`** (array_like | None, optional)
  Observed levels preceding a temporally transformed response. Default is
  None.

- **`transformed`** (bool, optional)
  Whether the supplied response is already in equation units; AR
  whitening still applies. Default is False.

**Returns**


- **`dict[str, float | str]`**
  R-squared, adjusted R-squared and their explicit centering convention.

**Notes**

AR fits compare the whitened response with conditional innovations.
transformed=True accepts an already observation-transformed response;
AR whitening is still applied. Otherwise raw history is required for
temporal response transforms. The response must match the fitted sample.

### nested_model_test

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
nested_model_test(full: LinearFit, restricted: LinearFit) -> TestStatistic
```

Compare explicitly supplied nested classical OLS fits on identical samples.

**Parameters**


- **`full`** (LinearFit)
  Unrestricted fit on the same observations as the restricted fit.

- **`restricted`** (LinearFit)
  Restricted fit on the same observations as the full fit.

**Returns**


- **`TestStatistic`**
  Classical F statistic under the caller-specified nesting and Gaussian
  OLS assumptions.

**Notes**

The caller owns scientific nesting; this function checks dimensions and SSE.

### predictive_stability_test

Source: [diagnostics](../../src/tsema/diagnostics.py).

```text
predictive_stability_test(result: LinearFit, y: ArrayLike, x: ArrayLike, *, inference: str='classical', history: tuple[ArrayLike, ArrayLike] | None=None, observation_history: ArrayLike | None=None, transformed: bool=False) -> TestStatistic
```

Held-out stability with explicit classical or conditional/asymptotic
inference.

**Parameters**


- **`result`** (LinearFit)
  Fitted regression or system result; point estimates are not changed by
  this operation.

- **`y`** (array_like)
  Observed response vector with shape (observations,).

- **`x`** (array_like)
  Regressor matrix with shape (observations, coefficients). No intercept
  is added.

- **`inference`** (str, optional)
  Reference convention: "classical" Gaussian OLS F or
  "conditional_asymptotic" chi-square. Default is 'classical'.

- **`history`** (tuple[array_like, array_like] | None, optional)
  Pair (response, design) of p preceding observed equation-unit rows for
  conditional AR prediction.

- **`observation_history`** (array_like | None, optional)
  Observed levels preceding a temporally transformed response. Default is
  None.

- **`transformed`** (bool, optional)
  Whether the supplied response is already in equation units; AR
  whitening still applies. Default is False.

**Returns**


- **`TestStatistic`**
  Predictive stability statistic under the explicitly selected reference
  convention.

**Notes**

observation_history contains raw levels needed by the observation map;
transformed=True accepts already prepared equation-unit responses.
For AR fits, history supplies p equation-unit responses/regressor rows immediately
preceding the held-out sample. The conditional chi-square approximation
treats fitted AR coefficients as fixed; it is not an exact Gaussian F test.

## directional

### DirectionalResponse

Source: [directional](../../src/tsema/directional.py).

Numerical dY/d(epsilon) along the recorded direction, epsilon -> 0+.

**Attributes**


- **`outputs`** (tuple[Output, ...])
  Endogenous outputs identified by variable and period, in result-row order.

- **`controls`** (tuple[Control, ...])
  Exogenous inputs or equation adjustments at specified periods,
  in control coordinate order.

- **`parameters`** (tuple[str, ...])
  Scalar parameter names in vector order for a parameter direction.

- **`direction`** (ndarray)
  Requested joint direction in the selected coordinate order.

- **`actual_direction`** (ndarray)
  Representable coordinate direction used by the final probe.

- **`steps`** (ndarray)
  Actual positive epsilon values at successive refinement levels.

- **`estimates`** (ndarray)
  Quotient history with shape (positive steps, requested outputs).

- **`error`** (ndarray)
  Absolute change between the last two quotient estimates, or infinity
  if only one estimate is available.

- **`success`** (bool)
  Whether all acceptance conditions for the requested operation were met.

- **`message`** (str)
  Human-readable numerical outcome or failure reason.

- **`baseline`** (SolveResult)
  Accepted model solution at the unperturbed inputs and parameters.

- **`trajectory`** (SolveResult)
  Model solution at the final probe.

- **`solver`** (SolverOptions)
  Root-solver settings actually used for this calculation.

**Notes**

Each row in `estimates` contains the quotients from one accepted probe.
The baseline solution initializes every probe independently. The final
quotient change in `error` measures numerical stabilization.

#### DirectionalResponse.values

```text
values (property)
```

The final one-sided quotient, in output units per unit epsilon.

#### DirectionalResponse.regime_changed

```text
regime_changed (property)
```

Whether the final positive probe uses a different regime from baseline.

### directional_response

Source: [directional](../../src/tsema/directional.py).

```text
directional_response(problem: PreparedProblem, *, outputs: Sequence[Output], direction: ArrayLike, controls: Sequence[Control] | None=None, parameters: str | Sequence[str] | None=None, step: float=0.001, atol: float=1e-06, rtol: float=0.0001, direction_rtol: float=1e-06, max_refinements: int=8, constraint_atol: float=0.0, constraint_rtol: float=1e-12, residual_atol: float=1e-13, residual_rtol: float=1e-13, solver: SolverOptions=SolverOptions(), initial: Mapping[str, Value] | None=None, failure: str='raise') -> DirectionalResponse
```

Estimate lim(epsilon->0+) [Y(u+epsilon*d)-Y(u)]/epsilon.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`outputs`** (Sequence[Output])
  Endogenous outputs identified by variable and period, in result-row order.

- **`direction`** (array_like)
  Literal joint input direction. It is not normalized; positive epsilon
  multiplies this vector.

- **`controls`** (Sequence[Control] | None, optional)
  Exogenous inputs or equation adjustments at specified periods,
  in control coordinate order. Default is None.

- **`parameters`** (str | Sequence[str] | None, optional)
  Scalar parameter names to perturb globally, in direction-vector order after
  controls. Default is None.

- **`step`** (float, optional)
  Positive initial perturbation magnitude for a one-sided response.
  Default is 0.001.

- **`atol`** (float, optional)
  Nonnegative absolute acceptance tolerance, in the units of the compared
  values. Default is 1e-06.

- **`rtol`** (float, optional)
  Nonnegative relative acceptance tolerance, applied to the documented
  comparison scale. Default is 0.0001.

- **`direction_rtol`** (float, optional)
  Tolerance for checking parameter directions against coefficient
  equalities. Default is 1e-06.

- **`max_refinements`** (int, optional)
  Maximum number of positive-step halvings. Default is 8.

- **`constraint_atol`** (float, optional)
  Absolute tolerance for path constraint feasibility, in constraint
  units. Default is 0.0.

- **`constraint_rtol`** (float, optional)
  Relative tolerance applied to each declared path constraint scale.
  Default is 1e-12.

- **`residual_atol`** (float, optional)
  Absolute tolerance on original equation residuals, in equation units.
  Default is 1e-13.

- **`residual_rtol`** (float, optional)
  Relative tolerance applied to each declared equation scale. Default is
  1e-13.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

**Returns**


- **`DirectionalResponse`**
  One-sided quotient estimates, actual steps, paths and stabilization
  diagnostics.

**Notes**

Select exactly one coordinate family, controls or scalar parameters.
The physical direction is never normalized. Parameter directions must be
tangent to coefficient equalities within the explicit constraint tolerances.
Steps are halved until three successive quotients agree within atol/rtol
in the same positive-probe regime, or max_refinements is exhausted.

direction_rtol bounds the relative rounding error in the actually applied
direction. Invalid probe domains are not repaired or reversed: reduce step
or select a feasible direction. Every inner solve must succeed; failure
controls only an unconverged directional estimate. Finite-step agreement
does not prove existence of the mathematical directional derivative.

## equation_text

### format_expression

Source: [equation_text](../../src/tsema/equation_text.py).

```text
format_expression(expression: Expression, *, limits: ExpressionLimits | None=None) -> str
```

Print an expression in the supported grammar, preserving grouping.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

**Returns**


- **`str`**
  Expression text preserving the operation grouping of the supplied tree.

### parse_equations

Source: [equation_text](../../src/tsema/equation_text.py).

```text
parse_equations(text: str, *, limits: ExpressionLimits | None=None, source: str='<equations>') -> tuple[Equation, ...]
```

Parse output=expression statements with # comments and balanced multiline
RHS.

**Parameters**


- **`text`** (str)
  One or more output = expression statements, with # comments and
  balanced multiline right-hand sides.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

- **`source`** (str, optional)
  Source label included in syntax and validation diagnostics. Default is
  '<equations>'.

**Returns**


- **`tuple[Equation, ...]`**
  Equation declarations in source order.

**Notes**

Expressions are delegated unchanged to parse_expression. Declarations,
branches and observation transformations remain structured model fields.

## errors

### AmbiguousRegime

Source: [errors](../../src/tsema/errors.py).

More than one branch is active for an equation.

### BoundaryError

Source: [errors](../../src/tsema/errors.py).

A requested temporal boundary cannot be represented.

### CalendarMismatch

Source: [errors](../../src/tsema/errors.py).

An operation requires matching calendars.

### ConvergenceError

Source: [errors](../../src/tsema/errors.py).

A numerical iteration failed its acceptance criteria.

### DomainError

Source: [errors](../../src/tsema/errors.py).

An operation is outside its real-valued mathematical domain.

### IdentificationError

Source: [errors](../../src/tsema/errors.py).

A statistical or inverse problem lacks required numerical rank.

### InvalidIndex

Source: [errors](../../src/tsema/errors.py).

A position, period or selection is invalid.

### MissingObservation

Source: [errors](../../src/tsema/errors.py).

An operation needs an observation that is missing.

### ModelSyntaxError

Source: [errors](../../src/tsema/errors.py).

A declarative document or expression cannot be parsed safely.

### ModelValidationError

Source: [errors](../../src/tsema/errors.py).

A model or expression violates a structural or semantic contract.

### ResourceLimitError

Source: [errors](../../src/tsema/errors.py).

Parsing or structural expansion exceeds a configured resource limit.

### TsemaError

Source: [errors](../../src/tsema/errors.py).

Base class for TSEMA validation and numerical errors.

## estimation

### FitResult

Source: [estimation](../../src/tsema/estimation.py).

Explicit fitted parameter mapping and per-equation results; model
unchanged.

**Attributes**


- **`parameters`** (Mapping[str, float])
  Estimated scalar parameters, keyed by the declared coefficient names.

- **`equations`** (Mapping[str, LinearFit])
  Fitted equation names mapped to their LinearFit results.

- **`sample_periods`** (Mapping[str, tuple[Period, ...]])
  Observed estimation periods for each equation, including AR
  conditioning rows.

- **`source_model`** (ModelSpec | None)
  Model declarations from which the fit was assembled, or None for direct
  array fits.

#### FitResult.error_states

```text
error_states() -> Mapping[str, ErrorState]
```

Create AR disturbance histories from the fitted observation sample.

**Returns**


- **`Mapping[str, ErrorState]`**
  Equation-to-AR-state mapping retaining the observed estimation periods.

**Notes**

States retain the estimation periods. A forecast starting after newer
observations requires explicitly reconstructed histories rather than
silently extrapolating these sample residuals.

#### FitResult.infer

```text
infer(*, method: str='conditional', confidence_level: float=0.95, lags: int=0, correction: bool=False, derivative_rtol: float=1e-05, rank_rtol: float | None=None) -> Mapping[str, InferenceResult]
```

Apply the same explicit infer_parameters policy independently per equation.

**Parameters**


- **`method`** (str, optional)
  Apply "conditional" or joint beta/AR "sandwich" inference separately to
  every fitted equation. Default is "conditional".

- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

- **`lags`** (int, optional)
  Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
  covariance where supported. Default is 0.

- **`correction`** (bool, optional)
  Apply the documented finite-sample degrees-of-freedom correction.
  Default is False.

- **`derivative_rtol`** (float, optional)
  Relative finite-difference step for numerical derivatives. Default is
  1e-05.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

**Returns**


- **`Mapping[str, InferenceResult]`**
  Parameter uncertainty under the selected inference convention;
  estimates remain unchanged.

**Notes**

For heterogeneous policies, call infer_parameters on individual equation
results and pass the resulting mapping to summary. Cross-equation
covariance is not estimated by this equation-by-equation estimation service.

#### FitResult.summary

```text
summary(*, inference: Mapping[str, InferenceResult] | None=None, centered: bool | None=None) -> FitSummary
```

Summarize fitted equations and their sample and uncertainty settings.

**Parameters**


- **`inference`** (Mapping[str, InferenceResult] | None, optional)
  Inference result, or an equation-to-inference mapping for grouped fits.
  None uses the fitted conditional covariance. Default is None.

- **`centered`** (bool | None, optional)
  Whether R-squared uses deviations from the response mean. None omits
  R-squared when supported. Default is None.

**Returns**


- **`FitSummary`**
  Structured coefficient and equation summaries suitable for printing or
  programmatic inspection.

### LinearFit

Source: [estimation](../../src/tsema/estimation.py).

Immutable regression result; covariance excludes estimated-AR uncertainty.

**Attributes**


- **`coefficients`** (ndarray)
  Coefficient values in declared order.

- **`covariance`** (ndarray)
  Covariance matrix in the declared coordinate order.

- **`fitted`** (ndarray)
  Fitted equation response values on the estimation sample.

- **`residuals`** (ndarray)
  Original equation residuals or structural regression residuals on the
  reported support.

- **`innovations`** (ndarray)
  Conditional sample innovations after AR filtering and conditioning, in
  equation units; equal to structural residuals when no AR errors are fitted.

- **`ar`** (ndarray)
  Estimated autoregressive error coefficients, in lag order.

- **`free_dimension`** (int)
  Number of identifiable coefficient directions after equality
  restrictions.

- **`df`** (int)
  Effective residual degrees of freedom after conditioning and
  restrictions.

- **`method`** (str)
  Estimator used: "ols" or "iv".

- **`history`** (tuple[tuple[float, ...], ...])
  Accepted coefficient/AR update vectors, each ordered as regression
  coefficients followed by AR coefficients.

- **`singular_values`** (ndarray)
  Singular values of the identified free design or local Jacobian.

- **`observation_transform`** (ObservationTransform)
  Map from variable levels to the equation response and error units.

- **`instrument_policy`** (str | None)
  IV-AR moment policy: "filtered" filters instruments; "levels" retains
  their levels after conditioning rows.

- **`error_spec`** (ErrorSpec)
  Effective AR estimation and stationarity settings retained by the fit.

- **`sample`** (RegressionSample | None)
  Response, design, restrictions and labels actually used for estimation.

- **`rank_rtol`** (float | None)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon.

- **`restriction_atol`** (float)
  Absolute feasibility tolerance for coefficient equalities in their
  original units.

- **`restriction_rtol`** (float)
  Relative feasibility tolerance for coefficient equalities.

**Notes**

Arrays use original coefficient units. Residuals/fitted refer to the complete
input sample; innovations refer to the effective conditional sample.
ar holds the fitted autoregressive error coefficients, df is the effective
residual degrees of freedom, and sse is the sum of squared innovations.
These conventional statistical abbreviations refer to this fitted sample,
not to solver iteration statistics.
instrument_policy records filtered/levels for IV-AR fits, or None when
instrument conditioning is not applicable.

#### LinearFit.infer

```text
infer(*, method: str='conditional', confidence_level: float=0.95, lags: int=0, correction: bool=False, derivative_rtol: float=1e-05, rank_rtol: float | None=None) -> InferenceResult
```

Compute coefficient uncertainty under an explicit inference convention.

**Parameters**


- **`method`** (str, optional)
  Use "conditional" covariance or joint beta/AR "sandwich" inference.
  Default is "conditional".

- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

- **`lags`** (int, optional)
  Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
  covariance where supported. Default is 0.

- **`correction`** (bool, optional)
  Apply the documented finite-sample degrees-of-freedom correction.
  Default is False.

- **`derivative_rtol`** (float, optional)
  Relative finite-difference step for numerical derivatives. Default is
  1e-05.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

**Returns**


- **`InferenceResult`**
  Parameter uncertainty under the selected inference convention;
  estimates remain unchanged.

#### LinearFit.bootstrap

```text
bootstrap(*, samples: int=1000, rng: np.random.Generator, confidence_level: float=0.95, interval: str='percentile', failure: str='raise', refit: Callable[[np.random.Generator, LinearFit], LinearFit] | None=None, memory_budget_bytes: int=256 * 1024 ** 2) -> BootstrapResult
```

Bootstrap coefficients with a fixed design or explicit refitting callback.

**Parameters**


- **`samples`** (int, optional)
  Number of bootstrap replications. Default is 1000.

- **`rng`** (numpy.random.Generator)
  Explicit NumPy Generator. Its state advances when draws are generated.

- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

- **`interval`** (str, optional)
  Bootstrap interval: "percentile" or "basic". Default is 'percentile'.

- **`failure`** (str, optional)
  Use "raise" to stop at a failed refit or "collect" to retain explicit
  failure diagnostics. Default is "raise".

- **`refit`** (Callable[[numpy.random.Generator, LinearFit], LinearFit] | None, optional)
  Explicit data-generation/refit callback. None selects the supported
  fixed-design parametric bootstrap. Default is None.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

**Returns**


- **`BootstrapResult`**
  Successful coefficient draws, marginal intervals and explicit failed-
  refit diagnostics.

#### LinearFit.summary

```text
summary(*, inference: InferenceResult | None=None, centered: bool | None=None) -> FitSummary
```

Summarize fitted coefficients, observations and uncertainty.

**Parameters**


- **`inference`** (InferenceResult | None, optional)
  Parameter inference result to display. None uses the fitted result's default
  inference. Default is None.

- **`centered`** (bool | None, optional)
  Whether R-squared uses deviations from the response mean. None omits
  R-squared when supported. Default is None.

**Returns**


- **`FitSummary`**
  Structured coefficient and equation summaries suitable for printing or
  programmatic inspection.

#### LinearFit.sse

```text
sse (property)
```

Sum of squared conditional innovations (structural residuals for IV).

#### LinearFit.variance

```text
variance (property)
```

Residual variance on effective degrees of freedom.

#### LinearFit.standard_errors

```text
standard_errors (property)
```

Coefficient standard errors in original units.

#### LinearFit.diagnostics

```text
diagnostics() -> Mapping[str, float | str]
```

Return scalar diagnostics, explicitly labelling inference assumptions.

**Returns**


- **`Mapping[str, float | str]`**
  Scalar fit diagnostics with explicit statistical and AR stopping
  conventions.

#### LinearFit.expanded_lag

```text
expanded_lag(basis: LagBasis, *, parameters: tuple[str, ...]) -> tuple[FloatArray, FloatArray]
```

Expand polynomial coefficients and covariance into ordinary lag weights.

**Parameters**


- **`basis`** (LagBasis)
  Polynomial lag basis defining the coefficient names and lag count.

- **`parameters`** (tuple[str, ...])
  Coefficient names matching the fitted vector order, including names
  outside the requested lag basis.

**Returns**


- **`tuple[ndarray, ndarray]`**
  Expanded lag weights and covariance in lag order.

**Notes**

Parameters lists coefficient names in this result's column order. The
returned weights and covariance are immutable snapshots.

### RegressionSample

Source: [estimation](../../src/tsema/estimation.py).

Immutable numerical sample actually fitted, in equation/design units.

**Attributes**


- **`response`** (ndarray)
  Observed response in equation units, one value per row.

- **`design`** (ndarray)
  Observed regressor matrix, with one row per response observation.

- **`instruments`** (ndarray | None)
  Observed IV instrument matrix, or None for OLS.

- **`particular`** (ndarray)
  One coefficient vector satisfying all equalities.

- **`null_space`** (ndarray)
  Orthonormal columns spanning feasible free coefficient directions.

- **`names`** (tuple[str, ...])
  Ordered selected names; duplicates are rejected.

- **`periods`** (tuple[Period, ...])
  Estimation periods in sample order. Empty for array fits without period labels.

- **`exclusions`** (tuple[tuple[Period, str], ...])
  Periods omitted by explicit sample rules, paired with their reasons.

**Notes**

response excludes any calibrated deterministic offset. Names and periods
are filled by model estimation; array fits use coefficient_1, ... labels.
The restriction basis parameterizes `beta = particular + null_space @ theta`.

### fit

Source: [estimation](../../src/tsema/estimation.py).

```text
fit(model: ModelSpec, data: Mapping[str, Value], *, index: PeriodIndex, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, regressions: tuple[RegressionSpec, ...] | None=None, rank_rtol: float | None=None, restriction_atol: float=1e-10, restriction_rtol: float=1e-09) -> FitResult
```

Construct regression matrices from observed data and estimate each equation separately.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  OLS coefficient selection without AR-error settings: a tuple for a single-equation
  model, or an equation-to-coefficient-tuples mapping. None uses stored
  declarations. Mutually exclusive with regressions; cannot replace stored
  regressions or bypass coefficient restrictions. Default is None.

- **`regressions`** (tuple[RegressionSpec, ...] | None, optional)
  Regression declarations selecting estimated coefficients, instruments,
  errors and samples. Default is None.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

- **`restriction_atol`** (float, optional)
  Absolute feasibility tolerance for coefficient equalities in their
  original units. Default is 1e-10.

- **`restriction_rtol`** (float, optional)
  Relative feasibility tolerance for coefficient equalities. Default is
  1e-09.

**Returns**


- **`FitResult`**
  Estimated scalar parameters, equation fits and the actual observed
  sample periods.

**Raises**


- **`IdentificationError`**
  If an observed regression design is not identified.

- **`MissingObservation`**
  If a required selected observation or temporal boundary is unavailable.

**Notes**

The caller supplies an explicit sample index; declared endpoints and masks
further restrict it. AR samples must be contiguous. Instruments, conditions
and every design value are evaluated on observed, not fitted, data.
Affine columns are assembled analytically in bounded NumPy batches;
structural checks run once per used expression and real-domain checks
remain active. Inactive rows and branches are not evaluated.

### fit_linear

Source: [estimation](../../src/tsema/estimation.py).

```text
fit_linear(y: ArrayLike, x: ArrayLike, *, instruments: ArrayLike | None=None, restrictions: tuple[ArrayLike, ArrayLike] | None=None, error: ErrorSpec=ErrorSpec(), rank_rtol: float | None=None, restriction_atol: float=1e-10, restriction_rtol: float=1e-09) -> LinearFit
```

Fit an explicit OLS or 2SLS regression, optionally with conditional AR errors.

**Parameters**


- **`y`** (array_like, shape (n,))
  Finite observed response in equation units.

- **`x`** (array_like, shape (n, k))
  Finite regressors. Include an intercept column explicitly when wanted.

- **`instruments`** (array_like, shape (n, m), optional)
  Instrument matrix selecting 2SLS; None selects OLS. Include any included
  exogenous regressors and intercept. Numerical rank does not establish
  instrument validity.

- **`restrictions`** (tuple of array_like, optional)
  Matrix/vector pair `(R, r)` imposing `R @ beta = r`. None is unrestricted.

- **`error`** (ErrorSpec, optional)
  Independent errors by default; positive order requests conditional feasible
  GLS with the declared AR, instrument and stopping policies.

- **`rank_rtol`** (float, optional)
  Relative singular-value threshold. None uses max(shape) times float64 eps.

- **`restriction_atol`** (float, optional)
  Absolute equality feasibility tolerance. Default is 1e-10.

- **`restriction_rtol`** (float, optional)
  Relative equality feasibility tolerance. Default is 1e-9.

**Returns**


- **`LinearFit`**
  Immutable coefficients, conditional covariance, fitted response, structural
  residuals, innovations, AR estimates and numerical sample/settings.

**Raises**


- **`IdentificationError`**
  If the free design or instrument projection is rank deficient.

- **`ConvergenceError`**
  If conditional AR iteration fails its acceptance criteria.

**Notes**

No rows are silently removed. With AR order p, the initial unfiltered OLS/2SLS
fit uses all observations; the first p observations then condition the AR
recurrence and are excluded from innovations. Returned structural residuals
retain all input rows. Conditional covariance excludes estimated-AR uncertainty.

For IV-AR, instrument_policy="filtered" filters instruments; "levels" retains
their levels on the same conditional sample. Levels requires IV and positive
AR order. The default joint stopping rule checks regression and AR updates;
convergence="ar" checks consecutive AR vectors only. ar_atol/ar_rtol may set
AR update tolerances separately from regression coefficient units.

**Examples**

```pycon
>>> result = fit_linear([1, 4, 5, 8], [[1, 0], [1, 1], [1, 2], [1, 3]])
>>> result.coefficients.round(6).tolist()
[1.2, 2.2]
>>> result.df
2
```

## evaluation

### evaluate

Source: [evaluation](../../src/tsema/evaluation.py).

```text
evaluate(expression: Expression, values: Mapping[str, Value], *, period: Period | None=None, limits: ExpressionLimits | None=None) -> float | bool
```

Evaluate one expression on supplied values at an optional explicit period.

**Parameters**


- **`expression`** (Expression)
  A direct AST or the result of parse_expression.

- **`values`** (mapping)
  Finite real scalars, booleans, and immutable Series indexed by name.

- **`period`** (Period, optional)
  Required when a series is referenced. Offsets shift this period.

- **`limits`** (ExpressionLimits, optional)
  Structural and expansion budgets, also applied to direct ASTs.

**Returns**


- **`float or bool`**
  The value at the requested point, without mutating the context.

### evaluate_equation

Source: [evaluation](../../src/tsema/evaluation.py).

```text
evaluate_equation(model: ModelSpec, output: str, data: Mapping[str, Value], *, parameters: Mapping[str, float] | None=None, period: Period | None=None) -> float
```

Evaluate one equation with conditional branches; do not solve simultaneous feedback.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`output`** (str)
  Endogenous variable whose equation or response is requested.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`period`** (Period | None, optional)
  Explicit calendar period to read or evaluate. Default is None.

**Returns**


- **`float`**
  Equation-implied variable level, after the inverse observation
  transform.

**Notes**

Output is in the variable's original units, after inverting the declared
left transformation. Every condition is evaluated; overlapping branches
fail. An observed fallback requires a finite supplied current value.

### evaluate_over

Source: [evaluation](../../src/tsema/evaluation.py).

```text
evaluate_over(expression: Expression, values: Mapping[str, Value], *, index: PeriodIndex, limits: ExpressionLimits | None=None) -> Series | BooleanSeries
```

Evaluate on an explicit complete support; missing/boundary inputs fail.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`values`** (Mapping[str, Value])
  Variable and parameter names mapped to scalar or labelled series values.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

**Returns**


- **`Series | BooleanSeries`**
  Numeric values in the same period order as the requested index.

## experiments

### ExperimentResult

Source: [experiments](../../src/tsema/experiments.py).

Streaming moments conditional on explicitly reported successful samples.

**Attributes**


- **`baseline`** (SolveResult)
  Accepted model solution at the unperturbed inputs and parameters.

- **`mean`** (ndarray)
  Sample mean in period-major, then endogenous-variable order.

- **`covariance`** (ndarray | None)
  Covariance matrix in the declared coordinate order.

- **`successful`** (int)
  Number of successful realizations included in the summaries.

- **`failures`** (Mapping[int, str])
  Failed sample indices and their diagnostic messages; failed samples are
  excluded from reported moments.

- **`trajectories`** (tuple[Dataset, ...])
  Retained successful paths in sample order, empty when retention is
  disabled.

- **`covariance_rounding_tolerance`** (float)
  Effective tolerance for covariance roundoff diagnostics.

- **`provenance`** (Mapping[str, str])
  Recorded input, random-generation or numerical-method information.

**Notes**

Vector order is period-major then model endogenous declaration order.
Baseline is separate and excluded from summaries. Covariance is sample
covariance with divisor successes-1, or NaN with fewer than two successes.

#### ExperimentResult.quantiles

```text
quantiles(probabilities: tuple[float, ...]=(0.05, 0.5, 0.95), *, memory_budget_bytes: int=256 * 1024 ** 2) -> ResultTable
```

Summarize pointwise empirical quantiles of retained successful paths.

**Parameters**


- **`probabilities`** (tuple[float, ...], optional)
  Unique quantile probabilities in [0, 1]. Default is (0.05, 0.5, 0.95).

- **`memory_budget_bytes`** (int, optional)
  Planned stack and interpolation workspace budget, excluding retained
  paths and Python table rows. Default is 256 MiB.

**Returns**


- **`ResultTable`**
  Period, variable, probability and value, with success/failure counts.
  Metadata identifies the perturbed channels and fixed quantities.

**Notes**

Requires run_experiment(retain=True) and at least one successful path.
Quantiles use NumPy's linear interpolation and exclude failed replications.
They are pointwise conditional simulation summaries, not simultaneous
bands, parameter confidence intervals or automatically calibrated forecasts.
Failures can select the retained distribution; inspect their diagnostics.

#### ExperimentResult.variance

```text
variance (property)
```

Pointwise sample variances, available without a quadratic-size matrix.

### ShockSpec

Source: [experiments](../../src/tsema/experiments.py).

Explicit channels and roles for additive exogenous/equation-unit shocks.

**Parameters**


- **`names`** (tuple[str, ...])
  Ordered selected names; duplicates are rejected.

- **`role`** (str)
  Additive shock role: "exo", equation "adjustment" or AR
  "innovation".

### run_experiment

Source: [experiments](../../src/tsema/experiments.py).

```text
run_experiment(problem: PreparedProblem, *, shocks: ShockSpec | tuple[ShockSpec, ...] | Mapping[str, tuple[str, ...]], samples: int, rng: np.random.Generator | None=None, covariance: ArrayLike | None=None, draws: ArrayLike | None=None, solver: SolverOptions=SolverOptions(), initial: Mapping[str, Value] | None=None, warm_start: bool=False, failure: str='raise', retain: bool=False, execution: str='auto', batch_size: int=64, covariance_atol: float=1e-12, covariance_rtol: float=1e-10, psd_rtol: float=100 * np.finfo(float).eps, covariance_mode: str='full', memory_budget_bytes: int=256 * 1024 * 1024) -> ExperimentResult
```

Run explicit shocks or joint-normal draws with streaming mean/covariance.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`shocks`** (ShockSpec | tuple[ShockSpec, ...] | Mapping[str, tuple[str, ...]])
  Explicit shock declarations or role-to-channel-tuples mapping, for example
  {"exo": ("in",)}. Roles are exo, adjustment and innovation.
  Mapping and tuple order determine the channel/covariance coordinates.

- **`samples`** (int)
  Positive number of realizations to generate.

- **`rng`** (numpy.random.Generator | None, optional)
  Explicit NumPy Generator. Its state advances when draws are generated.
  Default is None.

- **`covariance`** (array_like | None, optional)
  Covariance matrix in the declared coordinate order. Default is None.

- **`draws`** (array_like | None, optional)
  Explicit additive shocks with shape (samples, periods, channels), in
  ShockSpec channel order. Default is None.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`warm_start`** (bool, optional)
  Use the last successful root to initialize the next ordered scenario or
  realization. False keeps starts independent. Default is False.

- **`failure`** (str, optional)
  Use "raise" to stop at the first failed realization or "collect" to
  record failures and summarize successful paths. Default is "raise".

- **`retain`** (bool, optional)
  Retain every successful trajectory instead of summaries alone. Default
  is False.

- **`execution`** (str, optional)
  Execution policy: "auto", "scalar" or "batch". Explicit batch mode
  requires structural eligibility. Default is 'auto'.

- **`batch_size`** (int, optional)
  Maximum number of columns or realizations processed in one numerical
  workspace. Default is 64.

- **`covariance_atol`** (float, optional)
  Absolute tolerance for covariance symmetry and numerical validation.
  Default is 1e-12.

- **`covariance_rtol`** (float, optional)
  Relative tolerance for covariance symmetry checks. Default is 1e-10.

- **`psd_rtol`** (float, optional)
  Relative tolerance for accepting roundoff-sized negative covariance
  eigenvalues. Default is 100 * np.finfo(float).eps.

- **`covariance_mode`** (str, optional)
  Retain "full" covariance or only "diagonal" pointwise variances.
  Default is 'full'.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.

**Returns**


- **`ExperimentResult`**
  Conditional sample moments, counts, diagnostics and optionally retained
  paths.

**Notes**

Explicit draws have shape (samples, periods, channels) and define their own
dependence. Generated draws use an explicit Generator and independent time
innovations with the supplied channel covariance. initial supplies a fixed
guess separately from observations for the baseline and every sample.
It selects scalar execution; explicit batch execution rejects initial guesses.
By default every sample starts independently. warm_start=True explicitly
starts the first sample at the baseline root and later samples at the last
accepted solution, in draw order. Failed solves do not replace that root. This
selects scalar execution and may change root selection or order dependence.
The effective choice is recorded in result.provenance["warm_start"].

### solve_scenarios

Source: [experiments](../../src/tsema/experiments.py).

```text
solve_scenarios(problem: PreparedProblem, scenarios: Mapping[str, Scenario], *, solver: SolverOptions=SolverOptions(), failure: str='raise', initial: Mapping[str, Value] | None=None, warm_start: bool=False) -> Mapping[str, SolveResult]
```

Solve data scenarios independently with an optional common initial guess.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`scenarios`** (Mapping[str, Scenario])
  Named data scenarios in the intended execution order.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`warm_start`** (bool, optional)
  Use the last successful root to initialize the next ordered scenario or
  realization. False keeps starts independent. Default is False.

**Returns**


- **`Mapping[str, SolveResult]`**
  Scenario-to-result mapping in the requested execution order.

**Notes**

Initial guesses are separate from observations and are not passed from the
preceding scenario by default. With warm_start=True, the last accepted solution
initializes the next scenario in mapping iteration order; failures do not
replace it. This can change root selection in models with multiple equilibria.
Every scenario retains its own residual acceptance.

## expression_parser

### parse_expression

Source: [expression_parser](../../src/tsema/expression_parser.py).

```text
parse_expression(text: str, *, limits: ExpressionLimits | None=None, source: str='<expression>') -> Expression
```

Parse the safe expression language into immutable domain nodes.

**Parameters**


- **`text`** (str)
  One expression following the documented grammar.

- **`limits`** (ExpressionLimits, optional)
  Finite parsing and temporal-expansion budgets.

- **`source`** (str)
  Diagnostic identifier, such as a document path and field name.

**Returns**


- **`Expression`**
  A typed, size-checked expression; undeclared names are checked by a model.

**Raises**


- **`ModelSyntaxError`**
  If the text is outside the supported expression grammar.

- **`ResourceLimitError`**
  If parsing or structural expansion exceeds the configured limits.

**Notes**

lag(expression, periods) and lead(expression, periods) evaluate the entire
expression at an earlier or later calendar period. The period count is an
explicit nonnegative integer literal. For example, lag(x - z, 2) reads both
x and z two periods earlier; scalar parameters remain constant.

## expressions

### Binary

Source: [expressions](../../src/tsema/expressions.py).

An arithmetic, comparison or logical operation on typed operands.

**Parameters**


- **`operator`** (str)
  Supported arithmetic, comparison or logical operator.

- **`left`** (Expression)
  First operand; its role and support follow the selected operation.

- **`right`** (Expression)
  Second operand; its role and support follow the selected operation.

### Call

Source: [expressions](../../src/tsema/expressions.py).

An allowlisted mathematical or complete-window reduction.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`arguments`** (tuple[Expression, ...])
  Ordered argument expressions for the selected function.

### Constant

Source: [expressions](../../src/tsema/expressions.py).

A finite real literal or an explicitly boolean literal.

**Parameters**


- **`value`** (float | bool)
  Finite real number or an explicitly boolean literal.

### Expression

Source: [expressions](../../src/tsema/expressions.py).

```text
type Expression = Constant | Reference | Unary | Binary | Offset | Call | PolynomialLag
```

### ExpressionInfo

Source: [expressions](../../src/tsema/expressions.py).

Validated result type and bounded structural cost before expansion.

**Attributes**


- **`kind`** (Kind)
  Validated expression result type: real or bool.

- **`nodes`** (int)
  Number of nodes visited while validating the expression.

- **`expanded_nodes`** (int)
  Bounded expression size after temporal and lag expansion.

- **`min_offset`** (int)
  Minimum signed temporal offset; negative values denote lags.

- **`max_offset`** (int)
  Maximum signed temporal offset; positive values denote leads.

### ExpressionLimits

Source: [expressions](../../src/tsema/expressions.py).

Finite budgets shared by direct ASTs and declarative frontends.

**Parameters**


- **`document_bytes`** (int, optional)
  Maximum combined byte count for a model document and its referenced
  files. Default is 10 * 1024 * 1024.

- **`expression_bytes`** (int, optional)
  Maximum byte length of one expression string. Default is 64 * 1024.

- **`nodes`** (int, optional)
  Maximum number of expression nodes. Default is 10000.

- **`nesting`** (int, optional)
  Maximum allowed nesting depth. Default is 128.

- **`literal_digits`** (int, optional)
  Maximum digits in a numeric literal. Default is 256.

- **`offset`** (int, optional)
  Maximum absolute temporal offset after expansion. Default is 10000
  periods.

- **`expanded_nodes`** (int, optional)
  Maximum total nodes after temporal and polynomial-lag expansion.
  Default is 1000000.

### LagBasis

Source: [expressions](../../src/tsema/expressions.py).

A normalized polynomial basis over q lag positions 0 through q-1.

**Parameters**


- **`coefficients`** (tuple[str, ...])
  Ordered names of the polynomial basis coefficients, from degree zero
  upward.

- **`length`** (int)
  Number of lag weights, at offsets zero through length minus one.

#### LagBasis.expand

```text
expand(parameters: Mapping[str, float]) -> tuple[float, ...]
```

Return expanded lag coefficients; no estimator is involved.

**Parameters**


- **`parameters`** (Mapping[str, float])
  Scalar parameter values keyed by declared name.

**Returns**


- **`tuple[float, ...]`**
  Ordinary lag weights, from lag zero through the last basis position.

### Offset

Source: [expressions](../../src/tsema/expressions.py).

Evaluate the complete operand at t+steps; parameters remain constant.

**Parameters**


- **`operand`** (Expression)
  Expression to transform or evaluate at another period.

- **`steps`** (int)
  Signed period offset: negative values implement lag, positive values
  implement lead, and zero leaves the evaluation period unchanged.

**Notes**

The complete operand is evaluated at the shifted calendar period. Expression
text uses lag(expression, periods) or lead(expression, periods); constants
and scalar parameters remain constant.

### PolynomialLag

Source: [expressions](../../src/tsema/expressions.py).

A weighted sum of a shifted expression and a declared polynomial basis.

**Parameters**


- **`operand`** (Expression)
  Expression to transform or evaluate at another period.

- **`basis`** (LagBasis)
  Polynomial lag basis defining the coefficient names and lag count.

### Reference

Source: [expressions](../../src/tsema/expressions.py).

A declared scalar parameter or time-indexed variable name.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

### Unary

Source: [expressions](../../src/tsema/expressions.py).

Numeric sign or boolean negation.

**Parameters**


- **`operator`** (str)
  Supported arithmetic, comparison or logical operator.

- **`operand`** (Expression)
  Expression to transform or evaluate at another period.

### inspect_expression

Source: [expressions](../../src/tsema/expressions.py).

```text
inspect_expression(expression: Expression, symbols: Mapping[str, Kind] | None=None, *, limits: ExpressionLimits | None=None) -> ExpressionInfo
```

Infer types and bound structural expansion before any numeric evaluation.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`symbols`** (Mapping[str, Kind] | None, optional)
  Known real/boolean names for structural validation. None performs
  context-free checks. Default is None.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

**Returns**


- **`ExpressionInfo`**
  Validated expression type and bounded structural expansion costs.

**Notes**

With no symbol registry, references are treated as real. A supplied registry
rejects every undeclared reference, including polynomial coefficients.

### is_affine

Source: [expressions](../../src/tsema/expressions.py).

```text
is_affine(expression: Expression, estimated: set[str]) -> bool
```

Check structural affinity in selected parameters without building a design.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`estimated`** (set[str])
  Names treated as estimated coefficients when checking affine structure.

**Returns**


- **`bool`**
  Whether the expression is structurally affine in the selected
  coefficients.

### temporal_references

Source: [expressions](../../src/tsema/expressions.py).

```text
temporal_references(expression: Expression, *, variables: set[str] | None=None, limits: ExpressionLimits | None=None) -> Mapping[str, frozenset[int]]
```

Collect exact reference offsets, expanding windows within checked budgets.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`variables`** (set[str] | None, optional)
  Declared variable roles or selected variable names for structural
  analysis. Default is None.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

**Returns**


- **`Mapping[str, frozenset[int]]`**
  Reference-to-offset mapping, with complete windows expanded within the
  budgets.

### validate_expression

Source: [expressions](../../src/tsema/expressions.py).

```text
validate_expression(expression: Expression, symbols: Mapping[str, Kind] | None=None, *, limits: ExpressionLimits | None=None) -> Kind
```

Validate types/resources and return the real/bool result type.

**Parameters**


- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`symbols`** (Mapping[str, Kind] | None, optional)
  Known real/boolean names for structural validation. None performs
  context-free checks. Default is None.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

**Returns**


- **`Kind`**
  Validated real or boolean result type.

## inference

### InferenceResult

Source: [inference](../../src/tsema/inference.py).

Labelled parameter uncertainty with an explicit inferential reference.

**Attributes**


- **`names`** (tuple[str, ...])
  Ordered selected names; duplicates are rejected.

- **`estimates`** (ndarray)
  Point estimates in the same order as the labelled coefficient names.

- **`covariance`** (ndarray)
  Covariance matrix in the declared coordinate order.

- **`standard_errors`** (ndarray)
  Marginal coefficient standard errors in original parameter units.

- **`statistics`** (ndarray)
  Marginal coefficient test ratios in coefficient order.

- **`pvalues`** (ndarray)
  Marginal tail probabilities in coefficient order.

- **`intervals`** (ndarray)
  Lower and upper marginal parameter bounds, in parameter order.

- **`method`** (str)
  Recorded inference convention: "conditional" or "sandwich".

- **`distribution`** (str)
  Reference distribution or shock family, as described in Notes.

- **`confidence_level`** (float)
  Coverage level for marginal parameter intervals, strictly between zero
  and one.

- **`lags`** (int)
  Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
  covariance where supported.

- **`correction`** (bool)
  Apply the documented finite-sample degrees-of-freedom correction.

- **`derivative_rtol`** (float | None)
  Relative finite-difference step for numerical derivatives.

- **`rank_rtol`** (float | None)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon.

**Notes**

`conditional` covers regression coefficients only. `sandwich` covers `beta` and
`phi` jointly, using HC0 at `lags=0` or Bartlett HAC for positive `lags`. It is
asymptotic and requires valid moment, stationarity and regularity assumptions.

### infer_parameters

Source: [inference](../../src/tsema/inference.py).

```text
infer_parameters(result: LinearFit | JointFit, *, method: str='conditional', confidence_level: float=0.95, lags: int=0, correction: bool=False, derivative_rtol: float=1e-05, rank_rtol: float | None=None) -> InferenceResult
```

Infer parameters without refitting or changing the chosen estimator.

**Parameters**


- **`result`** (LinearFit | JointFit)
  Fitted regression or system result; point estimates are not changed by
  this operation.

- **`method`** (str, optional)
  Inference convention: "conditional" or joint beta/AR "sandwich".
  Default is 'conditional'.

- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

- **`lags`** (int, optional)
  Nonnegative HAC bandwidth. Zero selects heteroskedasticity-only
  covariance where supported. Default is 0.

- **`correction`** (bool, optional)
  Apply the documented finite-sample degrees-of-freedom correction.
  Default is False.

- **`derivative_rtol`** (float, optional)
  Relative finite-difference step for numerical derivatives. Default is
  1e-05.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

**Returns**


- **`InferenceResult`**
  Labelled covariance, reference distribution, marginal tests and
  confidence intervals.

**Notes**

`conditional` retains the existing covariance for `beta` and excludes
uncertainty in `phi`. `sandwich` stacks IV/OLS normal-equation scores
for the free regression coefficients and
AR auxiliary-regression scores. A central numerical bread includes the
effect of `phi` on the design and, for filtered IV, on the instruments.
`lags` selects the Bartlett HAC bandwidth. Zero gives HC0. `correction`
multiplies the score covariance by `n/(n-free_beta-p)`. No exogeneity or small-sample
validity is inferred from a numerical rank check.

## interventions

### Control

Source: [interventions](../../src/tsema/interventions.py).

A controllable exogenous value or equation adjustment at one period.

**Parameters**


- **`name`** (str)
  Name of the controlled input or adjusted equation.

- **`period`** (Period)
  Explicit calendar period to read or evaluate.

- **`role`** (str, optional)
  Control role: "exo" or equation "adjustment". Default is
  'exo'.

- **`scale`** (float | None, optional)
  Positive coordinate scale used in numerical acceptance or constraint
  checks. Default is None.

**Notes**

This is a policy/sensitivity control, not an IV regression instrument.
role selects 'exo' or 'adjustment'; scale optionally declares a
physical coordinate scale independently of output and equation units.

### Output

Source: [interventions](../../src/tsema/interventions.py).

An endogenous variable at one selected period of the solution path.

**Parameters**


- **`name`** (str)
  Name of the endogenous variable.

- **`period`** (Period)
  Explicit calendar period to read or evaluate.

## iv_diagnostics

### IVDiagnostics

Source: [iv_diagnostics](../../src/tsema/iv_diagnostics.py).

First-stage fits, conditional relevance and an optional joint null test.

**Attributes**


- **`first_stage`** (Mapping[str, LinearFit])
  Each endogenous regressor fitted on the original instrument matrix.
  Instrument coefficients use instrument_1, instrument_2, ... labels.

- **`partial_r_squared`** (Mapping[str, float])
  Excluded-instrument explanatory power after projecting out included controls.

- **`strength`** (Mapping[str, TestStatistic])
  Classical partial F or robust Wald chi-square for excluded relevance.

- **`anderson_rubin`** (TestStatistic | None)
  Test of the supplied joint null on all endogenous coefficients.

- **`covariance`** (str)
  Homoskedastic, HC0 or Bartlett HAC convention used by the tests.

- **`warnings`** (tuple[str, ...])
  Applicability and identification qualifications.

- **`strength_unavailable`** (Mapping[str, str])
  Regressor-specific reasons for unavailable relevance tests. The matching
  strength statistic has NaN statistic/pvalue and reference='unavailable'.

### iv_diagnostics

Source: [iv_diagnostics](../../src/tsema/iv_diagnostics.py).

```text
iv_diagnostics(result: LinearFit, *, endogenous: str | Sequence[str], covariance: str='homoskedastic', lags: int=0, correction: bool=False, null: Mapping[str, float] | None=None, rank_rtol: float | None=None, perfect_fit_rtol: float=100 * np.finfo(float).eps) -> IVDiagnostics
```

Diagnose unrestricted 2SLS and test a joint endogenous-coefficient null.

**Parameters**


- **`result`** (LinearFit)
  IV fit retaining its numerical sample. AR-error fits and coefficient
  restrictions are rejected rather than assigned unsupported inference.

- **`endogenous`** (str | Sequence[str])
  A single coefficient name or an ordered sequence naming design columns
  that are econometrically endogenous.
  Remaining design columns are declared included exogenous controls; these
  must lie in the instrument span. This is distinct from model variable roles.

- **`covariance`** (str, optional)
  'homoskedastic' gives partial F; 'HC0' or 'HAC' gives Wald chi-square.
  Default is 'homoskedastic'. Robust tests are asymptotic.

- **`lags`** (int, optional)
  Bartlett bandwidth for HAC. Positive values require `covariance="HAC"`
  and consecutive periods when the sample has a time index. Default is 0.

- **`correction`** (bool, optional)
  Multiply robust covariance by n/(n-rank(Z)). Default is False.
  Available only for HC0/HAC.

- **`null`** (Mapping[str, float] | None, optional)
  Joint null values for exactly all endogenous coefficients. None omits
  Anderson–Rubin. Included exogenous coefficients remain nuisance parameters.

- **`rank_rtol`** (float | None, optional)
  Relative SVD rank tolerance. None uses the shape-aware default.

- **`perfect_fit_rtol`** (float, optional)
  Relative residual-norm tolerance measured against response variation
  after included controls are removed, not against its level. Default is
  100 * float64 machine epsilon. An input-resolution and numerical-solve
  floor also applies; zero removes only the user-relative margin.

**Returns**


- **`IVDiagnostics`**
  Immutable first stages, partial R-squared, relevance tests and optional
  weak-instrument-robust Anderson–Rubin test.

**Notes**

AR tests regress y-X_endogenous*null on all instruments and test the excluded
instrument space conditional on included exogenous controls. Classical F is
exact under independent homoskedastic Gaussian structural errors. HC0/HAC
versions use asymptotic Wald inference under valid moments and the chosen
dependence assumptions; weak relevance does not invalidate the joint null.
Perfect numerical prediction retains its first-stage fit and partial R²,
but returns an unavailable relevance statistic with an explicit reason;
it does not prevent an independently nondegenerate Anderson–Rubin regression.
No confidence-set inversion or subvector inference is supplied. Marginal
first-stage tests do not establish joint identification with multiple endogenous
regressors, and robust chi-square is not the classical 'F > 10' diagnostic.

## joint_estimation

### JointFit

Source: [joint_estimation](../../src/tsema/joint_estimation.py).

Immutable system or nonlinear estimates, with labelled joint covariance.

**Attributes**


- **`names`** (tuple[str, ...])
  Ordered selected names; duplicates are rejected.

- **`coefficients`** (ndarray)
  Coefficient values in declared order.

- **`covariance`** (ndarray | None)
  Covariance matrix in the declared coordinate order.

- **`fitted`** (Mapping[str, ndarray])
  Fitted equation response values on the estimation sample.

- **`residuals`** (Mapping[str, ndarray])
  Original equation residuals or structural regression residuals on the
  reported support.

- **`method`** (str)
  Estimator identifier: "gls", "sur" or "nonlinear_least_squares".

- **`diagnostics`** (Mapping[str, float | int | str])
  Labelled fit or solve diagnostics, including the applicable numerical
  and statistical conventions.

- **`parameters`** (Mapping[str, float])
  Complete scalar parameter mapping, combining estimates and calibrated
  values.

- **`periods`** (tuple[Period, ...])
  Estimation periods in sample order. Empty for direct array fits.

- **`source_model`** (ModelSpec | None)
  Model declarations from which the fit was assembled, or None for direct
  array fits.

- **`settings`** (Mapping[str, float | int | str | bool | None])
  Numerical settings used for estimation.

- **`weighting_covariance`** (ndarray | None)
  Equation-error covariance used to weight the joint estimate.

- **`error_covariance`** (ndarray | None)
  Equation-error covariance estimated from the final residuals of the
  linear system fit, in equation order. None for nonlinear fits.

**Notes**

Covariance is conditional on SUR weights or a local nonlinear linearization;
it is unavailable at active nonlinear bounds. No AR state is estimated by
these methods. source_model is present for model fits and absent for arrays.

#### JointFit.infer

```text
infer(*, confidence_level: float=0.95) -> InferenceResult
```

Return normal marginal inference for the reported joint covariance.

**Parameters**


- **`confidence_level`** (float, optional)
  Coverage level for marginal parameter intervals, strictly between zero
  and one. Default is 0.95.

**Returns**


- **`InferenceResult`**
  Parameter uncertainty under the selected inference convention;
  estimates remain unchanged.

**Notes**

Estimated SUR weights and nonlinear curvature are treated conditionally.
This is not a weak-instrument, selection or active-bound correction.

#### JointFit.summary

```text
summary(*, inference: InferenceResult | None=None) -> FitSummary
```

Summarize joint coefficients, covariance and sample diagnostics.

**Parameters**


- **`inference`** (InferenceResult | None, optional)
  Parameter inference result to display. None uses the fitted result's default
  inference. Default is None.

**Returns**


- **`FitSummary`**
  Structured coefficient and equation summaries suitable for printing or
  programmatic inspection.

#### JointFit.error_states

```text
error_states() -> Mapping[str, ErrorState]
```

Return an empty state mapping: joint methods here do not estimate AR
errors.

**Returns**


- **`Mapping[str, ErrorState]`**
  Equation-to-AR-state mapping retaining the observed estimation periods.

### SystemOptions

Source: [joint_estimation](../../src/tsema/joint_estimation.py).

SUR iteration, equality, rank and dense-workspace policy.

**Parameters**


- **`iterate`** (bool, optional)
  Iterate feasible SUR weights when True; False performs the two-step
  estimate. Default is False.

- **`max_iterations`** (int, optional)
  Maximum accepted outer iterations; exhaustion does not count as
  convergence. Default is 100.

- **`atol`** (float, optional)
  Nonnegative absolute acceptance tolerance, in the units of the compared
  values. Default is 1e-10.

- **`rtol`** (float, optional)
  Nonnegative relative acceptance tolerance, applied to the documented
  comparison scale. Default is 1e-08.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

- **`covariance_rtol`** (float, optional)
  Relative tolerance for covariance symmetry checks. Default is 1e-12.

- **`restriction_atol`** (float, optional)
  Absolute feasibility tolerance for coefficient equalities in their
  original units. Default is 1e-10.

- **`restriction_rtol`** (float, optional)
  Relative feasibility tolerance for coefficient equalities. Default is
  1e-09.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

**Notes**

iterate=False performs conventional two-step SUR. With a known covariance,
only one GLS step is needed and iterate=True is inapplicable.

### fit_linear_system

Source: [joint_estimation](../../src/tsema/joint_estimation.py).

```text
fit_linear_system(responses: Mapping[str, ArrayLike], designs: Mapping[str, ArrayLike], *, coefficient_names: Mapping[str, tuple[str, ...]] | None=None, error_covariance: ArrayLike | None=None, restrictions: tuple[ArrayLike, ArrayLike] | None=None, options: SystemOptions=SystemOptions()) -> JointFit
```

Fit a balanced linear system by known-covariance GLS or feasible SUR.

**Parameters**


- **`responses`** (Mapping[str, array_like])
  Equation-to-response mapping, with observations in the same row order.

- **`designs`** (Mapping[str, array_like])
  Equation-to-design mapping. Rows must identify the same observations
  across equations.

- **`coefficient_names`** (Mapping[str, tuple[str, ...]] | None, optional)
  Column names for each design matrix. Names shared across equations
  identify the same coefficient. Default is None.

- **`error_covariance`** (array_like | None, optional)
  Known positive-definite equation-error covariance in equation order.
  None estimates feasible SUR weights. Default is None.

- **`restrictions`** (tuple[array_like, array_like] | None, optional)
  Declared coefficient equalities or matrix/vector `(R, r)` defining
  `R @ beta = r`. Default is None.

- **`options`** (SystemOptions, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is SystemOptions().

**Returns**


- **`JointFit`**
  Joint coefficients and covariance in the global coefficient-name order.

**Notes**

Row positions must describe the same observations in every equation. Shared
coefficient labels impose equality across equations; otherwise labels are
equation-qualified. No intercept, row deletion or covariance ridge is added.
Feasible covariance uses E.T@E/n; uncertainty is conditional on fitted weights.
Regressors must satisfy the chosen exogeneity assumptions; SUR is not 3SLS.

### fit_system

Source: [joint_estimation](../../src/tsema/joint_estimation.py).

```text
fit_system(model: ModelSpec, data: Mapping[str, Value], *, index: PeriodIndex, estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, regressions: tuple[RegressionSpec, ...] | None=None, error_covariance: ArrayLike | None=None, options: SystemOptions=SystemOptions()) -> JointFit
```

Estimate linear equations jointly using SUR or known-covariance GLS.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  Coefficient tuples by equation, or a tuple for a single-equation model.
  Shared names are estimated jointly. None uses stored declarations.
  Cannot replace stored regressions; mutually exclusive with regressions.
  Global coefficient equalities remain enforced. Default is None.

- **`regressions`** (tuple[RegressionSpec, ...] | None, optional)
  Explicit complete replacement of stored regression declarations for this
  call. Must be OLS without AR errors. Default is None.

- **`error_covariance`** (array_like | None, optional)
  Known positive-definite equation-error covariance in equation order.
  None estimates feasible SUR weights. Default is None.

- **`options`** (SystemOptions, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is SystemOptions().

**Returns**


- **`JointFit`**
  Joint coefficients and covariance with equation-level samples and the
  effective weighting covariance.

**Notes**

Regression declarations must be OLS without AR errors and select identical
periods. Global coefficient equalities and shared names are supported.
Equation and parameter declaration order determines covariance coordinates.

## model

### Branch

Source: [model](../../src/tsema/model.py).

A boolean activation condition and the corresponding real expression.

**Parameters**


- **`when`** (Expression)
  Boolean condition activating this equation branch.

- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

### Equation

Source: [model](../../src/tsema/model.py).

An equation defining one endogenous variable, with optional conditional branches.

**Parameters**


- **`output`** (str)
  Endogenous variable defined by this equation.

- **`expression`** (Expression | None, optional)
  Right-hand-side expression. None requires nonempty conditional branches.
  Default is None.

- **`branches`** (tuple[Branch, ...], optional)
  Conditional alternatives. At most one condition may hold at a period.
  Default is ().

- **`transform`** (str | ObservationTransform, optional)
  Map from output levels to equation units. Default is "identity";
  temporal maps use ObservationTransform with an explicit lag.

- **`fallback`** (str, optional)
  Uncovered-branch policy: "error" or "observed". Default is 'error'.

**Attributes**


- **`observation_transform`** (ObservationTransform)
  Validated dependent-variable transformation used by estimation and simulation.

**Notes**

Strings are not domain expressions. Use explicit AST nodes or the separate
parse_expression frontend; this object never invokes a parser implicitly.

#### Equation.expressions

```text
expressions() -> tuple[Expression, ...]
```

Return every expression/condition for structural validation.

**Returns**


- **`tuple[Expression, ...]`**
  Every expression and branch condition requiring structural validation.

### ErrorSpec

Source: [model](../../src/tsema/model.py).

Regression error specification: no AR filter at order=0, conditional AR
otherwise.

**Parameters**


- **`order`** (int, optional)
  Nonnegative autoregressive error order. Zero applies no AR-error filter.
  Default is 0.

- **`max_iterations`** (int, optional)
  Maximum accepted outer iterations; exhaustion does not count as
  convergence. Default is 200.

- **`atol`** (float, optional)
  Nonnegative absolute acceptance tolerance, in the units of the compared
  values. Default is 1e-10.

- **`rtol`** (float, optional)
  Nonnegative relative acceptance tolerance, applied to the documented
  comparison scale. Default is 1e-08.

- **`stationarity_margin`** (float, optional)
  Required excess of every AR polynomial root modulus over one. Default
  is 1e-06.

- **`instrument_policy`** (str, optional)
  IV-AR moment policy: "filtered" filters instruments; "levels" retains
  their levels after conditioning rows. Default is 'filtered'.

- **`convergence`** (str, optional)
  AR stopping rule: "joint" checks coefficient and AR updates; "ar"
  checks AR updates only. Default is 'joint'.

- **`ar_atol`** (float | None, optional)
  Absolute AR-update tolerance. None inherits `atol`. Default is None.

- **`ar_rtol`** (float | None, optional)
  Relative AR-update tolerance. None inherits `rtol`. Default is None.

**Notes**

max_iterations, atol and rtol control coefficient/error convergence;
stationarity_margin bounds admissible AR roots. This declares the fitting
policy; ErrorState separately stores disturbances used in simulation.

convergence='joint' requires both beta and AR changes to meet the tolerance
(default). 'ar' checks consecutive estimated AR vectors only, starting at
the second update; regression coefficients need not have stabilized.
A component passes when abs(new-old) <= atol + rtol * max(1, abs(old)).
ar_atol/ar_rtol override the AR tolerances; None inherits atol/rtol.
Zero relative tolerance permits an absolute-only stopping rule.

instrument_policy controls IV estimation with AR errors: filtered applies
the AR filter to instruments; levels only removes conditioning rows.
Nondefault levels requires a positive order and an IV estimation context.
The policies impose different moment conditions, not a numerical fallback.

### LinearRestriction

Source: [model](../../src/tsema/model.py).

One explicit row of a parameter equality, sum(coefficients*p)=equals.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`coefficients`** (Mapping[str, float])
  Parameter-to-weight mapping for one equality row.

- **`equals`** (float)
  Finite right-hand side of the coefficient equality.

### ModelSpec

Source: [model](../../src/tsema/model.py).

Validated immutable model registry, independent of data and frontends.

**Parameters**


- **`variables`** (tuple[Variable, ...])
  Ordered endogenous and exogenous variable declarations with unique
  names.

- **`equations`** (tuple[Equation, ...])
  One Equation declaration per endogenous output, in declaration order.

- **`parameters`** (tuple[Parameter, ...], optional)
  Ordered scalar parameter declarations, with optional calibrated values
  and bounds.

- **`restrictions`** (tuple[LinearRestriction, ...], optional)
  Declared coefficient equalities or matrix/vector `(R, r)` defining
  `R @ beta = r`. Default is ().

- **`regressions`** (tuple[RegressionSpec, ...], optional)
  Regression declarations selecting estimated coefficients, instruments,
  errors and samples. Default is ().

- **`path_constraints`** (tuple[PathConstraint, ...], optional)
  Feasibility conditions carried by the model for explicit policy
  analysis. Default is ().

- **`name`** (str, optional)
  Unique case-sensitive identifier. Default is 'model'.

- **`limits`** (ExpressionLimits, optional)
  Finite parsing and expression-expansion budgets. Default is
  ExpressionLimits().

- **`default_estimate`** (tuple, optional)
  Ordered pairs of equation name and coefficient tuple. These declare
  missing parameters and select equations and coefficients for fitting.
  Mutually exclusive with regressions. Default is empty.

#### ModelSpec.endogenous

```text
endogenous (property)
```

Return all endogenous names without evaluating branch conditions.

#### ModelSpec.equation

```text
equation(output: str) -> Equation
```

Look up the equation defining an endogenous variable.

**Parameters**


- **`output`** (str)
  Endogenous variable whose equation or response is requested.

**Returns**


- **`Equation`**
  Equation with the requested endogenous output.

#### ModelSpec.restriction_system

```text
restriction_system() -> RestrictionSystem
```

Expose all equality rows and reject numerically inconsistent targets.

**Returns**


- **`RestrictionSystem`**
  Coefficient equality matrix, targets and numerical rank diagnostics.

### Parameter

Source: [model](../../src/tsema/model.py).

A scalar parameter, optionally calibrated and bounded.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`value`** (float | None, optional)
  Calibrated scalar, or None when estimation or an explicit parameter
  mapping must supply it. Default is None.

- **`bounds`** (tuple[float, float] | None, optional)
  Inclusive lower and upper bounds for this scalar parameter. Default is None.

### PathConstraint

Source: [model](../../src/tsema/model.py).

A real residual or boolean predicate over trajectories or controls.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`expression`** (Expression)
  Immutable mathematical expression. Parse text with `parse_expression`
  first.

- **`relation`** (str, optional)
  Constraint relation: "le", "eq" or boolean "predicate". Default is
  'le'.

- **`scale`** (float, optional)
  Positive coordinate scale used in numerical acceptance or constraint
  checks. Default is 1.0.

- **`aggregation`** (str, optional)
  Evaluate "each" period, a "sum", a "mean" or the "terminal" value.
  Predicates allow each/terminal only. Default is 'each'.

- **`scope`** (str, optional)
  Constraint inputs: "trajectory" or "controls". Default is
  'trajectory'.

### RegressionSpec

Source: [model](../../src/tsema/model.py).

An OLS/2SLS regression specification, linear in the estimated coefficients.

**Parameters**


- **`equation`** (str)
  Endogenous output identifying the regression equation.

- **`estimate`** (tuple[str, ...])
  Names of the coefficients estimated in this equation.

- **`method`** (str, optional)
  Estimator: "ols" or "iv". IV requires explicit instrument expressions.
  Default is 'ols'.

- **`instruments`** (tuple[Expression, ...], optional)
  Instrument expressions for IV regression, evaluated on observed data. OLS
  does not accept instruments. Default is ().

- **`restrictions`** (tuple[str, ...], optional)
  Names of coefficient equalities imposed in this regression. Default is
  ().

- **`sample_start`** (str | None, optional)
  Inclusive first estimation period. None imposes no additional start
  restriction. Default is None.

- **`sample_end`** (str | None, optional)
  Inclusive last estimation period. None imposes no additional end
  restriction. Default is None.

- **`error`** (ErrorSpec, optional)
  Error estimation settings. Order zero applies no AR-error filter;
  positive order selects conditional AR errors. Default is ErrorSpec().

- **`conditional_sample`** (Expression | None, optional)
  Boolean expression selecting observed estimation periods. None uses all
  periods in the declared range. Default is None.

### RestrictionSystem

Source: [model](../../src/tsema/model.py).

Immutable equality matrix with rank/redundancy diagnostics.

**Attributes**


- **`parameters`** (tuple[str, ...])
  Parameter names in the column order of the equality matrix.

- **`rows`** (tuple[tuple[float, ...], ...])
  Equality coefficient rows, in the recorded parameter order.

- **`targets`** (tuple[float, ...])
  Right-hand sides of coefficient equalities, in row order.

- **`rank`** (int)
  Numerical rank at the effective relative tolerance.

#### RestrictionSystem.redundant_rows

```text
redundant_rows (property)
```

Count constraints that do not increase numerical rank.

### Variable

Source: [model](../../src/tsema/model.py).

A real-valued endogenous or exogenous symbol with descriptive units.

**Parameters**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`role`** (str)
  Variable role: "endo" is solved; "exo" is supplied.

- **`unit`** (str | None, optional)
  Descriptive measurement unit; it does not automatically rescale
  observations. Default is None.

- **`scale`** (float, optional)
  Positive coordinate scale used in numerical acceptance or constraint
  checks. Default is 1.0.

- **`domain`** (tuple[float, float] | None, optional)
  Inclusive finite bounds on the variable level. None leaves the level
  unconstrained. Default is None.

## nonlinear_estimation

### NonlinearOptions

Source: [nonlinear_estimation](../../src/tsema/nonlinear_estimation.py).

Local least-squares method, stopping, rank and allocation settings.

**Parameters**


- **`method`** (str, optional)
  Least-squares algorithm: bounded "trf" or "dogbox", or unbounded "lm".
  Default is 'trf'.

- **`ftol`** (float, optional)
  Relative objective-change stopping tolerance. Default is 1e-10.

- **`xtol`** (float, optional)
  Relative parameter-step stopping tolerance. Default is 1e-10.

- **`gtol`** (float, optional)
  Gradient stopping tolerance for the nonlinear estimator. Default is
  1e-10.

- **`max_evaluations`** (int, optional)
  Maximum counted work events for the selected estimator or target
  algorithm. Default is 10000.

- **`derivative_rtol`** (float, optional)
  Relative finite-difference step for numerical derivatives. Default is
  1e-05.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

**Notes**

trf supports box bounds; lm is for unbounded problems. All prediction calls,
including numerical-Jacobian probes, count toward max_evaluations. Analytic
Jacobian callbacks can be supplied to the array service.

### fit_nonlinear

Source: [nonlinear_estimation](../../src/tsema/nonlinear_estimation.py).

```text
fit_nonlinear(model: ModelSpec, data: Mapping[str, Value], *, index: PeriodIndex, initial: Mapping[str, float], estimate: tuple[str, ...] | Mapping[str, tuple[str, ...]] | None=None, equations: tuple[str, ...] | None=None, options: NonlinearOptions=NonlinearOptions()) -> JointFit
```

Fit observed model equations jointly, allowing shared nonlinear parameters.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`initial`** (Mapping[str, float])
  Starting parameter values for nonlinear least squares. Supply exactly
  the selected coefficient names.

- **`estimate`** (tuple[str, ...] | Mapping[str, tuple[str, ...]] | None, optional)
  Parameter tuple for all selected equations, or a mapping from equations
  to parameter tuples. A mapping also selects equations and must list
  shared estimated names in every
  equation that uses them. A mapping excludes the equations argument.
  Omit both to use the model selection if present. Calibrate other
  parameters. Default is None.

- **`equations`** (tuple[str, ...] | None, optional)
  Endogenous equation names in residual order. None selects all equations
  unless estimate is a mapping. Default is None.

- **`options`** (NonlinearOptions, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is NonlinearOptions().

**Returns**


- **`JointFit`**
  Local nonlinear estimates, labelled covariance and diagnostics under
  the declared assumptions.

**Notes**

When neither a call nor the model selects coefficients, initial supplies
their names and all equations are used unless equations is provided. An estimate mapping selects both
coefficients and equations. Every selected period is used. Bounds come from Parameter;
coefficient equalities involving estimated parameters require explicit model
reparameterization. AR/IV declarations are not silently converted to NLS.

### fit_nonlinear_arrays

Source: [nonlinear_estimation](../../src/tsema/nonlinear_estimation.py).

```text
fit_nonlinear_arrays(response: ArrayLike, predict: Callable[[FloatArray], ArrayLike], initial: ArrayLike, *, names: tuple[str, ...] | None=None, bounds: tuple[ArrayLike, ArrayLike] | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, options: NonlinearOptions=NonlinearOptions()) -> JointFit
```

Minimize squared response-prediction errors with a full-rank local
Jacobian.

**Parameters**


- **`response`** (array_like)
  Observed response in equation units, one value per row.

- **`predict`** (Callable[[ndarray], array_like])
  Deterministic prediction callback receiving a parameter vector.

- **`initial`** (array_like)
  Initial coefficient vector, in predict/jacobian column order.

- **`names`** (tuple[str, ...] | None, optional)
  Ordered selected names; duplicates are rejected. Default is None.

- **`bounds`** (tuple[array_like, array_like] | None, optional)
  Lower and upper limits, in the same coordinate order as the estimated
  or controlled values. Default is None.

- **`jacobian`** (Callable[[ndarray], array_like] | None, optional)
  Derivative provider or derivative policy for the selected numerical
  operation. Default is None.

- **`options`** (NonlinearOptions, optional)
  Immutable estimator settings. None selects the corresponding default
  options. Default is NonlinearOptions().

**Returns**


- **`JointFit`**
  Local least-squares estimate and the full-rank local Jacobian
  diagnostics.

**Notes**

No intercept or missing-row removal is implicit. The covariance is a local
homoskedastic Gauss-Newton approximation; it is withheld at active bounds.
Prediction/Jacobian callbacks are explicitly supplied Python functions, not
executable model-file content. Convergence does not imply a global optimum.

## numerics

### TestStatistic

Source: [numerics](../../src/tsema/numerics.py).

A labelled test statistic with explicit reference distribution.

**Attributes**


- **`statistic`** (float)
  Computed test statistic.

- **`pvalue`** (float)
  Tail probability under the stated reference distribution; NaN when
  unavailable. Inspect reference for the test status.

- **`reference`** (str)
  Statistical reference distribution and interpretation.

- **`degrees`** (tuple[int, ...])
  Degrees of freedom of the stated reference distribution.

## operations

### coalesce_series

Source: [operations](../../src/tsema/operations.py).

```text
coalesce_series(series: Sequence[Series], *, join: str='outer') -> Series
```

Take the first available observation in declared series order.

**Parameters**


- **`series`** (Sequence[Series])
  Input series with explicit calendar and support.

- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'outer'.

**Returns**


- **`Series`**
  First finite observation at each period in the declared input order.

**Notes**

This differs from merge precedence, which preserves a selected missing
value. An all-missing point remains missing; metadata is not inherited.

### combine_series

Source: [operations](../../src/tsema/operations.py).

```text
combine_series(series: Sequence[Series], *, reduction: str, join: str='outer', missing: str='propagate', weights: Sequence[float] | None=None) -> Series
```

Combine n series with sum/mean/min/max on an explicit common support.

**Parameters**


- **`series`** (Sequence[Series])
  Input series with explicit calendar and support.

- **`reduction`** (str)
  Pointwise "sum", "mean", "min" or "max".

- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'outer'.

- **`missing`** (str, optional)
  Missing-value policy: "propagate" or "skip"; an all-missing reduction
  remains missing. Default is 'propagate'.

- **`weights`** (Sequence[float] | None, optional)
  One weight per input series: nonnegative for means, signed for sums. Weights
  are not accepted for min/max. Default is None.

**Returns**


- **`Series`**
  Combined observations on the requested common support.

**Notes**

Weighted means divide by the weights of available observations when
missing='skip'; an all-missing point remains missing. Mean weights must be
nonnegative, sum weights may be signed. Zero weights are inactive. Weights
are rejected for min/max. Derived metadata is not propagated. A compensated
running sum uses O(periods) workspace rather than a stacked data matrix.

### extend

Source: [operations](../../src/tsema/operations.py).

```text
extend(series: Series, start: object, end: object, *, method: str, window: int | None=None, degree: int | None=None, rate: float | None=None, value: float | None=None) -> Series
```

Extend support without changing any existing observation.

**Parameters**


- **`series`** (Series)
  Input series with explicit calendar and support.

- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

- **`method`** (str)
  Extrapolation: "missing", "constant", "value", "growth", "linear" or
  "polynomial".

- **`window`** (int | None, optional)
  Number of finite endpoint observations used for linear or polynomial
  extrapolation. Default is None.

- **`degree`** (int | None, optional)
  Polynomial extrapolation degree; requires a sufficiently large full-
  rank endpoint window. Default is None.

- **`rate`** (float | None, optional)
  Per-period fractional growth; 0.05 means five percent and values must
  exceed -1. Default is None.

- **`value`** (float | None, optional)
  Finite scalar value; None denotes an uncalibrated parameter where
  supported. Default is None.

**Returns**


- **`Series`**
  Series covering the requested support with existing observations
  preserved.

**Notes**

Linear/polynomial extrapolation fits an explicitly sized finite endpoint
window with NumPy least squares. Missing endpoints are not silently removed.

### merge

Source: [operations](../../src/tsema/operations.py).

```text
merge(left: Series, right: Series, *, overlap: str | Callable[[float, float], float]) -> Series
```

Merge supports using left/right precedence or an explicit combiner.

**Parameters**


- **`left`** (Series)
  First source series, whose observations win overlaps when overlap is left.

- **`right`** (Series)
  Second source series, whose observations win overlaps when overlap is right.

- **`overlap`** (str | Callable[[float, float], float])
  Overlap policy: "left", "right" or a callable combining two
  observations.

**Returns**


- **`Series`**
  Merged series using the explicit overlap policy.

**Notes**

Precedence applies to observations including missing ones; it is not an
implicit coalesce. A callable is applied only where both supports exist.

### resample

Source: [operations](../../src/tsema/operations.py).

```text
resample(series: Series, *, calendar: Calendar, reduction: str | None=None, interpolation: str | None=None, completeness: str='require', missing: str='propagate', flow_allocation: str | None=None, extrapolation: str='missing', coordinates: str='auto', evaluation: str | None=None, observed_at: Sequence[date] | None=None, stock_policy: str='endpoint') -> Series
```

Resample using explicit overlap, reduction or interpolation policies.

**Parameters**


- **`series`** (Series)
  Input series with explicit calendar and support.

- **`calendar`** (Calendar)
  Target calendar. The reduction or interpolation policy explicitly defines
  the frequency conversion.

- **`reduction`** (str | None, optional)
  Aggregation: "sum", "mean", "duration_mean", "first", "last" or
  "stock"; mutually exclusive with interpolation. Default is None.

- **`interpolation`** (str | None, optional)
  Disaggregation: "repeat", "linear_begin", "linear_midpoint" or
  "linear_end"; mutually exclusive with reduction. Default is None.

- **`completeness`** (str, optional)
  Incomplete-period policy: "require", "missing" or "partial". Default is
  'require'.

- **`missing`** (str, optional)
  Missing-value policy: "propagate" or "skip"; an all-missing reduction
  remains missing. Default is 'propagate'.

- **`flow_allocation`** (str | None, optional)
  Repeat allocation: "level" copies values; "duration" allocates flow by
  target duration. Default is None.

- **`extrapolation`** (str, optional)
  Interpolation outside known anchors: "missing" or explicit endpoint
  extension. Default is 'missing'.

- **`coordinates`** (str, optional)
  Resampling coordinates: "auto", "civil", "period" or "annual". Default
  is 'auto'.

- **`evaluation`** (str | None, optional)
  Target interpolation position: "begin", "midpoint" or "end". None uses
  the interpolation convention. Default is None.

- **`observed_at`** (Sequence[date] | None, optional)
  Actual civil stock observation dates, one within each corresponding
  source period. Default is None.

- **`stock_policy`** (str, optional)
  Select "endpoint" stock values or the "last_observed" finite value in
  each target period. Default is 'endpoint'.

**Returns**


- **`Series`**
  Series on the target calendar under the explicit aggregation or
  interpolation policy.

**Notes**

Reductions: sum, mean, duration_mean, first, last. Interpolation: repeat,
linear_begin, linear_midpoint, linear_end. Repeat requires an explicit level
or duration flow-allocation choice. Partial source flow cells require
duration allocation. Completeness is require, missing or partial.
Stock reductions use endpoint or last_observed selection independently of
the window-reduction missing policy; no observation is synthesized at an
unobserved endpoint.
Coordinates are civil-day (civil), uniform fixed-year (period), annual
padded year/period (annual), or auto-selected. Annual daily/weekly clocks
use annual or auto coordinates. Evaluation
chooses the target begin/midpoint/end independently of source anchors.
observed_at supplies actual stock observation dates for civil linear
interpolation; dates must lie in their corresponding source cells.

### splice

Source: [operations](../../src/tsema/operations.py).

```text
splice(left: Series, right: Series, *, anchor: object, method: str) -> Series
```

Use the left path through the anchor, then a continuity-adjusted right
path.

**Parameters**


- **`left`** (Series)
  Series supplying observations through the anchor, including the anchor.

- **`right`** (Series)
  Series supplying observations after the anchor, adjusted for continuity
  there.

- **`anchor`** (object)
  Period at which the two series are matched before splicing.

- **`method`** (str)
  Continuity adjustment: "additive" or "multiplicative".

**Returns**


- **`Series`**
  Series following the left path through the anchor and the adjusted
  right path afterward.

## optimization

### PolicyResult

Source: [optimization](../../src/tsema/optimization.py).

Best feasible sampled/local policy, never a global-optimality certificate.

**Attributes**


- **`values`** (ndarray)
  Best feasible candidate values in the requested control order.

- **`objective`** (float)
  Utility at the selected policy; negative infinity if no feasible candidate
  was found.

- **`success`** (bool)
  Whether all acceptance conditions for the requested operation were met.

- **`method`** (str)
  Policy search method used: sampled search or the selected local refinement.

- **`evaluations`** (int)
  Candidate/refinement evaluations, including candidates rejected by
  control-only feasibility checks before a model solve.

- **`failed_candidates`** (int)
  Number of policy candidates whose model solve failed.

- **`trajectory`** (SolveResult | None)
  Accepted solution for the selected feasible policy, or None if no candidate
  succeeded.

- **`warm_start`** (bool)
  Use the last successful root to initialize the next ordered scenario or
  realization. False keeps starts independent.

### TargetResult

Source: [optimization](../../src/tsema/optimization.py).

Achieved targets and control values; local minimum is not target
success.

**Attributes**


- **`values`** (ndarray)
  Solved control values in the requested control order.

- **`achieved`** (ndarray)
  Achieved output values in the requested output order.

- **`residuals`** (ndarray)
  Achieved minus desired target values, in output order and original output
  units.

- **`changes`** (ndarray)
  Control changes relative to their baseline values.

- **`success`** (bool)
  Whether all acceptance conditions for the requested operation were met.

- **`evaluations`** (int)
  Number of counted numerical work events.

- **`identification_rank`** (int)
  Numerical rank of the estimated or controlled free directions.

- **`trajectory`** (SolveResult)
  Accepted model solution at the reported control values.

### search_policy

Source: [optimization](../../src/tsema/optimization.py).

```text
search_policy(problem: PreparedProblem, *, controls: Sequence[Control], bounds: tuple[ArrayLike, ArrayLike], objective: Expression | Callable[[SolveResult, FloatArray], float], candidates: ArrayLike | None=None, samples: int=100, rng: np.random.Generator | None=None, aggregation: str='sum', constraints: Sequence[PathConstraint] | None=None, refine: bool=False, execution: str='auto', batch_size: int=64, memory_budget_bytes: int=256 * 1024 * 1024, constraint_atol: float=1e-10, constraint_rtol: float=1e-09, optimizer_ftol: float=1e-12, max_iterations: int=200, solver: SolverOptions=SolverOptions(), initial: Mapping[str, Value] | None=None, warm_start: bool=False) -> PolicyResult
```

Maximize utility over explicit or uniform candidates, optionally SLSQP-
refined.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`controls`** (Sequence[Control])
  Exogenous inputs or equation adjustments at specified periods,
  in control coordinate order.

- **`bounds`** (tuple[array_like, array_like])
  Finite lower and upper bounds for each control, in control order.

- **`objective`** (Expression | Callable[[SolveResult, ndarray], float])
  Utility expression or callable(result, control_values), aggregated
  over the declared horizon.

- **`candidates`** (array_like | None, optional)
  Explicit policy candidates, with shape (candidates, controls). None
  requests sampling. Default is None.

- **`samples`** (int, optional)
  Positive number of realizations to generate.

- **`rng`** (numpy.random.Generator | None, optional)
  Explicit NumPy Generator. Its state advances when draws are generated.
  Default is None.

- **`aggregation`** (str, optional)
  Combine period values with "sum", "mean" or "terminal"; constraints
  also support "each". Default is 'sum'.

- **`constraints`** (Sequence[PathConstraint] | None, optional)
  Path constraints to enforce. None uses the constraints declared by the
  model. Default is None.

- **`refine`** (bool, optional)
  Refine the best sampled feasible candidate with local SLSQP
  optimization. Default is False.

- **`execution`** (str, optional)
  Execution policy: "auto", "scalar" or "batch". Explicit batch mode
  requires structural eligibility. Default is 'auto'.

- **`batch_size`** (int, optional)
  Maximum number of columns or realizations processed in one numerical
  workspace. Default is 64.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.

- **`constraint_atol`** (float, optional)
  Absolute tolerance for path constraint feasibility, in constraint
  units. Default is 1e-10.

- **`constraint_rtol`** (float, optional)
  Relative tolerance applied to each declared path constraint scale.
  Default is 1e-09.

- **`optimizer_ftol`** (float, optional)
  Objective-change tolerance of the local inverse or policy optimizer.
  Default is 1e-12.

- **`max_iterations`** (int, optional)
  Maximum accepted outer iterations; exhaustion does not count as
  convergence. Default is 200.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`warm_start`** (bool, optional)
  Use the last successful root to initialize the next ordered scenario or
  realization. False keeps starts independent. Default is False.

**Returns**


- **`PolicyResult`**
  Best feasible sampled or locally refined candidate, with model-solve
  failures counted.

**Notes**

Constraints are evaluated in declared units and tolerances, both after
sampling and local refinement. All failed solves are counted explicitly.
Independent sampled candidates with infeasible control-only constraints
are rejected before solving. Warm starts and callable objectives preserve
the complete evaluation sequence. Local refinement retains the complete
objective and constraint evaluation at each trial point.
Python callables are trusted application code, unavailable to the DSL.
By default initial supplies the same independent guess for every candidate;
it never replaces observations. warm_start=True explicitly reuses the last
accepted solution in candidate order.
Failed solves leave that root unchanged. In multiple-equilibrium models,
this can change both root selection and the chosen policy; the default is
independent starts. Local refinement uses the best sampled root as a fixed
common initial guess when warm starts are selected; it never chains optimizer
probes. Callable objectives receive immutable coordinates.
Explicit initial guesses or warm starts select scalar execution; execution='batch' rejects
them instead of silently ignoring the requested initialization.

### target

Source: [optimization](../../src/tsema/optimization.py).

```text
target(problem: PreparedProblem, *, outputs: Sequence[Output], desired: ArrayLike, controls: Sequence[Control], bounds: tuple[ArrayLike, ArrayLike] | None=None, weights: ArrayLike | None=None, atol: float=1e-09, rtol: float=1e-08, max_evaluations: int=1000, solver: SolverOptions=SolverOptions(), failure: str='raise', method: str='auto', optimizer_ftol: float=1e-12, optimizer_xtol: float=1e-12, optimizer_gtol: float | None=1e-12, rank_rtol: float | None=None) -> TargetResult
```

Find policy control values that attain the targets within tolerance.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`outputs`** (Sequence[Output])
  Endogenous outputs identified by variable and period, in result-row order.

- **`desired`** (array_like)
  Target values in the same order as `outputs`.

- **`controls`** (Sequence[Control])
  Exogenous inputs or equation adjustments at specified periods,
  in control coordinate order.

- **`bounds`** (tuple[array_like, array_like] | None, optional)
  Lower and upper control bounds in control order. None leaves
  controls unbounded. Default is None.

- **`weights`** (array_like | None, optional)
  Strictly positive target weights in output order; None assigns equal
  weights. Default is None.

- **`atol`** (float, optional)
  Nonnegative absolute acceptance tolerance, in the units of the compared
  values. Default is 1e-09.

- **`rtol`** (float, optional)
  Nonnegative relative acceptance tolerance, applied to the documented
  comparison scale. Default is 1e-08.

- **`max_evaluations`** (int, optional)
  Maximum counted work events for the selected estimator or target
  algorithm. Default is 1000.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

- **`method`** (str, optional)
  Inverse method: "auto", nested "least_squares" or "simultaneous"
  equations/targets. Default is 'auto'.

- **`optimizer_ftol`** (float, optional)
  Objective-change tolerance of the local inverse or policy optimizer.
  Default is 1e-12.

- **`optimizer_xtol`** (float, optional)
  Step tolerance of the local inverse optimizer. Default is 1e-12.

- **`optimizer_gtol`** (float | None, optional)
  Gradient tolerance of the local optimizer. None disables that stopping
  rule where supported. Default is 1e-12.

- **`rank_rtol`** (float | None, optional)
  Relative singular-value threshold. None uses max(matrix.shape) times
  float64 machine epsilon. Default is None.

**Returns**


- **`TargetResult`**
  Achieved target values, controlled values, residuals and the
  corresponding accepted solution path.

**Raises**


- **`IdentificationError`**
  If the control response is underdetermined or rank deficient.

- **`ConvergenceError`**
  If the work budget is exhausted or a required model solve fails.

**Notes**

Overdetermined systems use local bounded least squares. Underdetermined or
rank-deficient problems are rejected, not silently regularized.

## pandas

### from_frame

Source: [pandas](../../src/tsema/pandas.py).

```text
from_frame(frame: Any, *, calendar: Calendar, missing: str='preserve', boundary: str='end') -> Dataset
```

Import a regular table with explicit calendar and boundary semantics.

**Parameters**


- **`frame`** (Any)
  Pandas DataFrame with unique named columns and a regular supported
  index.

- **`calendar`** (Calendar)
  Calendar that validates labels and defines period succession. No
  frequency conversion is inferred.

- **`missing`** (str, optional)
  Missing-value policy for this operation; see Notes for supported
  alternatives. Default is 'preserve'.

- **`boundary`** (str, optional)
  Civil-date boundary: "begin" or "end". Default is 'end'.

**Returns**


- **`Dataset`**
  Dataset restored using the explicit calendar and supported frame
  metadata.

### to_frame

Source: [pandas](../../src/tsema/pandas.py).

```text
to_frame(data: Dataset | ResultTable, *, index: str='period', boundary: str='end', include_calendar: bool=False) -> Any
```

Convert time-series datasets or tabular results to pandas DataFrames.

**Parameters**


- **`data`** (Dataset | ResultTable)
  Dataset aligned on the union of its series' periods, or a structured
  result table. Table Period cells become year/period or civil-date labels;
  metadata is copied to attrs['tsema_result']. Per-row calendar identifiers
  are retained separately in attrs['tsema_result_calendars'].

- **`index`** (str, optional)
  Dataset index: "period", "datetime" or "label". ResultTable retains its
  explicit columns and requires the default. Default is 'period'.

- **`boundary`** (str, optional)
  Dataset civil-date boundary: "begin" or "end". ResultTable requires the
  default. Default is 'end'.

- **`include_calendar`** (bool, optional)
  For ResultTable, append a '<column>_calendar' column for each Period
  column, so CSV reports distinguish annual, quarterly and other labels.
  Default is False, preserving the original table columns. Dataset uses its
  structural metadata instead and requires False.

**Returns**


- **`Any`**
  Dataset observations with lossless support metadata in attrs['tsema'],
  or result rows with interpretation and calendar metadata in attrs.

**Notes**

index='period' uses pandas periods when unambiguous, otherwise named labels.
index='datetime' requires civil boundaries; index='label' always uses labels.
These index options apply only to Dataset. For report CSV export use
to_frame(table, include_calendar=True).to_csv(path, index=False); DataFrame
attrs alone do not survive CSV. Report CSV is not native observation CSV.

## parameter_sensitivity

### ParameterSensitivity

Source: [parameter_sensitivity](../../src/tsema/parameter_sensitivity.py).

Output-by-parameter responses, nominal probe steps and effective solver
policy.

**Attributes**


- **`values`** (ndarray)
  Response matrix with shape (outputs, parameters), in the requested
  coordinate order.

- **`outputs`** (tuple[Output, ...])
  Endogenous outputs identified by variable and period, in result-row order.

- **`parameters`** (tuple[str, ...])
  Scalar parameter names in response-column order.

- **`steps`** (ndarray)
  Nominal parameter probe sizes in column order; zero when fully analytic
  derivatives need no probes.

- **`method`** (str)
  Response calculation used: implicit differentiation or central full-solve
  differences.

- **`solver`** (SolverOptions)
  Root-solver settings actually used for this calculation.

- **`response_method`** (str)
  Implicit response strategy: "forward" or fully analytic "adjoint".

- **`batch_size`** (int)
  Maximum number of columns or realizations processed in one numerical
  workspace.

**Notes**

steps is zero when both state and input derivatives are analytic and no
finite probes are needed. Otherwise it records the requested numerical probe
scale; slopes use actual representable offsets. response_method records the
forward/adjoint choice and batch_size the requested input-block ceiling.

### differentiate_parameters

Source: [parameter_sensitivity](../../src/tsema/parameter_sensitivity.py).

```text
differentiate_parameters(problem: PreparedProblem, *, parameters: str | Sequence[str], outputs: Sequence[Output], method: str='implicit', steps: ArrayLike | None=None, residual_atol: float=1e-13, residual_rtol: float=1e-13, max_evaluations: int=10000, solver: SolverOptions=SolverOptions(), response_method: str='forward', batch_size: int=32) -> ParameterSensitivity
```

Differentiate with respect to named scalar parameters at a regular root.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`parameters`** (str | Sequence[str])
  One scalar parameter name or an ordered sequence of names; independent probes
  must satisfy parameter equalities.

- **`outputs`** (Sequence[Output])
  Endogenous outputs identified by variable and period, in result-row order.

- **`method`** (str, optional)
  Response calculation: "implicit" or full-solve "central" finite
  differences. Default is 'implicit'.

- **`steps`** (array_like | None, optional)
  Positive nominal finite probe sizes in parameter order. None selects
  numerical steps; fully analytic implicit responses reject explicit
  steps.

- **`residual_atol`** (float, optional)
  Absolute tolerance on original equation residuals, in equation units.
  Default is 1e-13.

- **`residual_rtol`** (float, optional)
  Relative tolerance applied to each declared equation scale. Default is
  1e-13.

- **`max_evaluations`** (int, optional)
  Maximum counted work events for the selected estimator or target
  algorithm. Default is 10000.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`response_method`** (str, optional)
  Implicit response strategy: "forward" or fully analytic "adjoint".
  Default is 'forward'.

- **`batch_size`** (int, optional)
  Maximum number of columns or realizations processed in one numerical
  workspace. Default is 32.

**Returns**


- **`ParameterSensitivity`**
  Response matrix with rows in output order and columns in parameter
  order.

**Notes**

Each probe changes one parameter globally, holding inputs and AR histories
fixed. Coefficient equalities involving that coordinate require an explicit
reparameterization; they are never broken for a probe. Two-sided probes must
remain in declared bounds and the same regime. max_evaluations counts
linearization/probe work or complete solves, not scalar equation operations.
solver.input_derivatives selects numerical or analytic fixed-state partials,
including derivatives of polynomial-lag weights. Fully analytic implicit
responses need no steps; supplied steps then raise rather than be ignored.
Coefficient equalities require reparameterization for independent columns;
directional_response supports explicitly feasible joint directions instead.
response_method="forward" solves bounded input-column blocks; "adjoint" uses
transposed solves for selected outputs and requires fully analytic ordinary
implicit responses. Both reuse the accepted state factorization. batch_size
caps columns per block, reduced further when required by the memory budget.

## persistence.csv

### read_csv

Source: [persistence.csv](../../src/tsema/persistence/csv.py).

```text
read_csv(path: str | Path, *, columns: Mapping[str, str] | None=None, delimiter: str=',', decimal_separator: str='.', missing_values: Sequence[str]=('', 'NA'), gaps: str='error', max_bytes: int=64 * 1024 * 1024, max_periods: int=1000000) -> Dataset
```

Read a self-contained CSV dataset with independent series frequencies.

**Parameters**


- **`path`** (str | Path)
  UTF-8 input file. A UTF-8 byte-order mark is accepted.

- **`columns`** (Mapping[str, str] | None, optional)
  Output names mapped to source series names. None selects all series.

- **`delimiter`** (str, optional)
  Field separator. Default is ','.

- **`decimal_separator`** (str, optional)
  Decimal mark, '.' or ','. Default is '.'.

- **`missing_values`** (Sequence[str], optional)
  Missing observation tokens. Default is ('', 'NA').

- **`gaps`** (str, optional)
  'error' rejects missing periods; 'fill' inserts missing observations.
  Default is 'error'.

- **`max_bytes`** (int, optional)
  Maximum input size in bytes. Default is 64 MiB.

- **`max_periods`** (int, optional)
  Maximum total number of expanded observation cells. Default is 1000000.

**Returns**


- **`Dataset`**
  Series with their own calendars, origins, values and missing observations.

**Raises**


- **`ModelValidationError`**
  If the header, observations or period sequence is invalid.

- **`ResourceLimitError`**
  If a byte or expanded observation budget is exceeded.

**Notes**

Each series occupies three columns: year, frequency, series name. For example,
``year,Q,gdp,year,M,prices`` declares quarterly GDP and monthly prices. The
frequency header accepts the same codes and counts as Series; explicit
calendar identifiers distinguish Gregorian days, ISO weeks and custom fixed
calendars. Rows are independent across triplets. Blank trailing triplets pad
shorter series. ``year,period,EMPTY`` retains the origin of an empty series.
Arbitrary metadata is not serialized; model TOML stores descriptive metadata.

### write_csv

Source: [persistence.csv](../../src/tsema/persistence/csv.py).

```text
write_csv(data: Dataset, path: str | Path, *, overwrite: bool=False, delimiter: str=',', decimal_separator: str='.', missing: str='') -> Path
```

Write a self-contained CSV dataset without metadata sidecars.

**Parameters**


- **`data`** (Dataset)
  Named series; calendars, origins and lengths may differ.

- **`path`** (str | Path)
  Destination file.

- **`overwrite`** (bool, optional)
  Allow replacement of an existing file. Default is False.

- **`delimiter`** (str, optional)
  Field separator. Default is ','.

- **`decimal_separator`** (str, optional)
  Decimal mark, '.' or ','. Default is '.'.

- **`missing`** (str, optional)
  Nonnumeric token written for missing observations. Default is ''.
  Supply the same token through read_csv(missing_values=...) when reading.

**Returns**


- **`Path`**
  Written file path.

**Notes**

Each series has a year/frequency/value triplet. Shorter series receive blank
trailing triplets; no dates or observations are added to their support.
Empty series retain their origin through an EMPTY record. Metadata remains
in memory or in a model's TOML document, rather than in a separate data file.

## persistence.models

### load_model

Source: [persistence.models](../../src/tsema/persistence/models.py).

```text
load_model(path: str | Path, *, limits: ExpressionLimits | None=None, allow_external_paths: bool=False) -> Model
```

Load a TOML model with optional observations and solver configuration.

**Parameters**


- **`path`** (str | Path)
  Local input or output file path.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

- **`allow_external_paths`** (bool, optional)
  Allow referenced local files outside the TOML directory. The default
  restricts files to that directory. Default is False.

**Returns**


- **`Model`**
  Validated application model with data, metadata and solver settings.

**Raises**


- **`ModelSyntaxError`**
  If the TOML or equation syntax is invalid.

- **`ModelValidationError`**
  If fields, declarations, data or referenced paths violate the model
  contract.

**Notes**

Equation and CSV references resolve relative to the TOML directory under
the caller's path and byte limits. Equations declare endogenous outputs;
inputs require declarations. Estimated coefficients can be declared by estimate. Missing observations create an
empty dataset and omitted solver settings use SolverOptions defaults.
Parameters without values may be estimated or supplied when computing.
Loading never fits or solves the model.

### save_model

Source: [persistence.models](../../src/tsema/persistence/models.py).

```text
save_model(model: Model, path: str | Path, *, layout: str='inline', overwrite: bool=False, csv_layout: str='grouped') -> Path
```

Save model declarations, observations and settings as TOML.

**Parameters**


- **`model`** (Model)
  Application model containing declarations, observations and solver
  settings.

- **`path`** (str | Path)
  Local input or output file path.

- **`layout`** (str, optional)
  Model layout: "inline" stores one TOML file; "split" writes TOML,
  equations and CSV. Default is 'inline'.

- **`overwrite`** (bool, optional)
  Permit replacing existing output files. False protects existing files.
  Default is False.

- **`csv_layout`** (str, optional)
  Split CSV layout: "grouped" in one dataset or "individual". Default is
  'grouped'.

**Returns**


- **`Path`**
  Path to the saved TOML model document.

**Notes**

For split files, csv_layout='grouped' writes one dataset CSV with independent
series triplets; 'individual' writes one table per series. Neither aligns,
fills or changes observations. Metadata stays in the model envelope.

## persistence.specification

### parse_model_spec

Source: [persistence.specification](../../src/tsema/persistence/specification.py).

```text
parse_model_spec(text: str, *, limits: ExpressionLimits | None=None, source: str='<model>', base_path: str | Path | None=None, allow_external_paths: bool=False) -> ModelSpec
```

Parse the mathematical specification from a TOML model document.

**Parameters**


- **`text`** (str)
  Declarative input text; no Python code is executed.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

- **`source`** (str, optional)
  Source label included in syntax and validation diagnostics. Default is
  '<model>'.

- **`base_path`** (str | Path | None, optional)
  Directory for referenced equation files. Required when equation_files
  is nonempty; no working directory is inferred. Default is None.

- **`allow_external_paths`** (bool, optional)
  Permit equation files outside base_path. Default is False.

**Returns**


- **`ModelSpec`**
  Validated model declarations, without attached observations or solver
  state.

**Notes**

Only declarative domain objects are returned. This function does not bind
data, estimate parameters or simulate the model. Equation outputs declare
endogenous variables. Declare inputs explicitly. Coefficients listed in
estimate need separate declarations only for calibrated values or bounds.
The same format is accepted by Model.from_file. Optional data and solver
declarations are validated but are not returned; external observational
files are not opened. Referenced equation files are necessary to build the
specification and require base_path. No observations are inferred or filled.

### read_model_spec

Source: [persistence.specification](../../src/tsema/persistence/specification.py).

```text
read_model_spec(path: str | Path, *, limits: ExpressionLimits | None=None, allow_external_paths: bool=False) -> ModelSpec
```

Read the mathematical specification and referenced equations from TOML.

**Parameters**


- **`path`** (str | Path)
  Local input or output file path.

- **`limits`** (ExpressionLimits | None, optional)
  Finite expression and document budgets. None uses the standard
  ExpressionLimits. Default is None.

- **`allow_external_paths`** (bool, optional)
  Permit equation files outside the TOML directory. Default is False.

**Returns**


- **`ModelSpec`**
  Validated model declarations, without attached observations or solver
  state.

**Notes**

Use Model.from_file for observations, metadata and solver settings as well.
This reader resolves equation files relative to the TOML directory but does
not open external observational files. Both APIs accept the same fields.

## reporting

### CoefficientSummary

Source: [reporting](../../src/tsema/reporting.py).

One labelled coefficient or AR estimate with optional uncertainty measures.

**Attributes**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`estimate`** (float)
  Point estimate in the original coefficient units.

- **`standard_error`** (float | None)
  Marginal standard error; None or NaN when unavailable.

- **`statistic`** (float | None)
  Coefficient test ratio; None or NaN when inference is unavailable.

- **`pvalue`** (float | None)
  Tail probability under the stated distribution; None or NaN when unavailable.

- **`lower`** (float | None)
  Lower marginal confidence bound; None or NaN when unavailable.

- **`upper`** (float | None)
  Upper marginal confidence bound; None or NaN when unavailable.

### EquationSummary

Source: [reporting](../../src/tsema/reporting.py).

Sample, estimation policy and uncertainty for one equation.

**Attributes**


- **`method`** (str)
  Estimator label reported by the fitted equation or joint system.

- **`instrument_policy`** (str | None)
  IV-AR moment policy: "filtered" filters instruments; "levels" retains
  their levels after conditioning rows.

- **`observations`** (int)
  Number of observations in the reported sample.

- **`effective_observations`** (int)
  Number of observations used after sample selection and AR conditioning.

- **`sample_start`** (Period | None)
  First period of the reported estimation sample, or None for an unavailable
  sample.

- **`sample_end`** (Period | None)
  Last period of the reported estimation sample, or None for an unavailable
  sample.

- **`conditioning_periods`** (tuple[Period, ...])
  Initial observations used to condition AR errors, excluded from the
  effective sample.

- **`exclusions`** (tuple[tuple[Period, str], ...])
  Periods omitted by explicit sample rules, paired with their reasons.

- **`coefficients`** (tuple[CoefficientSummary, ...])
  Labelled coefficient summaries, including available uncertainty measures.

- **`ar`** (tuple[CoefficientSummary, ...])
  Estimated autoregressive error coefficients, in lag order.

- **`iterations`** (int)
  Number of accepted numerical iterations.

- **`inference`** (InferenceResult | None)
  Labelled inference result used for coefficient uncertainty, or None when
  unavailable.

- **`diagnostics`** (Mapping[str, float | str])
  Labelled fit or solve diagnostics, including the applicable numerical
  and statistical conventions.

- **`convergence`** (Mapping[str, float | int | str])
  Effective estimator settings and convergence diagnostics; AR settings
  for equation-by-equation regressions.

- **`warnings`** (tuple[str, ...])
  Diagnostic qualifications to interpretation or numerical accuracy.

#### EquationSummary.inference_method

```text
inference_method (property)
```

Return the method of the attached inference result.

#### EquationSummary.distribution

```text
distribution (property)
```

Return the reference distribution without duplicating inference metadata.

### FitSummary

Source: [reporting](../../src/tsema/reporting.py).

A structured report; str(report) is a dependency-free text presentation.

**Attributes**


- **`equations`** (Mapping[str, EquationSummary])
  Equation names mapped to their sample, coefficient and diagnostic summaries.

### summarize_fit

Source: [reporting](../../src/tsema/reporting.py).

```text
summarize_fit(result: LinearFit | FitResult | JointFit, *, inference: InferenceResult | Mapping[str, InferenceResult] | None=None, centered: bool | None=None) -> FitSummary
```

Describe fitted results without refitting, guessing samples or causal
validity.

**Parameters**


- **`result`** (LinearFit | FitResult | JointFit)
  Fitted regression or system result; point estimates are not changed by
  this operation.

- **`inference`** (InferenceResult | Mapping[str, InferenceResult] | None, optional)
  Inference result, or an equation-to-inference mapping for grouped fits.
  None uses the fitted conditional covariance. Default is None.

- **`centered`** (bool | None, optional)
  Whether R-squared uses deviations from the response mean. None omits
  R-squared when supported. Default is None.

**Returns**


- **`FitSummary`**
  Structured coefficient and equation summaries suitable for printing or
  programmatic inspection.

**Notes**

An inference mapping may cover selected equations; others use conditional
inference and are labelled accordingly. R-squared is included only when
centered is explicitly True/False. Conditions and sample exclusions remain
available as structured fields, not just rendered prose.

## sampling

### ShockDraws

Source: [sampling](../../src/tsema/sampling.py).

Immutable samples-by-periods-by-channels values and generation settings.

**Attributes**


- **`values`** (ndarray)
  Immutable shock array with shape (samples, periods, channels).

- **`method`** (str)
  Recorded draw design: "random", "antithetic" or "sobol".

- **`distribution`** (str)
  Recorded standard shock distribution, "normal" or "uniform".

- **`scramble`** (bool)
  Scramble a Sobol design using the explicit generator.

- **`endpoint`** (str)
  Inverse-CDF endpoint policy: "raise" or "clip".

- **`rng_state_sha256`** (str)
  Digest of the generator state used to identify the random input.

### sample_shocks

Source: [sampling](../../src/tsema/sampling.py).

```text
sample_shocks(samples: int, *, periods: int=1, channels: int=1, rng: np.random.Generator, method: str='random', distribution: str='normal', scramble: bool=True, endpoint: str='raise', memory_budget_bytes: int=256 * 1024 ** 2) -> ShockDraws
```

Generate standard shock coordinates with an explicit random generator.

**Parameters**


- **`samples`** (int)
  Positive number of realizations to generate.

- **`periods`** (int, optional)
  Positive number of periods per realization. Default is 1.

- **`channels`** (int, optional)
  Number of jointly generated shock coordinates per period. Default is 1.

- **`rng`** (numpy.random.Generator)
  Explicit NumPy Generator. Its state advances when draws are generated.

- **`method`** (str, optional)
  Draw design: "random", "antithetic" or "sobol". Default is 'random'.

- **`distribution`** (str, optional)
  Standard shock distribution: "normal" or "uniform". Default is
  'normal'.

- **`scramble`** (bool, optional)
  Scramble a Sobol design using the explicit generator. Default is True.

- **`endpoint`** (str, optional)
  Inverse-CDF endpoint policy: "raise" or "clip". Default is 'raise'.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

**Returns**


- **`ShockDraws`**
  Immutable draws with shape (samples, periods, channels) and recorded
  generation settings.

**Notes**

Antithetic samples must be even; their second half complements the first.
Sobol samples must be a power of two, with dimension periods*channels.
Normal inverse-CDF endpoints raise unless endpoint='clip' explicitly requests
clipping to [eps/2,1-eps/2]. QMC/paired draws do not imply iid Monte Carlo
standard errors. For dependence, transform values explicitly before passing
them to run_experiment(draws=...). The generator advances, including scrambling.

## sensitivity

### SensitivityResult

Source: [sensitivity](../../src/tsema/sensitivity.py).

Labelled output-by-control sensitivities and the method used.

**Attributes**


- **`values`** (ndarray)
  Response matrix with shape (outputs, controls), in the requested
  coordinate order.

- **`outputs`** (tuple[Output, ...])
  Endogenous outputs identified by variable and period, in result-row order.

- **`controls`** (tuple[Control, ...])
  Exogenous inputs or equation adjustments at specified periods,
  in control coordinate order.

- **`steps`** (ndarray)
  Nominal full-solve perturbations for central responses; zero for
  implicit responses.

- **`method`** (str)
  Response calculation used: implicit differentiation or central full-solve
  differences.

- **`solver`** (SolverOptions)
  Root-solver settings actually used for this calculation.

- **`response_method`** (str)
  Implicit response strategy: "forward" or fully analytic "adjoint".

- **`batch_size`** (int)
  Maximum number of columns or realizations processed in one numerical
  workspace.

**Notes**

steps records nominal full-solve perturbations for method='central'; it is zero for
implicit responses, which use the accepted state linearization instead.
solver records the actual root-accuracy and derivative policies used.
response_method records forward or adjoint linear responses. batch_size is
the requested maximum number of input columns per workspace; memory limits
may reduce it. Arrays are immutable snapshots. No ordinary derivative is asserted across
a detected regime boundary.

### differentiate

Source: [sensitivity](../../src/tsema/sensitivity.py).

```text
differentiate(problem: PreparedProblem, *, outputs: Sequence[Output], controls: Sequence[Control], steps: ArrayLike | None=None, method: str='implicit', allow_one_sided: bool=False, residual_atol: float=1e-13, residual_rtol: float=1e-13, max_evaluations: int=10000, solver: SolverOptions=SolverOptions(), response_method: str='forward', batch_size: int=32) -> SensitivityResult
```

Compute output responses to labelled changes in model controls.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`outputs`** (Sequence[Output])
  Endogenous outputs identified by variable and period, in result-row order.

- **`controls`** (Sequence[Control])
  Exogenous values or equation adjustments at specified periods,
  in response-column order.

- **`steps`** (array_like | None, optional)
  Positive nominal finite probe sizes in control order. None selects
  numerical steps; fully analytic implicit responses reject explicit
  steps.

- **`method`** (str, optional)
  Response calculation: "implicit" or full-solve "central" finite
  differences. Default is 'implicit'.

- **`allow_one_sided`** (bool, optional)
  Permit a one-sided numerical probe satisfying the acceptance criteria when a central probe is
  unavailable. Default is False.

- **`residual_atol`** (float, optional)
  Absolute tolerance on original equation residuals, in equation units.
  Default is 1e-13.

- **`residual_rtol`** (float, optional)
  Relative tolerance applied to each declared equation scale. Default is
  1e-13.

- **`max_evaluations`** (int, optional)
  Maximum counted work events for the selected estimator or target
  algorithm. Default is 10000.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`response_method`** (str, optional)
  Implicit response strategy: "forward" or fully analytic "adjoint".
  Default is 'forward'.

- **`batch_size`** (int, optional)
  Maximum number of columns or realizations processed in one numerical
  workspace. Default is 32.

**Returns**


- **`SensitivityResult`**
  Response matrix with rows in output order and columns in control
  order.

**Notes**

`method="implicit"` reuses a state factorization for `F_z*S = -F_u`. Explicit
steps require `method="central"`, which solves complete perturbed systems.
allow_one_sided=False rejects detected regime crossings as ordinary
derivatives. residual_atol/rtol tighten the root acceptance used for this
calculation. max_evaluations counts linearization work after the baseline
in implicit mode, or complete solves including the baseline in central
mode; it does not count individual scalar equation calls.
solver.input_derivatives selects fixed-state numerical or analytic input
partials. With analytic state and input derivatives, regularity is checked
at the point; no finite-step extrapolation across nearby regimes is needed.
response_method="forward" solves input columns in memory-bounded blocks.
"adjoint" solves transposed equations for the selected outputs and requires
fully analytic ordinary implicit responses. batch_size caps input columns
per block; it is not a sample count. Central slopes use actual representable
positive/negative offsets, even when rounding makes them unequal.

## series

### BooleanSeries

Source: [series](../../src/tsema/series.py).

Immutable indexed booleans with explicit unknown values.

**Parameters**


- **`values`** (Sequence[bool | None])
  Boolean observations; None denotes an unknown value.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

#### BooleanSeries constructor

```text
__init__(values: Sequence[bool | None], *, index: PeriodIndex) -> None
```

### Series

Source: [series](../../src/tsema/series.py).

A float64 series with an immutable index, values and scalar metadata.

**Parameters**


- **`values`** (array-like)
  One-dimensional real observations. NaN represents missing data.

- **`start`** (tuple of int, optional)
  First observation's (year, period), with one-based periods. Required
  with freq; the number of observations determines the support length.

- **`freq`** (int or str, optional)
  Positive annual period count or Y/S/Q/M/W/D code. Daily/weekly use
  366/53 slots; 24/36 use civil half-month/ten-day partitions.

- **`index`** (PeriodIndex, optional)
  Advanced explicit calendar, origin and matching length. Mutually
  exclusive with start and freq, including for Gregorian/ISO calendars.

- **`metadata`** (mapping, optional)
  Descriptive scalar fields, without implicit scaling.

**Notes**

Observations are stored on immutable bytes, rather than a writable array
whose write flag could be re-enabled. Empty series are supported.

#### Series constructor

```text
__init__(values: ArrayLike, *, start: tuple[int, int] | None=None, freq: int | str | None=None, index: PeriodIndex | None=None, metadata: Mapping[str, Scalar] | None=None) -> None
```

#### Series.empty

```text
empty(*, calendar: Calendar, origin: object) -> Series
```

Construct empty support with an explicit valid origin.

**Parameters**


- **`calendar`** (Calendar)
  Calendar that validates labels and defines period succession. No
  frequency conversion is inferred.

- **`origin`** (object)
  Valid first period retained by an empty support.

**Returns**


- **`Series`**
  Empty series retaining the explicit calendar and origin.

#### Series.values

```text
values (property)
```

Return observations backed by an immutable buffer.

#### Series.calendar

```text
calendar (property)
```

Return the index calendar.

#### Series.start

```text
start (property)
```

Return the first label, retaining the origin for an empty series.

#### Series.end

```text
end (property)
```

Return the last label, or None when the series is empty.

#### Series.freq

```text
freq (property)
```

Return periods per year, or None for actual Gregorian/ISO calendars.

The calendar retains the full time semantics; equal counts alone do
not establish compatible calendars.

#### Series.period_at

```text
period_at(position: int) -> Period
```

Return the period at a Python position.

**Parameters**


- **`position`** (int)
  Zero-based array position.

**Returns**


- **`Period`**
  Calendar-qualified period at the requested zero-based position.

#### Series.at

```text
at(period: object) -> float
```

Read one explicit calendar period.

**Parameters**


- **`period`** (object)
  Explicit calendar period to read or evaluate.

**Returns**


- **`float`**
  Value at the exact requested calendar period.

#### Series.between

```text
between(start: object, end: object) -> Series
```

Select the intersection with an inclusive period range.

**Parameters**


- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

**Returns**


- **`Series`**
  Series restricted to the intersection with the inclusive requested
  interval.

#### Series.project

```text
project(start: object, end: object) -> Series
```

Project to an exact inclusive range, filling outside support with NaN.

**Parameters**


- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

**Returns**


- **`Series`**
  Series on the exact requested interval, with NaN outside the original
  support.

#### Series.replace_periods

```text
replace_periods(start: object, end: object, *, values: ArrayLike, extend: bool=False) -> Series
```

Replace an inclusive range atomically, with explicit extension opt-in.

**Parameters**


- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

- **`values`** (array_like)
  Observed values in period order; numeric series use float64 and NaN for
  missing observations.

- **`extend`** (bool, optional)
  Allow the replacement range to enlarge the series support. Default is
  False.

**Returns**


- **`Series`**
  New series with the requested inclusive period range replaced.

#### Series.replace_positions

```text
replace_positions(indices: Sequence[int], values: ArrayLike) -> Series
```

Replace unique validated Python positions without changing support.

**Parameters**


- **`indices`** (Sequence[int])
  Zero-based positions to replace; repeated positions are invalid.

- **`values`** (array_like)
  Observed values in period order; numeric series use float64 and NaN for
  missing observations.

**Returns**


- **`Series`**
  New series with the requested array positions replaced.

#### Series.shift_values

```text
shift_values(periods: int) -> Series
```

Delay values for positive shifts, changing support rather than data.

**Parameters**


- **`periods`** (int)
  Integer delay. Positive values move observations to later period
  labels.

**Returns**


- **`Series`**
  Series with shifted period labels and unchanged observation values.

#### Series.difference

```text
difference(periods: int=1, order: int=1) -> Series
```

Compute repeated lag differences on the complete shared support.

**Parameters**


- **`periods`** (int, optional)
  Positive lag between the observations being differenced. Default is 1.

- **`order`** (int, optional)
  Positive number of successive differences to apply. Default is 1.

**Returns**


- **`Series`**
  Repeated differences on the support with all required lags available.

#### Series.growth

```text
growth(periods: int=1, kind: str='percent', annualize: bool=False) -> Series
```

Compute log or percent growth with explicit real-domain checks.

**Parameters**


- **`periods`** (int, optional)
  Positive integer lag between observations. Default is one.

- **`kind`** (str, optional)
  Growth definition: "percent" or "log". Default is 'percent'.

- **`annualize`** (bool, optional)
  Express percent growth at an annual rate using the series frequency.
  Default is False.

**Returns**


- **`Series`**
  Log or percent changes on the support with all required lags available.

**Raises**


- **`DomainError`**
  If observed values violate the selected real growth-rate domain.

#### Series.log

```text
log() -> Series
```

Take the real logarithm of positive observations; preserve missing.

**Returns**


- **`Series`**
  Natural logarithms with NaN observations preserved.

**Raises**


- **`DomainError`**
  If a nonmissing observation is not positive.

#### Series.exp

```text
exp() -> Series
```

Exponentiate observations, rejecting overflow.

**Returns**


- **`Series`**
  Exponentiated observations with NaN observations preserved.

#### Series.sqrt

```text
sqrt() -> Series
```

Take square roots on nonnegative observations.

**Returns**


- **`Series`**
  Square roots with NaN observations preserved.

**Raises**


- **`DomainError`**
  If a nonmissing observation is negative.

#### Series.rolling

```text
rolling(offsets: Sequence[int] | None=None, *, window: int | None=None, reduction: str, missing: str='propagate', cancellation_rtol: float=1e-12, method: str='auto') -> Series
```

Calculate a moving sum or mean over a trailing or custom window.

**Parameters**


- **`offsets`** (Sequence[int] | None, optional)
  Nonempty sequence of distinct integer offsets relative to the result
  period. Use offsets for centered, forward or nonconsecutive windows,
  such as (-8, -4, 0) for the same quarter over three years. Default is None.

- **`window`** (int | None, optional)
  Positive number of consecutive periods ending at the current period.
  For example, window=3 is equivalent to offsets=(-2, -1, 0).
  Default is None. Supply exactly one of window and offsets.

- **`reduction`** (str)
  Window reduction: "sum" or "mean".

- **`missing`** (str, optional)
  Missing-value policy: "propagate" or "skip"; an all-missing reduction
  remains missing. Default is 'propagate'.

- **`cancellation_rtol`** (float, optional)
  Relative roundoff threshold used to recompute uncertain rolling sums.
  Default is 1e-12.

- **`method`** (str, optional)
  Rolling algorithm: "auto", "direct" or "prefix". All preserve complete-
  window support and missing-value policy. Default is 'auto'.

**Returns**


- **`Series`**
  Window-reduced series on complete-window support.

**Notes**

Insufficient support returns an empty series. Missing observations do
not extend the support; skip still leaves an all-missing window missing.
method selects auto, direct convolution or screened prefix sums for
consecutive periods. Auto uses prefix for widths >=1024. Nonconsecutive
offsets require auto. cancellation_rtol controls accurate re-summation
of windows affected by floating-point cancellation.

#### Series.cumulative

```text
cumulative(*, reduction: str, reset: str | None=None, missing: str='propagate') -> Series
```

Accumulate, optionally resetting at civil or fixed calendar boundaries.

**Parameters**


- **`reduction`** (str)
  Cumulative reduction: "sum" or "product".

- **`reset`** (str | None, optional)
  Reset at "year" or "month" boundaries where supported, or None for one
  recurrence over the support. Default is None.

- **`missing`** (str, optional)
  Missing-value policy: "propagate" or "skip"; an all-missing reduction
  remains missing. Default is 'propagate'.

**Returns**


- **`Series`**
  Cumulative values on the original support under the requested
  reset/missing policy.

#### Series.trim

```text
trim() -> Series
```

Remove only leading/trailing missing observations.

**Returns**


- **`Series`**
  Series without leading or trailing missing observations.

#### Series.rebase

```text
rebase(start: object, end: object, *, statistic: str='mean', level: float=100) -> Series
```

Rebase to a complete finite mean or one declared base observation.

**Parameters**


- **`start`** (object)
  Inclusive first period label.

- **`end`** (object)
  Inclusive final period label.

- **`statistic`** (str, optional)
  Base statistic: "mean" over the interval or "single" for one base
  observation. Default is "mean".

- **`level`** (float, optional)
  Value assigned to the base interval, normally 100. Default is 100.

**Returns**


- **`Series`**
  Series in base-index units on the original support.

#### Series.inspect

```text
inspect() -> dict[str, object]
```

Report support and finite-data magnitude without display side effects.

**Returns**


- **`dict[str, object]`**
  Support, metadata and finite-value magnitude information without
  printing.

### align

Source: [series](../../src/tsema/series.py).

```text
align(left: Series, right: Series, *, join: str='inner') -> tuple[Series, Series]
```

Align two series on an explicitly selected compatible support.

**Parameters**


- **`left`** (Series)
  First operand; its role and support follow the selected operation.

- **`right`** (Series)
  Second operand; its role and support follow the selected operation.

- **`join`** (str, optional)
  Common support: "inner", "outer", "left" or "right". Default is
  'inner'.

**Returns**


- **`tuple[Series, Series]`**
  Inputs projected onto the requested common support, without frequency
  conversion.

## simulation

### ErrorState

Source: [simulation](../../src/tsema/simulation.py).

AR disturbance history with an explicit positive root safety margin.

**Parameters**


- **`coefficients`** (tuple[float, ...])
  AR coefficients ordered by lags one through p; their polynomial must be
  stationary.

- **`disturbances`** (Series)
  Observed structural error history in equation units, distinct from
  future innovations.

- **`stationarity_margin`** (float, optional)
  Required excess of every AR polynomial root modulus over one. Default
  is 1e-06.

#### ErrorState.at

```text
at(period: object) -> float
```

Read a required disturbance, rejecting missing history before solving.

**Parameters**


- **`period`** (object)
  Explicit calendar period to read or evaluate.

**Returns**


- **`float`**
  Value at the exact requested calendar period.

#### ErrorState.from_observations

```text
from_observations(model: ModelSpec, data: Mapping[str, Value], *, output: str, index: PeriodIndex, coefficients: tuple[float, ...], parameters: Mapping[str, float] | None=None, adjustments: Mapping[str, Value] | None=None, stationarity_margin: float=1e-06) -> ErrorState
```

Compute structural disturbances from explicitly observed historical paths.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`output`** (str)
  Endogenous variable whose equation or response is requested.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`coefficients`** (tuple[float, ...])
  AR coefficients ordered by lags one through p.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`stationarity_margin`** (float, optional)
  Required excess of every AR polynomial root modulus over one. Default
  is 1e-06.

**Returns**


- **`ErrorState`**
  Stationary AR state with structural disturbances computed from the
  supplied observed path.

**Notes**

This conditions a forecast on newer observations without refitting
coefficients or treating innovations as structural disturbances.
Returns psi(y)-f-a using the same preparation/residual services as
simulation. Supplied adjustment paths must cover the requested history;
missing values are not filled. Omitting an output's adjustment means
zero for that output. The root margin uses the same units as ErrorSpec.

### PreparedProblem

Source: [simulation](../../src/tsema/simulation.py).

Immutable problem definition; all numerical workspaces are run-local.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`parameters`** (Mapping[str, float])
  Scalar parameter values keyed by declared name.

- **`mode`** (str, optional)
  Simulation information mode: "dynamic", "static" or "forecast". Default
  is 'dynamic'.

- **`adjustments`** (Mapping[str, Value], optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment.

- **`exogenized`** (Mapping[str, Series], optional)
  Imposed endogenous paths. Partial paths fix only the periods they
  cover.

- **`error_state`** (Mapping[str, ErrorState], optional)
  Structural AR error histories keyed by endogenous output. Omitted
  histories imply zero disturbances.

- **`innovations`** (Mapping[str, Value], optional)
  Future innovations in the AR error recurrence, in equation units.

- **`error_policy`** (str, optional)
  Use "propagate" for conditioned AR disturbances or "observed" for
  observed errors. Default is 'propagate'.

### SolveResult

Source: [simulation](../../src/tsema/simulation.py).

Labelled path and numerical diagnostics, never a silently accepted failure.

**Attributes**


- **`trajectory`** (Dataset)
  Endogenous paths keyed by variable name, evaluated on the prepared horizon.

- **`residuals`** (ndarray)
  Original equation residuals or structural regression residuals on the
  reported support.

- **`regimes`** (tuple[int, ...])
  Active equation-branch indices in period-major equation order.

- **`success`** (bool)
  Whether all acceptance conditions for the requested operation were met.

- **`iterations`** (int)
  Number of accepted numerical iterations.

- **`message`** (str)
  Human-readable numerical outcome or failure reason.

- **`history`** (tuple[float, ...])
  Explicit preceding observations or recorded iteration values, as
  described in Notes.

- **`diagnostics`** (Mapping[str, int])
  Labelled fit or solve diagnostics, including the applicable numerical
  and statistical conventions.

- **`solver`** (SolverOptions)
  Root-solver settings actually used for this calculation.

- **`parameters`** (Mapping[str, float])
  Effective scalar parameter values used for this solution.

- **`mode`** (str)
  Simulation information mode: "dynamic", "static" or "forecast".

### SolverOptions

Source: [simulation](../../src/tsema/simulation.py).

Convergence and allocation policy in declared equation/variable units.

**Parameters**


- **`method`** (str, optional)
  Root method: "newton", "gauss_seidel" or "trust_region" (dogleg).
  Default is 'newton'.

- **`linear_solver`** (str, optional)
  Linear backend: "auto", "dense" or "sparse". Default is 'auto'.

- **`residual_atol`** (float, optional)
  Absolute tolerance on original equation residuals, in equation units.
  Default is 1e-09.

- **`residual_rtol`** (float, optional)
  Relative tolerance applied to each declared equation scale. Default is
  1e-08.

- **`step_atol`** (float, optional)
  Absolute solution-step tolerance in variable units. Default is 1e-10.

- **`step_rtol`** (float, optional)
  Relative solution-step tolerance against max(variable scale, absolute
  state). Default is 1e-08.

- **`max_iterations`** (int, optional)
  Maximum accepted outer iterations; exhaustion does not count as
  convergence. Default is 500.

- **`relaxation`** (float, optional)
  Gauss-Seidel update weight; one takes the full sequential update.
  Default is 1.0.

- **`equation_scales`** (Mapping[str, float], optional)
  Positive residual scales keyed by output. Unspecified equations use
  scale one.

- **`variable_scales`** (Mapping[str, float], optional)
  Positive state scales keyed by variable; omitted entries use
  Variable.scale.

- **`memory_budget_bytes`** (int, optional)
  Budget for planned numerical buffers in bytes; not a hard cap on
  process RSS or sparse factor fill-in. Default is 256 * 1024 * 1024.

- **`trust_radius`** (float, optional)
  Initial trust radius in variable-scale units. Default is 1.0.

- **`trust_radius_max`** (float, optional)
  Maximum permitted trust radius. Default is 1000.0.

- **`trust_acceptance`** (float, optional)
  Minimum actual-to-predicted decrease ratio for a trust-region trial.
  Default is 0.1.

- **`trust_max_trials`** (int, optional)
  Maximum rejected trust-region trials per outer iteration. Default is
  26.

- **`jacobian`** (str, optional)
  State derivative policy: "finite_difference", "analytic" or "hybrid".
  Default is 'finite_difference'.

- **`derivative_boundary_atol`** (float, optional)
  Absolute exclusion margin around elementary-function and switching
  boundaries; zero checks exact boundaries. Default is 0.0.

- **`input_derivatives`** (str, optional)
  Fixed-state input partials: "finite_difference" or "analytic". Default
  is 'finite_difference'.

- **`sparse_ordering`** (str, optional)
  Sparse LU column ordering: "colamd", "natural", "minimum_degree_ata" or
  "minimum_degree_at_plus_a". Default is 'colamd'.

**Notes**

Nonlinear methods are newton, gauss_seidel and trust_region (dogleg).
Trust radii use variable-scale units; trust_max_trials bounds rejected
trials per iteration. All methods retain original-residual acceptance.
Linear backends are auto,
dense and sparse; auto chooses a small dense system only within its buffer
budget. The memory budget covers solver storage rather than process RSS.

jacobian selects finite_difference (default), analytic chain rules, or
hybrid root steps with numerical differences on nonsmooth rows only.
Analytic linearizations require ordinary derivatives even when root steps
use hybrid. derivative_boundary_atol is an absolute exclusion margin in
elementary-argument/comparison units; zero detects exact boundaries.
It neither regularizes a kink nor changes residual acceptance tolerances.
sparse_ordering chooses colamd (default), natural, minimum_degree_ata, or
minimum_degree_at_plus_a column orderings for sparse LU. These reorder the
same equations; they do not impose numerical symmetry or regularization.
input_derivatives selects finite_difference (default) or analytic fixed-state
partials for controls and parameters in implicit response/target services.
Ordinary analytic linearizations require interior unconstrained states;
fixed/fallback identity rows do not impose an ordinary-response boundary.

### evaluate_residuals

Source: [simulation](../../src/tsema/simulation.py).

```text
evaluate_residuals(problem: PreparedProblem, trajectory: Mapping[str, Value], *, outputs: str | Sequence[str] | None=None) -> Dataset
```

Return equation residuals for supplied observations without solving.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`trajectory`** (Mapping[str, Value])
  Endogenous paths keyed by variable name, evaluated on the prepared horizon.

- **`outputs`** (str | Sequence[str] | None, optional)
  Endogenous equation names to evaluate; None selects all equations. Default
  is None.

**Returns**


- **`Dataset`**
  Original equation residuals in equation units on the prepared horizon.

**Notes**

outputs selects endogenous equations by name; None selects all. The result
is a Dataset on problem.index in equation/observation-transform units,
after the problem's existing adjustments and AR-error policy are applied.
Only the forward observation map is needed; an undefined inverse update
does not invalidate a finite equation residual.
Use tracking_adjustments to construct the additional adjustments required
to reproduce a supplied path, including its explicit fixed-value policy.

### prepare

Source: [simulation](../../src/tsema/simulation.py).

```text
prepare(model: ModelSpec, data: Mapping[str, Value], *, index: PeriodIndex, parameters: Mapping[str, float] | None=None, mode: str='dynamic', adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, error_policy: str='propagate') -> PreparedProblem
```

Bind explicit data and horizon without attaching state to the model.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`mode`** (str, optional)
  Information mode: "dynamic" uses solved in-horizon lags; "static" uses
  observed lags; "forecast" propagates conditioned disturbances. Default
  is 'dynamic'.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths. Partial paths fix only the periods they
  cover. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Structural AR error histories keyed by endogenous output. Omitted
  histories imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Future innovations in the AR error recurrence, in equation units.
  Default is None.

- **`error_policy`** (str, optional)
  Use "propagate" for conditioned AR disturbances or "observed" for
  observed errors. Default is 'propagate'.

**Returns**


- **`PreparedProblem`**
  Immutable problem ready for an explicit solve; no equations have been
  solved.

**Notes**

Fixed paths may cover selected periods only; outside their support the
original defining equation remains active. Outside-horizon lag/lead values always come
from supplied data. Future observed endogenous values are initial guesses.
mode chooses observed or solved endogenous lags; error_policy independently
chooses propagated or observed AR disturbances. Parameters and error states
must be supplied explicitly when not calibrated in the declaration.

### solve

Source: [simulation](../../src/tsema/simulation.py).

```text
solve(problem: PreparedProblem, *, solver: SolverOptions=SolverOptions(), initial: Mapping[str, Value] | None=None, failure: str='raise') -> SolveResult
```

Solve by Newton/backtracking, relaxed Gauss-Seidel or dogleg trust region.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`solver`** (SolverOptions, optional)
  Root-solver settings, including residual tolerances and derivative policy.
  Default is SolverOptions().

- **`initial`** (Mapping[str, Value] | None, optional)
  Explicit initial numerical values. They do not replace observed history
  or calibrated parameters. Default is None.

- **`failure`** (str, optional)
  Failure policy: "raise" or "return". Returned failures remain marked
  unsuccessful. Default is 'raise'.

**Returns**


- **`SolveResult`**
  Accepted solution path, convergence status, active regimes and numerical
  diagnostics.

**Raises**


- **`ConvergenceError`**
  If root acceptance fails with failure="raise".

- **`DomainError`**
  If required equations or trial inputs have no valid real evaluation.

**Notes**

Leads are simultaneous unknowns with explicit outside-horizon boundary data.
Acceptance checks full residuals, scaled steps and stable unperturbed regimes.
Sparse Newton stores only structural entries, with no variable dropping.
Residuals and derivative probes share bounded array evaluation on longer
horizons. Sequential updates and small horizons use the scalar evaluator.
Structural plans are immutable; numerical caches belong to this solve.
Numerical Jacobian probes reuse only subexpressions independent of every
perturbed variable. State-dependent cached values are discarded after each
Jacobian assembly; observation caches remain local to the solve.
solver.jacobian selects numerical, analytic or explicit hybrid state
derivatives. Hybrid fallback work is counted in diagnostics under
nonsmooth_jacobian_rows; no ordinary derivative is asserted at a switch.
Newton and trust region require the original residual's real domain;
Gauss-Seidel also requires a defined inverse observation-map update.

### tracking_adjustments

Source: [simulation](../../src/tsema/simulation.py).

```text
tracking_adjustments(problem: PreparedProblem, trajectory: Mapping[str, Value], *, outputs: str | Sequence[str] | None=None, fixed: str='raise') -> Dataset
```

Additional equation-unit adjustments for an explicit supplied path.

**Parameters**


- **`problem`** (PreparedProblem)
  Prepared model, observations, parameter values and explicit solution
  horizon.

- **`trajectory`** (Mapping[str, Value])
  Endogenous paths keyed by variable name, evaluated on the prepared horizon.

- **`outputs`** (str | Sequence[str] | None, optional)
  Endogenous equation names to evaluate; None selects all equations. Default
  is None.

- **`fixed`** (str, optional)
  Tracking policy for fixed/fallback coordinates: "raise" or "zero". Zero
  requires the supplied path to satisfy the fixed value. Default is
  'raise'.

**Returns**


- **`Dataset`**
  Additional equation-unit terms required to reproduce the supplied path.

**Notes**

fixed='zero' permits fixed/fallback observations only when the path already
satisfies their imposed value. A zero adjustment cannot override a fixed
coordinate. The default rejects equations whose endogenous values may be imposed or supplied by fallback.

## tables

### ResultTable

Source: [tables](../../src/tsema/tables.py).

Labelled result rows for inspection and optional pandas export.

**Attributes**


- **`columns`** (tuple[str, ...])
  Unique ordered column names.

- **`rows`** (tuple[tuple[object, ...], ...])
  Records in column order. Period cells retain their calendar labels.

- **`metadata`** (Mapping[str, str | int | float])
  Interpretation, provenance and replication counts.

**Notes**

to_frame(table) uses the existing optional pandas adapter. Its DataFrame can
be exported with frame.to_csv(path, index=False); this is a result report,
distinct from the native observation format read by read_csv().

### compare_scenarios

Source: [tables](../../src/tsema/tables.py).

```text
compare_scenarios(baseline: SolveResult | Dataset, scenarios: Mapping[str, SolveResult | Dataset], *, variables: str | Sequence[str] | None=None) -> ResultTable
```

Compare scenario paths on exactly the baseline's labelled periods.

**Parameters**


- **`baseline`** (SolveResult | Dataset)
  Accepted baseline solution or dataset.

- **`scenarios`** (Mapping[str, SolveResult | Dataset])
  Named accepted scenario solutions or datasets, in display order.

- **`variables`** (str | Sequence[str] | None, optional)
  A single baseline name or an ordered sequence. None selects all;
  duplicates and non-string elements are rejected.

**Returns**


- **`ResultTable`**
  Columns period, variable, scenario, value, baseline and difference.

**Notes**

Compared series must have identical indices. Missing values remain missing;
horizons are never silently intersected. Differences are in the series' units,
not percentages or causal effects inferred from the scenario names.

## time

### Calendar

Source: [time](../../src/tsema/time.py).

An explicit annual-slot, civil-date or ISO-week calendar.

**Parameters**


- **`kind`** (str)
  Calendar kind set by a named constructor; use fixed, daily, weekly,
  Gregorian or ISO constructors.

- **`periods_per_year`** (int | None, optional)
  Positive fixed annual count, or None for a calendar with a variable
  annual count. Default is None.

**Notes**

daily() and weekly() use (year, period) labels with 366 and 53 slots per
year. gregorian_day() and iso_week() instead use actual civil/ISO periods.
A non-leap annual slot 366 has no civil date, but remains a valid label.
Fixed partitions dividing twelve have civil month boundaries; other fixed
partitions are abstract. All calendars use years 1 through 9999.

#### Calendar.fixed

```text
fixed(periods_per_year: int) -> Calendar
```

Partition each year into a positive fixed number of periods.

**Parameters**


- **`periods_per_year`** (int)
  Positive integer number of periods in every year.

**Returns**


- **`Calendar`**
  Fixed annual-partition calendar with the requested period count.

#### Calendar.from_frequency

```text
from_frequency(freq: int | str) -> Calendar
```

Resolve annual frequency counts or Y/S/Q/M/W/D codes.

**Parameters**


- **`freq`** (int | str)
  Positive annual frequency count or case-insensitive Y/S/Q/M/W/D code.
  Annual daily/weekly counts are 366/53.

**Returns**


- **`Calendar`**
  Calendar corresponding to the explicit annual frequency count or code.

**Notes**

Codes are case-insensitive. Daily and weekly frequencies use 366/53
annual slots; 24/36 use civil half-month/ten-day partitions. Other
positive integer counts use fixed annual partitions. Actual Gregorian
days and ISO weeks require their explicit calendar constructors.

#### Calendar.month_partition

```text
month_partition(parts_per_month: int) -> Calendar
```

Use 1-15/rest or 1-10/11-20/rest civil-day partitions of each month.

**Parameters**


- **`parts_per_month`** (int)
  Civil month partition count: two half-months or three ten-day groups.

**Returns**


- **`Calendar`**
  Civil month calendar with the requested within-month partitions.

#### Calendar.daily

```text
daily() -> Calendar
```

Use explicit (year, period) labels and exactly 366 slots each year.

**Returns**


- **`Calendar`**
  Annual day calendar with exactly 366 slots in every year.

#### Calendar.weekly

```text
weekly() -> Calendar
```

Use 53 annual seven-day slots, with the last civil span truncated.

**Returns**


- **`Calendar`**
  Annual week calendar with 53 slots in every year.

#### Calendar.gregorian_day

```text
gregorian_day() -> Calendar
```

Use consecutive actual civil dates without leap-year padding.

**Returns**


- **`Calendar`**
  Calendar using actual consecutive Gregorian dates.

#### Calendar.iso_week

```text
iso_week() -> Calendar
```

Use Monday-based ISO weeks with their actual ISO year labels.

**Returns**


- **`Calendar`**
  Calendar using actual ISO year/week pairs.

#### Calendar.id

```text
id (property)
```

Return the stable calendar identifier used in interchange.

#### Calendar.period

```text
period(label: object) -> Period
```

Validate a label or matching Period and construct a typed value.

**Parameters**


- **`label`** (object)
  Calendar-qualified year/period label or supported civil label.
  Annual partitions accept both displayed text such as "(2026, 1)"
  and encoded text such as "2026-P01".

**Returns**


- **`Period`**
  Validated period associated with this calendar.

#### Calendar.ordinal

```text
ordinal(label: object) -> int
```

Map a valid period to a zero-based calendar-specific coordinate.

**Parameters**


- **`label`** (object)
  Calendar-qualified year/period label or supported civil label.

**Returns**


- **`int`**
  Zero-based coordinate within this calendar.

#### Calendar.from_ordinal

```text
from_ordinal(ordinal: int) -> Period
```

Invert an ordinal, rejecting excursions beyond the calendar domain.

**Parameters**


- **`ordinal`** (int)
  Calendar-specific integer coordinate; ordinals are not interchangeable
  across calendars.

**Returns**


- **`Period`**
  Period corresponding to the requested calendar-specific ordinal.

#### Calendar.containing

```text
containing(day: date) -> Period
```

Return the civil period containing a date, when boundaries exist.

**Parameters**


- **`day`** (date)
  Civil date to locate in the calendar.

**Returns**


- **`Period`**
  Civil period containing the supplied date.

#### Calendar.bounds

```text
bounds(label: object) -> tuple[date, date]
```

Return inclusive civil boundaries, without approximating abstracts.

**Parameters**


- **`label`** (object)
  Calendar-qualified year/period label or supported civil label.

**Returns**


- **`tuple[date, date]`**
  Inclusive first and last civil dates of the requested period.

### Period

Source: [time](../../src/tsema/time.py).

An immutable calendar-qualified period label.

**Parameters**


- **`calendar`** (Calendar)
  Calendar that validates labels and defines period succession. No
  frequency conversion is inferred.

- **`label`** (Label)
  Calendar-qualified year/period label or supported civil label.

#### Period.ordinal

```text
ordinal (property)
```

Return this period's coordinate within its own calendar.

#### Period.shift

```text
shift(steps: int) -> Period
```

Move by actual calendar periods, including across civil-year ends.

**Parameters**


- **`steps`** (int)
  Integer number of calendar periods to move; negative values move backward.

**Returns**


- **`Period`**
  Period displaced by the requested number of actual calendar periods.

### PeriodIndex

Source: [time](../../src/tsema/time.py).

A contiguous regular index; empty indices retain their valid origin.

**Parameters**


- **`calendar`** (Calendar)
  Calendar that validates labels and defines period succession. No
  frequency conversion is inferred.

- **`start`** (object)
  Inclusive first period label.

- **`length`** (int)
  Number of observations or lag positions; an index may have length zero.

#### PeriodIndex.first

```text
first (property)
```

Return the origin, even for an empty index.

#### PeriodIndex.last

```text
last (property)
```

Return the last period, or None for an empty support.

#### PeriodIndex.at

```text
at(position: int) -> Period
```

Resolve a Python position, including a negative position.

**Parameters**


- **`position`** (int)
  Zero-based array position.

**Returns**


- **`Period`**
  Value at the exact requested calendar period.

#### PeriodIndex.position

```text
position(period: object) -> int
```

Resolve a calendar-qualified label within the current support.

**Parameters**


- **`period`** (object)
  Explicit calendar period to read or evaluate.

**Returns**


- **`int`**
  Zero-based position of the requested period within the current support.

## transforms

### ObservationTransform

Source: [transforms](../../src/tsema/transforms.py).

A dependent-variable transformation with an explicit inverse and required history.

**Parameters**


- **`kind`** (str, optional)
  Response map: "identity", "log", "exp", "difference", "percent_change"
  or "log_difference". Default is 'identity'.

- **`periods`** (int, optional)
  Positive lag for a temporal transform; point transforms require one.
  Default is 1.

**Notes**

Disturbances and adjustments are additive in the transformed response units.
Temporal maps use a strictly positive lag; point maps have no history.

#### ObservationTransform.temporal

```text
temporal (property)
```

Whether the map depends on a previous observation.

#### ObservationTransform.offsets

```text
offsets (property)
```

Required historical offsets in the original variable units.

#### ObservationTransform.apply

```text
apply(value: float, *, previous: float | None=None, inverse: bool=False) -> float
```

Map to/from equation units; reject missing or undefined real inputs.

**Parameters**


- **`value`** (float)
  Finite scalar value; None denotes an uncalibrated parameter where
  supported.

- **`previous`** (float | None, optional)
  Required preceding level for a temporal observation transform. Default
  is None.

- **`inverse`** (bool, optional)
  Map from equation units back to variable levels when True. Default is
  False.

**Returns**


- **`float`**
  Value mapped to equation units, or back to levels when inverse is True.

#### ObservationTransform.observations

```text
observations(values: ArrayLike, *, history: ArrayLike | None=None) -> NDArray[np.float64]
```

Transform an observed response vector, with explicit preceding levels.

**Parameters**


- **`values`** (array_like)
  Observed values in period order; numeric series use float64 and NaN for
  missing observations.

- **`history`** (array_like | None, optional)
  Observed variable levels immediately preceding the response, required
  by temporal transforms.

**Returns**


- **`NDArray[np.float64]`**
  Transformed observations with explicit temporal history applied.

## validation

### InputCheck

Source: [validation](../../src/tsema/validation.py).

Observation coverage report, not proof of solvability or expression
validity.

**Attributes**


- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`mode`** (str)
  Simulation information mode: "dynamic", "static" or "forecast".

- **`checked`** (int)
  Number of structural input requirements inspected.

- **`issues`** (tuple[InputIssue, ...])
  Labelled structural coverage issues found before numerical evaluation.

**Notes**

ready excludes unconditional issues; complete also excludes potential branch
requirements. All branches are inspected without evaluating/pruning a regime.
Supplied AR histories are checked before the horizon. Nonlinear expression
domains and observed-error recursion remain checked by prepare/solve. The report never fills data or stops a solve implicitly.

#### InputCheck.ready

```text
ready (property)
```

Whether unconditional structural coverage has no reported issue.

#### InputCheck.complete

```text
complete (property)
```

Whether all structural requirements, including branches, are covered.

### InputIssue

Source: [validation](../../src/tsema/validation.py).

Missing/invalid input with source context; conditional marks possible use.

**Attributes**


- **`name`** (str)
  Unique case-sensitive identifier.

- **`period`** (Period | None)
  Explicit calendar period to read or evaluate.

- **`source`** (str)
  Source label included in syntax and validation diagnostics.

- **`reason`** (str)
  Explanation of the missing or invalid input requirement.

- **`conditional`** (bool)
  Whether the requirement depends on an equation branch or fallback.

### check_inputs

Source: [validation](../../src/tsema/validation.py).

```text
check_inputs(model: ModelSpec, data: Mapping[str, Value], *, index: PeriodIndex, mode: str='dynamic', parameters: Mapping[str, float] | None=None, adjustments: Mapping[str, Value] | None=None, exogenized: Mapping[str, Series] | None=None, error_state: Mapping[str, ErrorState] | None=None, innovations: Mapping[str, Value] | None=None, max_checks: int=100000) -> InputCheck
```

Inspect labelled data/adjustment coverage without evaluating a candidate.

**Parameters**


- **`model`** (ModelSpec)
  Canonical model declarations, independent of observed data.

- **`data`** (Mapping[str, Value])
  Observed series or scalar inputs keyed by declared variable name.

- **`index`** (PeriodIndex)
  Explicit labelled time support. It determines both calendar and
  observation order.

- **`mode`** (str, optional)
  Simulation information mode: "dynamic", "static" or "forecast". Default
  is 'dynamic'.

- **`parameters`** (Mapping[str, float] | None, optional)
  Scalar parameter values keyed by declared name. Values override calibrated
  model values; other calibrated values are retained. Default is None.

- **`adjustments`** (Mapping[str, Value] | None, optional)
  Additive deterministic terms in equation units, keyed by output.
  Omitted outputs have zero adjustment. Default is None.

- **`exogenized`** (Mapping[str, Series] | None, optional)
  Imposed endogenous paths. Covered dates replace their equation: check the
  imposed value instead of that equation's observation dependencies.
  Other equations and uncovered dates remain active. Default is None.

- **`error_state`** (Mapping[str, ErrorState] | None, optional)
  Propagated AR states keyed by equation; checks the required pre-horizon
  disturbances. Omitted states imply zero disturbances. Default is None.

- **`innovations`** (Mapping[str, Value] | None, optional)
  Explicit innovations checked on every horizon period. Default is None.

- **`max_checks`** (int, optional)
  Maximum number of structural requirements to inspect. Default is
  100000.

**Returns**


- **`InputCheck`**
  Structural coverage issues and separate unconditional/complete
  readiness flags.

**Notes**

Missing initial guesses are not missing observations. Branch/fallback
requirements are labelled conditional; ready=True is not solver success.
A missing adjustment is reported as adjustment, not as an observed variable.
Unknown parameter/equation names, invalid supplied scalar representations and
incompatible calendars raise the same structural errors as preparation,
including mappings unused by an imposed equation. No solver is invoked.
