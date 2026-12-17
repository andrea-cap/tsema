# Concepts and Methods

These chapters explain the quantities TSEMA calculates, the assumptions needed
to interpret them, and the limits of its implementation. Numerical convergence,
statistical adequacy and causal validity are separate questions.

## Data and econometric foundations

- Find definitions of variable roles, disturbances, innovations and controls in
  [Econometric terminology](terminology.md).
- Check frequencies, calendar conventions and missing-data rules in
  [Time indices and data operations](time-and-data.md).
- Compare estimators, coefficient restrictions and diagnostic assumptions in
  [Estimation and regression diagnostics](estimation.md).
- Review conditional and joint covariance, HC0/HAC and coefficient resampling in
  [Parameter inference and bootstrap](parameter-inference.md).

## Simulation, uncertainty and numerical reliability

- Check equation units, imposed paths and forecast information sets in
  [Simulation, forecasting and evaluation](simulation-and-forecasting.md).
- Find solver acceptance criteria and derivative methods in
  [Numerical methods](numerical-methods.md).
- Review sampling designs, pointwise quantiles and policy feasibility in
  [Experiments, sampling and policy analysis](experiments.md).

## Design and limits

- [Model architecture](architecture.md) describes how model declarations,
  file formats and numerical services fit together.
- [Capabilities and limits](scope.md) summarizes the scope of each method.
- [Scientific references](references.md) lists papers, textbooks and technical documentation.

For worked procedures, see the [User Guide](../user-guide/README.md). For
signatures and defaults, see the [API Reference](../api-reference/README.md).
