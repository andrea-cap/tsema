"""Read bounded TOML declarations into ModelSpec objects.

Use these functions for the mathematical specification alone, or Model.from_file
for an application model that also includes observations and solver settings.
Expressions use the shared econometric grammar."""

from __future__ import annotations

from pathlib import Path

from ..expressions import ExpressionLimits
from ..model import ModelSpec
from .models import (
    _ModelInputs,
    _parse_model_document,
    _read_model_file,
    _reader_options,
)


def parse_model_spec(
    text: str,
    *,
    limits: ExpressionLimits | None = None,
    source: str = "<model>",
    base_path: str | Path | None = None,
    allow_external_paths: bool = False,
) -> ModelSpec:
    """Parse the mathematical specification from a TOML model document.

    Parameters
    ----------
    text : str
        Declarative input text; no Python code is executed.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.
    source : str, optional
        Source label included in syntax and validation diagnostics. Default is
        '<model>'.
    base_path : str | Path | None, optional
        Directory for referenced equation files. Required when equation_files
        is nonempty; no working directory is inferred. Default is None.
    allow_external_paths : bool, optional
        Permit equation files outside base_path. Default is False.

    Returns
    -------
    ModelSpec
        Validated model declarations, without attached observations or solver
        state.

    Notes
    -----
    Only declarative domain objects are returned. This function does not bind
    data, estimate parameters or simulate the model. Equation outputs declare
    endogenous variables. Declare inputs explicitly. Coefficients listed in
    estimate need separate declarations only for calibrated values or bounds.
    The same format is accepted by Model.from_file. Optional data and solver
    declarations are validated but are not returned; external observational
    files are not opened. Referenced equation files are necessary to build the
    specification and require base_path. No observations are inferred or filled.
    """
    cap = _reader_options(limits, allow_external_paths)
    inputs = _ModelInputs(
        Path(base_path).resolve() if base_path is not None else None,
        cap.document_bytes,
        allow_external_paths,
    )
    # The text itself belongs to the same cumulative budget as referenced equations.
    if isinstance(text, str):
        inputs.remaining -= len(text.encode("utf-8"))
    return _parse_model_document(text, inputs, cap, source, include_data=False).spec


def read_model_spec(
    path: str | Path,
    *,
    limits: ExpressionLimits | None = None,
    allow_external_paths: bool = False,
) -> ModelSpec:
    """Read the mathematical specification and referenced equations from TOML.

    Parameters
    ----------
    path : str | Path
        Local input or output file path.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.
    allow_external_paths : bool, optional
        Permit equation files outside the TOML directory. Default is False.

    Returns
    -------
    ModelSpec
        Validated model declarations, without attached observations or solver
        state.

    Notes
    -----
    Use Model.from_file for observations, metadata and solver settings as well.
    This reader resolves equation files relative to the TOML directory but does
    not open external observational files. Both APIs accept the same fields.
    """
    return _read_model_file(
        path,
        limits=limits,
        allow_external_paths=allow_external_paths,
        include_data=False,
    ).spec
