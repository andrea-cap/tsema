"""Load and save application models as TOML, equation text and CSV.

Models can use one complete TOML document or a split file set. Loading resolves
relative paths and validates declarations and data; saving preserves semantics
and metadata without triggering estimation or simulation."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..application import Model
from ..dataset import Dataset
from ..equation_text import format_expression, parse_equations
from ..errors import ModelSyntaxError, ModelValidationError, ResourceLimitError
from ..expressions import ExpressionLimits
from ..model import Equation
from ..series import Series
from ..simulation import SolverOptions
from ..time import PeriodIndex
from ._calendar_codec import calendar_from_record, calendar_record
from ._documents import parse_toml, read_bytes, require_array, require_table
from ._model_codec import (
    dataclass_record,
    decode_metadata,
    metadata_record,
    spec_record,
    toml_text,
)
from ._model_spec import model_spec_from_mapping
from .csv import _validate_csv_options, csv_from_text, csv_text

_CORE = {
    "name",
    "variables",
    "parameters",
    "equations",
    "restrictions",
    "regressions",
    "estimate",
    "path_constraints",
}
_CSV_OPTIONS = {
    "delimiter",
    "decimal_separator",
    "missing_values",
    "gaps",
}


class _ModelInputs:
    """Read each confined local text once under a shared byte budget."""

    def __init__(self, root: Path | None, budget: int, allow_external: bool) -> None:
        self.root, self.remaining, self.allow_external = root, budget, allow_external
        self.cache: dict[Path, str] = {}

    def resolve(self, value: object) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError("file reference must be a nonempty local path")
        if self.root is None:
            raise ValueError(
                "equation_files require an explicit base_path when parsing text"
            )
        path = (self.root / value).resolve()
        if not self.allow_external and not path.is_relative_to(self.root):
            raise ValueError(f"referenced path escapes model directory: {value}")
        return path

    def read(self, path: Path) -> str:
        if path in self.cache:
            return self.cache[path]
        raw = read_bytes(
            path, self.remaining, description="cumulative model input byte budget"
        )
        self.remaining -= len(raw)
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ModelSyntaxError(f"{path}: input must be UTF-8") from exc
        self.cache[path] = text
        return text


def _load_data(
    document: object,
    inputs: _ModelInputs,
    limits: ExpressionLimits,
    source: str,
    *,
    read_external: bool = True,
) -> Dataset:
    try:
        record = require_table(
            document, set(), {"series", "metadata", "metadata_nulls"}
        )
    except (ValueError, TypeError) as exc:
        raise ModelValidationError(f"{source}:data: {exc}") from exc
    result = {}
    keys = set()
    groups: dict[tuple[Path, str], dict[str, Any]] = {}
    prepared = []
    for i, raw in enumerate(require_array(record.get("series", []))):
        try:
            item = require_table(
                raw,
                {"name"},
                {
                    "calendar",
                    "start",
                    "values",
                    "file",
                    "column",
                    "csv",
                    "length",
                    "metadata",
                    "metadata_nulls",
                },
            )
            name = item["name"]
            if not isinstance(name, str) or not name or name in keys:
                raise ValueError("data series names must be nonempty and unique")
            keys.add(name)
            calendar = (
                calendar_from_record(item["calendar"]) if "calendar" in item else None
            )
            if ("values" in item) == ("file" in item):
                raise ValueError("declare exactly one of values or file")
            key = None
            if "file" in item:
                reference = item["file"]
                if not isinstance(reference, str) or not reference:
                    raise ValueError("file reference must be a nonempty local path")
                path = inputs.resolve(reference) if read_external else Path(reference)
                options = require_table(item.get("csv", {}), set(), _CSV_OPTIONS)
                column = item.get("column", name)
                if not isinstance(column, str) or not column:
                    raise ValueError("CSV column must be nonempty text")
                _validate_csv_options(
                    max_periods=limits.expanded_nodes,
                    **options,
                )
                key = path, toml_text(dict(sorted(options.items())))
                group = groups.setdefault(key, {"options": options, "columns": {}})
                group["columns"][column] = column
            prepared.append((i, item, calendar, key))
        except (ValueError, TypeError, OSError, KeyError) as exc:
            raise ModelValidationError(f"{source}:data.series[{i}]: {exc}") from exc
    parsed: dict[tuple[Path, str], Dataset] = {}
    cells = 0
    for i, item, calendar, key in prepared:
        try:
            name = item["name"]
            if key is None:
                if (
                    calendar is None
                    or "start" not in item
                    or set(item) & {"csv", "column"}
                ):
                    raise ValueError(
                        "inline values require calendar and start and cannot have CSV options"
                    )
                values = require_array(item["values"])
                if any(type(v) not in (int, float) for v in values):
                    raise ValueError(
                        "inline observations must be numbers; nan represents missing"
                    )
                index = PeriodIndex(calendar, item["start"], len(values))
            else:
                if not read_external:
                    # Validate declared fields without opening observational resources.
                    from ..series import metadata_copy

                    metadata_copy(decode_metadata(item))
                    if "start" in item and calendar is not None:
                        calendar.period(item["start"])
                    if "length" in item and (
                        type(item["length"]) is not int or item["length"] < 0
                    ):
                        raise ValueError("length must be a nonnegative integer")
                    continue
                path, _ = key
                if key not in parsed:
                    group = groups[key]
                    parsed[key] = csv_from_text(
                        inputs.read(path),
                        columns=group["columns"],
                        max_periods=limits.expanded_nodes,
                        source=str(path),
                        **group["options"],
                    )
                column = item.get("column", name)
                loaded = parsed[key][column]
                if calendar is not None and calendar != loaded.calendar:
                    raise ValueError(
                        "declared calendar differs from CSV frequency header"
                    )
                calendar = loaded.calendar
                index, values = loaded.index, loaded.values.tolist()
                if "start" in item and calendar.period(item["start"]) != index.first:
                    raise ValueError("declared start differs from CSV origin")
            if "length" in item and (
                type(item["length"]) is not int or item["length"] != len(values)
            ):
                raise ValueError("declared length differs from observed values")
            cells += len(values)
            if cells > limits.expanded_nodes:
                raise ResourceLimitError("model data cell budget exceeded")
            result[name] = Series(values, index=index, metadata=decode_metadata(item))
        except (ValueError, TypeError, OSError, KeyError) as exc:
            error = (
                ResourceLimitError
                if isinstance(exc, ResourceLimitError)
                else ModelValidationError
            )
            raise error(f"{source}:data.series[{i}]: {exc}") from exc
    return Dataset(result, metadata=decode_metadata(record))


def load_model(
    path: str | Path,
    *,
    limits: ExpressionLimits | None = None,
    allow_external_paths: bool = False,
) -> Model:
    """Load a TOML model with optional observations and solver configuration.

    Parameters
    ----------
    path : str | Path
        Local input or output file path.
    limits : ExpressionLimits | None, optional
        Finite expression and document budgets. None uses the standard
        ExpressionLimits. Default is None.
    allow_external_paths : bool, optional
        Allow referenced local files outside the TOML directory. The default
        restricts files to that directory. Default is False.

    Returns
    -------
    Model
        Validated application model with data, metadata and solver settings.

    Raises
    ------
    ModelSyntaxError
        If the TOML or equation syntax is invalid.
    ModelValidationError
        If fields, declarations, data or referenced paths violate the model
        contract.

    Notes
    -----
    Equation and CSV references resolve relative to the TOML directory under
    the caller's path and byte limits. Equations declare endogenous outputs;
    inputs require declarations. Estimated coefficients can be declared by estimate. Missing observations create an
    empty dataset and omitted solver settings use SolverOptions defaults.
    Parameters without values may be estimated or supplied when computing.
    Loading never fits or solves the model.
    """
    return _read_model_file(
        path,
        limits=limits,
        allow_external_paths=allow_external_paths,
        include_data=True,
    )


def _read_model_file(
    path: str | Path,
    *,
    limits: ExpressionLimits | None = None,
    allow_external_paths: bool = False,
    include_data: bool,
) -> Model:
    """Resolve one TOML file and reuse the common model-document parser."""
    path = Path(path).resolve()
    cap = _reader_options(limits, allow_external_paths)
    if path.suffix.lower() != ".toml":
        raise ModelValidationError(f"{path}: expected a .toml model document")
    inputs = _ModelInputs(path.parent, cap.document_bytes, allow_external_paths)
    try:
        text = inputs.read(path)
    except (ModelSyntaxError, ResourceLimitError):
        raise
    except (ValueError, OSError) as exc:
        raise ModelValidationError(f"{path}: {exc}") from exc
    return _parse_model_document(
        text, inputs, cap, str(path), include_data=include_data
    )


def _reader_options(
    limits: ExpressionLimits | None, allow_external_paths: bool
) -> ExpressionLimits:
    """Validate common reader policies before opening any referenced file."""
    if type(allow_external_paths) is not bool:
        raise ModelValidationError("allow_external_paths must be boolean")
    if limits is not None and not isinstance(limits, ExpressionLimits):
        raise ModelValidationError("limits must be ExpressionLimits")
    return limits or ExpressionLimits()


def _parse_model_document(
    text: str,
    inputs: _ModelInputs,
    cap: ExpressionLimits,
    source: str,
    *,
    include_data: bool,
) -> Model:
    """Parse one model format, optionally leaving external observations unloaded."""
    try:
        doc = parse_toml(text, source=source, max_bytes=cap.document_bytes)
        require_table(
            doc,
            {"name"},
            (_CORE - {"name"})
            | {
                "metadata",
                "metadata_nulls",
                "solver",
                "data",
                "equation_files",
                "equation_order",
                "limits",
            },
        )
        configured = ExpressionLimits(
            **require_table(
                doc.get("limits", {}), set(), {f.name for f in fields(ExpressionLimits)}
            )
        )
        effective = ExpressionLimits(
            **{
                f.name: min(getattr(cap, f.name), getattr(configured, f.name))
                for f in fields(ExpressionLimits)
            }
        )
        consumed = cap.document_bytes - inputs.remaining
        inputs.remaining = effective.document_bytes - consumed
        if inputs.remaining < 0:
            raise ResourceLimitError("model document exceeds configured byte budget")
        core = {k: v for k, v in doc.items() if k in _CORE}
        core["equations"] = []
        extra: list[Equation] = []
        order = []
        for i, item in enumerate(require_array(doc.get("equations", []))):
            if isinstance(item, str):
                group = parse_equations(
                    item, limits=effective, source=f"{source}:equations[{i}]"
                )
                if len(group) != 1:
                    raise ValueError(f"equations[{i}] must contain one assignment")
                extra.extend(group)
                order.append(group[0].output)
            else:
                item = require_table(
                    item,
                    {"output"},
                    {"expression", "branches", "transform", "fallback"},
                )
                core["equations"].append(item)
                order.append(item["output"])
        seen = set()
        for i, reference in enumerate(require_array(doc.get("equation_files", []))):
            target = inputs.resolve(reference)
            if target.suffix.lower() != ".eq" or target in seen:
                raise ValueError(f"equation_files[{i}] must be a distinct .eq file")
            seen.add(target)
            group = parse_equations(
                inputs.read(target), limits=effective, source=str(target)
            )
            extra.extend(group)
            order.extend(eq.output for eq in group)
        if not core["equations"] and not extra:
            raise ModelValidationError(
                "equations: provide at least one equation inline or in equation_files"
            )
        wanted = (
            tuple(require_array(doc["equation_order"]))
            if "equation_order" in doc
            else tuple(order)
        )
        spec = model_spec_from_mapping(
            core,
            limits=effective,
            source=source,
            extra_equations=tuple(extra),
            equation_order=wanted,
        )
        try:
            solver = SolverOptions(
                **require_table(
                    doc.get("solver", {}),
                    set(),
                    {f.name for f in fields(SolverOptions)},
                )
            )
        except (ValueError, TypeError) as exc:
            raise ModelValidationError(f"solver: {exc}") from exc
        return Model(
            spec,
            _load_data(
                doc.get("data", {}),
                inputs,
                effective,
                source,
                read_external=include_data,
            ),
            solver,
            decode_metadata(doc),
        )
    except ModelSyntaxError:
        raise
    except ResourceLimitError as exc:
        if source in str(exc):
            raise
        raise ResourceLimitError(f"{source}: {exc}") from exc
    except RecursionError as exc:
        raise ResourceLimitError(f"{source}: input nesting exceeds safe depth") from exc
    except (ValueError, TypeError, OSError, KeyError, OverflowError) as exc:
        raise ModelValidationError(f"{source}: {exc}") from exc


def _publish_model_files(payloads: dict[Path, str], *, overwrite: bool) -> None:
    """Preflight, stage and publish; restore previous files on an I/O failure."""
    parent = next(iter(payloads)).parent.resolve()
    for target in payloads:
        if not target.resolve().is_relative_to(parent) or target.is_symlink():
            raise ValueError(f"unsafe output path: {target}")
        if target.exists() and (not overwrite or not target.is_file()):
            raise FileExistsError(f"output already exists: {target}")
    installed: list[tuple[Path, Path | None]] = []
    created: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=".tsema-save-", dir=parent) as temp:
        staging = Path(temp)
        staged = []
        for number, (target, text) in enumerate(payloads.items()):
            source = staging / f"new-{number}"
            source.write_text(text, encoding="utf-8", newline="")
            backup = staging / f"old-{number}" if target.exists() else None
            if backup is not None:
                shutil.copy2(target, backup)
            staged.append((source, target, backup))
        try:
            # Referenced files are installed before the TOML commit point.
            for source, target, backup in [*staged[1:], staged[0]]:
                if not target.parent.exists():
                    target.parent.mkdir()
                    created.append(target.parent)
                if overwrite:
                    os.replace(source, target)
                else:
                    os.link(source, target)
                installed.append((target, backup))
        except OSError:
            for target, backup in reversed(installed):
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            for directory in reversed(created):
                directory.rmdir()
            raise


def save_model(
    model: Model,
    path: str | Path,
    *,
    layout: str = "inline",
    overwrite: bool = False,
    csv_layout: str = "grouped",
) -> Path:
    """Save model declarations, observations and settings as TOML.

    Parameters
    ----------
    model : Model
        Application model containing declarations, observations and solver
        settings.
    path : str | Path
        Local input or output file path.
    layout : str, optional
        Model layout: "inline" stores one TOML file; "split" writes TOML,
        equations and CSV. Default is 'inline'.
    overwrite : bool, optional
        Permit replacing existing output files. False protects existing files.
        Default is False.
    csv_layout : str, optional
        Split CSV layout: "grouped" in one dataset or "individual". Default is
        'grouped'.

    Returns
    -------
    Path
        Path to the saved TOML model document.

    Notes
    -----
    For split files, csv_layout='grouped' writes one dataset CSV with independent
    series triplets; 'individual' writes one table per series. Neither aligns,
    fills or changes observations. Metadata stays in the model envelope.
    """
    if not isinstance(model, Model) or layout not in {"inline", "split"}:
        raise ModelValidationError("save_model requires Model and layout=inline/split")
    if type(overwrite) is not bool:
        raise ModelValidationError("overwrite must be boolean")
    if csv_layout not in {"grouped", "individual"} or (
        layout == "inline" and csv_layout != "grouped"
    ):
        raise ModelValidationError(
            "csv_layout requires grouped or individual with split"
        )
    path = Path(path).absolute()
    if path.suffix.lower() != ".toml":
        raise ModelValidationError("model destination must have .toml extension")
    if sum(len(s) for s in model.data.values()) > model.spec.limits.expanded_nodes:
        raise ResourceLimitError("serialized data exceeds model cell budget")
    document = spec_record(model.spec)
    document.update(metadata_record(model.metadata))
    document["solver"] = dataclass_record(model.solver)
    for name in (
        "residual_atol",
        "residual_rtol",
        "step_atol",
        "step_rtol",
        "relaxation",
    ):
        document["solver"][name] = float(document["solver"][name])
    for name in ("equation_scales", "variable_scales"):
        document["solver"][name] = {
            k: float(v) for k, v in document["solver"][name].items()
        }
    document["data"] = {**metadata_record(model.data.metadata), "series": []}
    payloads = {path: ""}
    if layout == "split":
        external = []
        inline = []
        for eq, record in zip(model.spec.equations, document["equations"], strict=True):
            if (
                eq.expression is not None
                and eq.observation_transform.kind == "identity"
            ):
                external.append(
                    f"{eq.output} = {format_expression(eq.expression, limits=model.spec.limits)}"
                )
            else:
                inline.append(record)
        document["equations"] = inline
        document["equation_order"] = [eq.output for eq in model.spec.equations]
        if external:
            equation_path = path.with_suffix(".eq")
            document["equation_files"] = [equation_path.name]
            payloads[equation_path] = "\n".join(external) + "\n"
    csv_groups: dict[object, tuple[Path, dict[str, Series]]] = {}
    for number, (name, series) in enumerate(model.data.items()):
        record = {
            "name": name,
            "calendar": calendar_record(series.calendar),
            "start": series.index.first._encoded_label(),
            "length": len(series),
            **metadata_record(series.metadata),
        }
        if layout == "inline":
            record["values"] = [float(v) for v in series.values]
        else:
            key = "dataset" if csv_layout == "grouped" else number
            if key not in csv_groups:
                csv_groups[key] = (
                    path.parent / f"{path.stem}.data" / f"series-{number:04}.csv",
                    {},
                )
            target, columns = csv_groups[key]
            column = name
            columns[column] = series
            record["file"] = target.relative_to(path.parent).as_posix()
        document["data"]["series"].append(record)
    for target, columns in csv_groups.values():
        payloads[target] = csv_text(Dataset(columns))
    payloads[path] = toml_text(document)
    if (
        sum(len(v.encode("utf-8")) for v in payloads.values())
        > model.spec.limits.document_bytes
    ):
        raise ResourceLimitError("serialized model set exceeds document byte budget")
    _publish_model_files(payloads, overwrite=overwrite)
    return path
