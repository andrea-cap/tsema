"""Convert model declarations into serializable TOML records.

Encoding preserves mathematical objects and metadata while leaving file layout
and publication to the model-file adapter. It does not estimate or simulate."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

from ..equation_text import format_expression
from ..expressions import ExpressionLimits
from ..model import (
    Equation,
    ModelSpec,
    RegressionSpec,
    _coefficient_references,
    _selected_names,
)
from ..series import Scalar


def metadata_record(metadata: Mapping[str, Scalar]) -> dict[str, Any]:
    """TOML has no null: preserve explicit null metadata in a separate key list."""
    return {
        "metadata": {k: v for k, v in metadata.items() if v is not None},
        "metadata_nulls": [k for k, v in metadata.items() if v is None],
    }


def decode_metadata(record: Mapping[str, Any]) -> dict[str, Scalar]:
    """Validate the null representation without dropping semantic metadata."""
    value, nulls = record.get("metadata", {}), record.get("metadata_nulls", [])
    if (
        not isinstance(value, dict)
        or not isinstance(nulls, list)
        or any(not isinstance(k, str) for k in nulls)
        or len(set(nulls)) != len(nulls)
        or set(nulls) & set(value)
    ):
        raise ValueError("invalid metadata or metadata_nulls")
    return {**value, **dict.fromkeys(nulls)}


def dataclass_record(item: Any) -> dict[str, Any]:
    """Copy declared dataclass fields, omitting optional values that are absent."""
    return {
        f.name: getattr(item, f.name)
        for f in fields(item)
        if getattr(item, f.name) is not None
    }


def regression_parameter_names(
    equations: Sequence[Equation],
    regressions: Sequence[RegressionSpec],
    limits: ExpressionLimits,
) -> tuple[str, ...]:
    """Only infer a name if every regression selecting it actually uses it."""
    if not regressions:
        return ()
    by_output = {eq.output: eq for eq in equations}
    groups = {r.equation: r.estimate for r in regressions}
    explicit = set()
    for output, names in groups.items():
        if output not in by_output:
            raise ValueError(f"unknown estimation equation: {output!r}")
        explicit.update(set(names) - _coefficient_references(by_output[output], limits))
    return tuple(n for n in _selected_names(groups) if n not in explicit)


def _parameter_records(spec: ModelSpec) -> list[dict[str, Any]]:
    """Only omit a suffix whose first-use order matches the parameter order."""
    names = (
        _selected_names(dict(spec.default_estimate))
        if spec.default_estimate
        else regression_parameter_names(spec.equations, spec.regressions, spec.limits)
    )
    order = {name: i for i, name in enumerate(names)}
    keep = len(spec.parameters)
    previous = len(names)
    for p in reversed(spec.parameters):
        if (
            p.value is not None
            or p.bounds is not None
            or order.get(p.name, previous) >= previous
        ):
            break
        previous = order[p.name]
        keep -= 1
    return [dataclass_record(p) for p in spec.parameters[:keep]]


def spec_record(spec: ModelSpec) -> dict[str, Any]:
    """Encode every existing model family without maintaining a parallel AST."""

    def expr(value: Any) -> str:
        return format_expression(value, limits=spec.limits)

    equations = []
    for eq in spec.equations:
        item: dict[str, Any] = {
            "output": eq.output,
            "transform": dataclass_record(eq.observation_transform),
            "fallback": eq.fallback,
        }
        if eq.expression is not None:
            item["expression"] = expr(eq.expression)
        else:
            item["branches"] = [
                {"when": expr(b.when), "expression": expr(b.expression)}
                for b in eq.branches
            ]
        equations.append(item)
    return {
        "name": spec.name,
        "limits": dataclass_record(spec.limits),
        "variables": [dataclass_record(v) for v in spec.variables],
        "parameters": _parameter_records(spec),
        **({"estimate": dict(spec.default_estimate)} if spec.default_estimate else {}),
        "equations": equations,
        "restrictions": [
            {"name": r.name, "coefficients": dict(r.coefficients), "equals": r.equals}
            for r in spec.restrictions
        ],
        "regressions": [
            {
                **{
                    k: v
                    for k, v in dataclass_record(r).items()
                    if k not in {"instruments", "conditional_sample", "error"}
                },
                "instruments": [expr(x) for x in r.instruments],
                "error": dataclass_record(r.error),
                **(
                    {"conditional_sample": expr(r.conditional_sample)}
                    if r.conditional_sample is not None
                    else {}
                ),
            }
            for r in spec.regressions
        ],
        "path_constraints": [
            {**dataclass_record(c), "expression": expr(c.expression)}
            for c in spec.path_constraints
        ],
    }


def _key(value: str) -> str:
    return (
        value
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value)
        else json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    )


def _value(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if type(value) is bool:
        return str(value).lower()
    if type(value) is int:
        # TOML 1.0 integers are signed 64-bit; do not silently round larger metadata.
        if not -(2**63) <= value < 2**63:
            raise ValueError("integer exceeds TOML signed 64-bit range")
        return str(value)
    if type(value) is float:
        if math.isinf(value):
            raise ValueError("infinite TOML values are not supported")
        return "nan" if math.isnan(value) else repr(value)
    if isinstance(value, Mapping):
        return (
            "{ "
            + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items())
            + " }"
        )
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise ValueError(f"unsupported declarative value type: {type(value).__name__}")


def toml_text(document: Mapping[str, Any]) -> str:
    """Write the bounded subset of TOML used by model records, deterministically."""
    lines: list[str] = []

    def table(values: Mapping[str, Any], path: tuple[str, ...]) -> None:
        for key, value in values.items():
            if not isinstance(value, Mapping) and not (
                isinstance(value, list)
                and value
                and all(isinstance(v, Mapping) for v in value)
            ):
                lines.append(f"{_key(key)} = {_value(value)}")
        for key, value in values.items():
            name = ".".join(_key(k) for k in (*path, key))
            if isinstance(value, Mapping):
                lines.extend(["", f"[{name}]"])
                table(value, (*path, key))
            elif (
                isinstance(value, list)
                and value
                and all(isinstance(v, Mapping) for v in value)
            ):
                for item in value:
                    lines.extend(["", f"[[{name}]]"])
                    table(item, (*path, key))

    table(document, ())
    return "\n".join(lines) + "\n"
