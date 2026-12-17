"""Validate and read bounded declarative documents.

These helpers check table structure, duplicate keys and resource limits before
persistence adapters construct model or dataset objects."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from ..errors import ModelSyntaxError, ModelValidationError, ResourceLimitError


def require_table(
    value: object, required: set[str], optional: set[str] | None = None
) -> dict[str, Any]:
    """Reject malformed tables, missing fields and unknown keys."""
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or set(value) - required - (optional or set())
    ):
        raise ModelValidationError(
            f"table requires {sorted(required)}, optional {sorted(optional or set())}; "
            f"missing keys: {sorted(required - value.keys()) if isinstance(value, dict) else sorted(required)}; "
            f"unknown keys: {sorted(set(value) - required - (optional or set())) if isinstance(value, dict) else 'not a table'}"
        )
    return value


def require_array(value: object) -> list[Any]:
    """Require a literal declarative array without implicit scalar coercion."""
    if not isinstance(value, list):
        raise ModelValidationError("expected an array")
    return value


def parse_toml(text: str, *, source: str, max_bytes: int) -> dict[str, Any]:
    """Decode TOML syntax with source diagnostics; never construct or run a model."""
    if not isinstance(text, str):
        raise ModelSyntaxError(f"{source}: document must be text")
    if len(text.encode("utf-8")) > max_bytes:
        raise ResourceLimitError(f"{source}: document byte limit exceeded")
    try:
        return tomllib.loads(text)
    except RecursionError as exc:
        raise ResourceLimitError(
            f"{source}: TOML nesting exceeds safe parsing depth"
        ) from exc
    except tomllib.TOMLDecodeError as exc:
        raise ModelSyntaxError(f"{source}: {exc}") from exc


def read_bytes(path: Path, max_bytes: int, *, description: str) -> bytes:
    """Read at most one byte past a finite budget before decoding or parsing."""
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ResourceLimitError(f"{path}: {description} exceeded")
    return raw
