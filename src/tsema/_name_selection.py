"""Normalize ordered selections of variable, parameter and benchmark names."""

from collections.abc import Sequence

from .errors import ModelValidationError


def select_names(
    value: str | Sequence[str], *, label: str, allow_empty: bool = True
) -> tuple[str, ...]:
    """Treat a string as one name; validate elements before checking uniqueness."""
    names: tuple[str, ...]
    if isinstance(value, str):
        names = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, bytes):
        names = tuple(value)
    else:
        raise ModelValidationError(
            f"{label} must be a name or an ordered sequence of names"
        )
    if any(not isinstance(name, str) or not name for name in names):
        raise ModelValidationError(f"{label} names must be nonempty strings")
    if not names and not allow_empty:
        raise ModelValidationError(f"{label} requires at least one name")
    if len(set(names)) != len(names):
        raise ModelValidationError(
            f"{label} names must be unique; duplicates are not allowed"
        )
    return names
