"""Exception types for invalid data, models and numerical operations.

Catch a specific exception to distinguish unavailable observations, calendar
mismatches, invalid real domains, identification failures and nonconvergence."""


class TsemaError(ValueError):
    """Base class for TSEMA validation and numerical errors."""


class IdentificationError(TsemaError):
    """A statistical or inverse problem lacks required numerical rank."""


class ConvergenceError(TsemaError):
    """A numerical iteration failed its acceptance criteria."""


class InvalidIndex(TsemaError):
    """A position, period or selection is invalid."""


class CalendarMismatch(TsemaError):
    """An operation requires matching calendars."""


class DomainError(TsemaError):
    """An operation is outside its real-valued mathematical domain."""


class MissingObservation(TsemaError):
    """An operation needs an observation that is missing."""


class BoundaryError(TsemaError):
    """A requested temporal boundary cannot be represented."""


class ModelValidationError(TsemaError):
    """A model or expression violates a structural or semantic contract."""


class ModelSyntaxError(ModelValidationError):
    """A declarative document or expression cannot be parsed safely."""


class ResourceLimitError(ModelValidationError):
    """Parsing or structural expansion exceeds a configured resource limit."""


class AmbiguousRegime(ModelValidationError):
    """More than one branch is active for an equation."""
