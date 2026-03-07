"""Domain exceptions. Interfaces (CLI, API) translate these into exit codes / HTTP statuses."""

from __future__ import annotations


class MethaneError(Exception):
    """Base class for every error raised deliberately by this package."""


class ConfigError(MethaneError):
    """The configuration file is missing, unreadable or invalid."""


class DataValidationError(MethaneError):
    """Input data does not satisfy the schema or the modelling assumptions."""


class InsufficientHistoryError(DataValidationError):
    """Fewer time steps were supplied than the model window requires."""


class NotFittedError(MethaneError):
    """A preprocessor was used before being fitted."""


class UnknownModelError(MethaneError):
    """A model name is not registered."""

    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(f"Unknown model {name!r}. Available: {', '.join(available)}")
        self.name = name
        self.available = available


class ArtifactNotFoundError(MethaneError):
    """A trained model bundle is missing. Run `methane train` first."""


class InvalidArtifactError(MethaneError):
    """A model bundle exists but is corrupt or incompatible with this code version."""
