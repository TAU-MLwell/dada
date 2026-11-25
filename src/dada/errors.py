"""Exceptions raised by DADA.

Every exception DADA raises on purpose derives from ``DadaError``. A configuration problem raises
``ConfigError``, which lists every problem found, not only the first. ``ConfigError`` also derives
from ``ValueError``, so code written for DADA 1.1, which raised ``ValueError``, keeps working.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


class DadaError(Exception):
    """Base class of the exceptions DADA raises."""


@dataclass(frozen=True)
class ConfigIssue:
    """One problem in a configuration or a component specification.

    Attributes:
        path: Where the problem is, as a dotted path, e.g. ``"extraction.signal_filter.cutoff_hz"``.
        message: What is wrong.
        allowed: The valid names, when the problem is an unknown name.
        suggestion: The closest valid name, if one is close.
    """

    path: str
    message: str
    allowed: tuple[str, ...] = ()
    suggestion: str | None = None

    def __str__(self) -> str:
        text = f"{self.path}: {self.message}" if self.path else self.message
        if self.allowed:
            text += f". Allowed: {', '.join(self.allowed)}"
        if self.suggestion:
            text += f". Did you mean {self.suggestion}?"
        return text


class ConfigError(DadaError, ValueError):
    """A configuration, or a component specification, is not valid.

    Attributes:
        issues: Every problem found.
    """

    def __init__(self, issues: Sequence[ConfigIssue]) -> None:
        self.issues = tuple(issues)
        if len(self.issues) == 1:
            message = str(self.issues[0])
        else:
            message = f"{len(self.issues)} problems:\n" + "\n".join(f"  {issue}" for issue in self.issues)
        super().__init__(message)


class UnknownComponentError(ConfigError):
    """No component is registered under the requested name."""
