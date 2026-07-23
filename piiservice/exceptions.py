"""
Exception hierarchy for piiservice.

Keeping these in one place (rather than scattered inline `Exception`
raises) means callers can catch `PIIServiceError` to handle any
library failure, or catch a specific subclass for fine-grained
control, without having to know which module raised it.
"""

from __future__ import annotations


class PIIServiceError(Exception):
    """Base class for all exceptions raised by piiservice."""


class ConfigurationError(PIIServiceError):
    """Raised when a `PIIConfig` (or a sub-config) is invalid."""


class StorageError(PIIServiceError):
    """Raised when a storage backend operation fails."""


class TokenNotFoundError(StorageError):
    """Raised when de-tokenization is attempted on an unknown token."""

    def __init__(self, token: str, tenant_id: str = "") -> None:
        self.token = token
        self.tenant_id = tenant_id
        super().__init__(
            f"Token {token!r} not found for tenant {tenant_id!r}"
        )


class DetectorError(PIIServiceError):
    """Raised when a detector fails to execute (and cannot be skipped)."""

    def __init__(self, detector_name: str, original: Exception) -> None:
        self.detector_name = detector_name
        self.original = original
        super().__init__(
            f"Detector {detector_name!r} failed: {original}"
        )


class ValidationError(PIIServiceError):
    """Raised when input validation fails (e.g. empty text, bad tenant_id)."""
