"""
piiservice
==========

A lightweight, transport-agnostic, CPU-only Python library for PII
detection, masking, reversible tokenization, and de-tokenization.

The public surface is intentionally small:

    from piiservice import PIIService, PIIConfig

    service = PIIService(PIIConfig())
    result = service.mask("My name is John Smith and my email is john@acme.com")
    print(result.masked_text)
    print(service.unmask(result.masked_text, tenant_id="default"))

Everything else (detectors, masking strategies, storage backends,
tokenization) is modular and can be swapped through `PIIConfig`
without touching `PIIService` itself.
"""

from piiservice.config import (
    PIIConfig,
    DetectorConfig,
    StorageConfig,
    MaskingConfig,
    TokenizationConfig,
    CacheConfig,
)
from piiservice.models import (
    Entity,
    DetectionResult,
    MaskResult,
    TokenRecord,
)
from .exceptions import (
    PIIServiceError,
    ConfigurationError,
    StorageError,
    TokenNotFoundError,
    DetectorError,
    ValidationError,
)
from .main import PIIService

__all__ = [
    "PIIService",
    "PIIConfig",
    "DetectorConfig",
    "StorageConfig",
    "MaskingConfig",
    "TokenizationConfig",
    "CacheConfig",
    "Entity",
    "DetectionResult",
    "MaskResult",
    "TokenRecord",
    "PIIServiceError",
    "ConfigurationError",
    "StorageError",
    "TokenNotFoundError",
    "DetectorError",
    "ValidationError",
]

__version__ = "0.1.0"
