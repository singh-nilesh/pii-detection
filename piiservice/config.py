"""
Configuration models for piiservice.

Everything the rest of the library needs to know — which detectors are
on, how masking should behave, where tokens are persisted, cache sizes,
performance knobs — lives in typed dataclasses here. `PIIConfig` is the
single object threaded through `PIIService`; nothing else in the
package reads environment variables or global state directly.

Configs can be built directly in Python, or loaded from a dict / JSON
file / YAML file via `PIIConfig.from_dict`, `.from_json`, `.from_yaml`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from piiservice.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Entity types
# ---------------------------------------------------------------------------

# Canonical entity type names used throughout the package. Detectors map
# their own internal labels onto these so the rest of the pipeline (masking,
# tokenization, storage) only ever has to reason about one vocabulary.
DEFAULT_ENTITY_TYPES: List[str] = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
    "LOCATION",
    "DATE_TIME",
    "URL",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "MEDICAL_LICENSE",
    "CRYPTO",
    "NRP",
    "ORGANIZATION",
]


@dataclass
class DetectorConfig:
    """
    Controls which detection engines run and how they behave.

    enabled_detectors:
        Ordered list of detector names to run. Supported out of the box:
        "regex", "presidio", "dictionary", "fuzzy". Order matters only
        for tie-breaking when confidence scores are equal.
    entity_types:
        Entities the pipeline should look for. Detectors that don't
        support a given entity type simply skip it.
    score_threshold:
        Minimum confidence (0.0-1.0) for a candidate entity to survive
        into the merged result.
    fuzzy_threshold:
        Similarity threshold (0-100) used by the RapidFuzz detector.
    dictionary_entries:
        Mapping of entity_type -> list of known literal values to match
        exactly (case-insensitive) via the dictionary detector, e.g.
        {"PERSON": ["Jane Doe", "John Smith"]}.
    custom_regex_patterns:
        Extra regex recognizers as {entity_type: [pattern, ...]}, merged
        on top of the built-in regex patterns.
    language:
        ISO language code passed to Presidio's NlpEngine.
    presidio_model:
        spaCy model name Presidio should load (small model by default
        for CPU speed). Only used if "presidio" is in enabled_detectors.
    conflict_resolution:
        Strategy for overlapping spans: "highest_score" (default) keeps
        the candidate with the highest confidence, "longest_span" keeps
        the longest match, "first_detector" keeps whichever detector ran
        first in enabled_detectors order.
    """

    enabled_detectors: List[str] = field(
        default_factory=lambda: ["regex", "dictionary", "presidio", "fuzzy"]
    )
    entity_types: List[str] = field(
        default_factory=lambda: list(DEFAULT_ENTITY_TYPES)
    )
    score_threshold: float = 0.4
    fuzzy_threshold: int = 90
    dictionary_entries: Dict[str, List[str]] = field(default_factory=dict)
    custom_regex_patterns: Dict[str, List[str]] = field(default_factory=dict)
    language: str = "en"
    presidio_model: str = "en_core_web_sm"
    conflict_resolution: str = "highest_score"

    def validate(self) -> None:
        valid_resolutions = {"highest_score", "longest_span", "first_detector"}
        if self.conflict_resolution not in valid_resolutions:
            raise ConfigurationError(
                f"conflict_resolution must be one of {valid_resolutions}, "
                f"got {self.conflict_resolution!r}"
            )
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ConfigurationError(
                f"score_threshold must be in [0.0, 1.0], got {self.score_threshold}"
            )
        if not 0 <= self.fuzzy_threshold <= 100:
            raise ConfigurationError(
                f"fuzzy_threshold must be in [0, 100], got {self.fuzzy_threshold}"
            )
        if not self.enabled_detectors:
            raise ConfigurationError("enabled_detectors cannot be empty")


@dataclass
class MaskingConfig:
    """
    Controls how detected entities are converted into masked output.

    default_strategy:
        One of "redact", "replace", "tokenize", "hash", "partial",
        "format_preserving". Applied to any entity type without a more
        specific override in `strategy_overrides`.
    strategy_overrides:
        Per-entity-type strategy, e.g. {"CREDIT_CARD": "partial"}.
    redact_char:
        Character used by the "redact" strategy.
    replace_labels:
        Per-entity-type literal replacement text for "replace", e.g.
        {"PERSON": "<NAME>"}. Falls back to "<ENTITY_TYPE>" if absent.
    partial_reveal_chars:
        Number of trailing characters preserved unmasked by "partial"
        (e.g. show last 4 digits of a credit card).
    hash_salt:
        Salt applied before hashing for the "hash" strategy. Should be
        set explicitly in production; an empty salt is fine for tests.
    """

    default_strategy: str = "tokenize"
    strategy_overrides: Dict[str, str] = field(default_factory=dict)
    redact_char: str = "*"
    replace_labels: Dict[str, str] = field(default_factory=dict)
    partial_reveal_chars: int = 4
    hash_salt: str = ""

    _VALID_STRATEGIES = {
        "redact",
        "replace",
        "tokenize",
        "hash",
        "partial",
        "format_preserving",
    }

    def validate(self) -> None:
        if self.default_strategy not in self._VALID_STRATEGIES:
            raise ConfigurationError(
                f"default_strategy must be one of {self._VALID_STRATEGIES}, "
                f"got {self.default_strategy!r}"
            )
        for entity_type, strategy in self.strategy_overrides.items():
            if strategy not in self._VALID_STRATEGIES:
                raise ConfigurationError(
                    f"strategy_overrides[{entity_type!r}] = {strategy!r} is "
                    f"not one of {self._VALID_STRATEGIES}"
                )
        if self.partial_reveal_chars < 0:
            raise ConfigurationError("partial_reveal_chars cannot be negative")

    def strategy_for(self, entity_type: str) -> str:
        return self.strategy_overrides.get(entity_type, self.default_strategy)


@dataclass
class TokenizationConfig:
    """
    Controls deterministic token generation and formatting.

    token_format:
        Python format string with {entity_type} and {counter} or {hash}
        placeholders, e.g. "[{entity_type}_{counter:05d}]" (default) or
        "[{entity_type}_{hash}]" for a content-derived (non-sequential)
        token that's stable across calls for the same value.
    deterministic:
        If True, the same input value always maps to the same token
        within a tenant (a "value seen before" lookup happens before
        minting a new token). If False, every occurrence gets a fresh
        token even if the underlying value repeats.
    token_ttl_seconds:
        Optional expiration for token mappings. `None` means tokens
        never expire. Enforced by the storage backend on lookup.
    """

    token_format: str = "[{entity_type}_{counter:05d}]"
    deterministic: bool = True
    token_ttl_seconds: Optional[int] = None

    def validate(self) -> None:
        if "{entity_type}" not in self.token_format:
            raise ConfigurationError(
                "token_format must contain the {entity_type} placeholder"
            )
        if "{counter" not in self.token_format and "{hash" not in self.token_format:
            raise ConfigurationError(
                "token_format must contain either {counter} or {hash} placeholder"
            )
        if self.token_ttl_seconds is not None and self.token_ttl_seconds <= 0:
            raise ConfigurationError("token_ttl_seconds must be positive if set")


@dataclass
class StorageConfig:
    """
    Controls where token mappings are persisted.

    backend:
        Only "sqlite" is implemented in this build, per project scope.
        The `StorageBackend` interface (storage.py) is designed so other
        backends (redis, in-memory, csv) can be added later without any
        change to `PIIService` or the tokenization engine.
    sqlite_path:
        Filesystem path to the SQLite database file. Use ":memory:" for
        an ephemeral, process-local database (handy for tests).
    """

    backend: str = "sqlite"
    sqlite_path: str = "piiservice.db"

    _VALID_BACKENDS = {"sqlite"}

    def validate(self) -> None:
        if self.backend not in self._VALID_BACKENDS:
            raise ConfigurationError(
                f"backend must be one of {self._VALID_BACKENDS} in this build, "
                f"got {self.backend!r}"
            )
        if not self.sqlite_path:
            raise ConfigurationError("sqlite_path cannot be empty")


@dataclass
class CacheConfig:
    """
    Controls in-process caching. Caching is independent of storage: it
    only avoids repeated *detection* work for identical text, and
    repeated *token-lookup* round trips, within a single process.

    enabled:
        Master switch.
    detection_cache_size:
        Max number of distinct (text, tenant_id) detection results kept
        in an LRU cache.
    token_cache_size:
        Max number of token -> original-value lookups kept in an LRU
        cache, reducing repeated storage reads on de-tokenization.
    """

    enabled: bool = True
    detection_cache_size: int = 1024
    token_cache_size: int = 4096

    def validate(self) -> None:
        if self.detection_cache_size < 0 or self.token_cache_size < 0:
            raise ConfigurationError("cache sizes cannot be negative")


@dataclass
class PIIConfig:
    """
    Top-level configuration object passed into `PIIService`.

    Composed of the sub-configs above plus a couple of global knobs.
    All sub-configs have sensible defaults, so `PIIConfig()` works out
    of the box; override only what you need.
    """

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    tokenization: TokenizationConfig = field(default_factory=TokenizationConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)

    # Global knobs
    default_tenant_id: str = "default"
    batch_size: int = 50
    max_text_length: int = 1_000_000  # guardrail against runaway input

    def validate(self) -> None:
        self.detector.validate()
        self.masking.validate()
        self.tokenization.validate()
        self.storage.validate()
        self.cache.validate()
        if self.batch_size <= 0:
            raise ConfigurationError("batch_size must be positive")
        if self.max_text_length <= 0:
            raise ConfigurationError("max_text_length must be positive")
        if not self.default_tenant_id:
            raise ConfigurationError("default_tenant_id cannot be empty")

    # -- Loaders -----------------------------------------------------------

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PIIConfig":
        """Build a `PIIConfig` from a nested dict (e.g. parsed JSON/YAML)."""
        try:
            kwargs: Dict[str, Any] = {}
            sub_config_map = {
                "detector": DetectorConfig,
                "masking": MaskingConfig,
                "tokenization": TokenizationConfig,
                "storage": StorageConfig,
                "cache": CacheConfig,
            }
            for key, sub_cls in sub_config_map.items():
                if key in data:
                    kwargs[key] = _build_dataclass(sub_cls, data[key])
            for key in ("default_tenant_id", "batch_size", "max_text_length"):
                if key in data:
                    kwargs[key] = data[key]
            config = cls(**kwargs)
            config.validate()
            return config
        except ConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface as ConfigurationError
            raise ConfigurationError(f"Failed to build PIIConfig from dict: {exc}") from exc

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PIIConfig":
        """Load a `PIIConfig` from a JSON file."""
        path = Path(path)
        if not path.exists():
            raise ConfigurationError(f"Config file not found: {path}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in {path}: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PIIConfig":
        """Load a `PIIConfig` from a YAML file. Requires PyYAML."""
        try:
            import yaml  # local import: yaml is an optional dependency
        except ImportError as exc:
            raise ConfigurationError(
                "PyYAML is required for from_yaml(); install with `pip install pyyaml`"
            ) from exc
        path = Path(path)
        if not path.exists():
            raise ConfigurationError(f"Config file not found: {path}")
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this config back to a plain nested dict."""
        return _dataclass_to_dict(self)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_dataclass(cls: type, data: Dict[str, Any]) -> Any:
    if not isinstance(data, dict):
        raise ConfigurationError(f"Expected a mapping for {cls.__name__}, got {type(data)}")
    valid_field_names = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid_field_names
    if unknown:
        raise ConfigurationError(f"Unknown fields for {cls.__name__}: {sorted(unknown)}")
    instance = cls(**data)
    instance.validate()
    return instance


def _dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_dataclass_to_dict(v) for v in obj]
    return obj