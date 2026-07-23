"""
PIIService: the single public-facing orchestration class.

This is the "PIIService" box from the architecture doc — everything
else in the package (detectors, pipeline, masking, tokenization,
storage, caching) is a private implementation detail wired together
here. Any future transport layer (MCP tool, FastAPI route, CLI
command, background worker) should only ever need to construct a
`PIIConfig`, build one `PIIService`, and call its public methods.

The service is stateless with respect to *business* state: every
operation takes an explicit `tenant_id` (defaulting to
`PIIConfig.default_tenant_id`), and no per-call state leaks between
invocations. The only mutable state owned by the service instance
itself is infrastructure (the storage connection, in-process caches),
which is exactly the state that's supposed to persist across calls.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from piiservice.caching import CacheManager
from piiservice.config import PIIConfig
from piiservice.exceptions import ValidationError
from piiservice.masking import MaskingEngine
from piiservice.models import DetectionResult, Entity, MaskResult, TokenRecord
from piiservice.pipeline import DetectionPipeline
from piiservice.storage import StorageBackend, create_storage_backend
from piiservice.tokenization import TokenizationEngine

logger = logging.getLogger("piiservice.service")


class PIIService:
    """
    High-level orchestration class for the complete privacy pipeline:
    detection, masking, reversible tokenization, and de-tokenization.

    Example:
        >>> from piiservice import PIIService, PIIConfig
        >>> service = PIIService(PIIConfig())
        >>> result = service.mask("Contact John Smith at john@acme.com")
        >>> result.masked_text
        'Contact [PERSON_00001] at [EMAIL_ADDRESS_00001]'
        >>> service.unmask(result.masked_text)
        'Contact John Smith at john@acme.com'
    """

    def __init__(self, config: Optional[PIIConfig] = None) -> None:
        self.config = config or PIIConfig()
        self.config.validate()

        self._cache = CacheManager(self.config.cache)
        self._storage: StorageBackend = create_storage_backend(self.config.storage)
        self._pipeline = DetectionPipeline(self.config.detector)
        self._tokenizer = TokenizationEngine(
            self.config.tokenization, self._storage, self._cache
        )
        self._masker = MaskingEngine(self.config.masking, token_minter=self._tokenizer)

        logger.info(
            "PIIService initialized (detectors=%s, storage=%s, masking_default=%s)",
            self.config.detector.enabled_detectors,
            self.config.storage.backend,
            self.config.masking.default_strategy,
        )

    # -- validation helpers ----------------------------------------------------

    def _validate_text(self, text: str) -> None:
        if not isinstance(text, str):
            raise ValidationError(f"text must be a string, got {type(text)}")
        if len(text) > self.config.max_text_length:
            raise ValidationError(
                f"text length {len(text)} exceeds max_text_length "
                f"{self.config.max_text_length}"
            )

    def _resolve_tenant(self, tenant_id: Optional[str]) -> str:
        if tenant_id is None:
            resolved = self.config.default_tenant_id
        else:
            resolved = tenant_id
        if not resolved or not isinstance(resolved, str):
            raise ValidationError(f"tenant_id must be a non-empty string, got {tenant_id!r}")
        return resolved

    # -- detection ---------------------------------------------------------

    def detect(self, text: str, tenant_id: Optional[str] = None) -> DetectionResult:
        """Run the detection pipeline and return every entity found, without masking anything."""
        self._validate_text(text)
        tenant_id = self._resolve_tenant(tenant_id)
        start = time.perf_counter()

        cache_key = (tenant_id, text)
        cached_entities = self._cache.detection_cache.get(cache_key)
        if cached_entities is not None:
            entities = cached_entities
        else:
            entities = self._pipeline.run(text)
            self._cache.detection_cache.set(cache_key, entities)

        elapsed_ms = (time.perf_counter() - start) * 1000
        return DetectionResult(
            text=text, entities=entities, tenant_id=tenant_id, elapsed_ms=elapsed_ms
        )

    # -- masking / unmasking ------------------------------------------------

    def mask(
        self,
        text: str,
        tenant_id: Optional[str] = None,
        entities: Optional[List[Entity]] = None,
    ) -> MaskResult:
        """
        Detect (unless `entities` is supplied explicitly) and mask PII
        in `text` according to `PIIConfig.masking`.

        Passing `entities` explicitly skips detection and masks exactly
        those spans — useful when a caller already ran `detect()`
        separately (e.g. to let a human review/edit findings before
        masking) and doesn't want detection to run twice.
        """
        self._validate_text(text)
        tenant_id = self._resolve_tenant(tenant_id)
        start = time.perf_counter()

        if entities is None:
            detection = self.detect(text, tenant_id=tenant_id)
            entities = detection.entities

        result = self._masker.apply_all(text, entities, tenant_id)
        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    def unmask(
        self,
        masked_text: str,
        tenant_id: Optional[str] = None,
        strict: bool = False,
    ) -> str:
        """
        Reconstruct original values for every token found in
        `masked_text`.

        Only entities masked with the "tokenize" strategy are
        reversible by design — "redact", "replace", "hash", "partial",
        and "format_preserving" are intentionally one-way. Text
        produced with those strategies simply won't contain any
        recognizable tokens, so `unmask` leaves it untouched.
        """
        tenant_id = self._resolve_tenant(tenant_id)
        return self._tokenizer.unmask(masked_text, tenant_id, strict=strict)

    # -- direct tokenize / detokenize (single value) -------------------------

    def tokenize(
        self,
        value: str,
        entity_type: str,
        tenant_id: Optional[str] = None,
    ) -> str:
        """
        Mint (or look up, in deterministic mode) a token for a single
        known value directly, bypassing detection entirely. Useful
        when a caller already knows a value is sensitive (e.g. a
        specific database column) and just wants it tokenized.
        """
        if not value:
            raise ValidationError("value cannot be empty")
        if not entity_type:
            raise ValidationError("entity_type cannot be empty")
        tenant_id = self._resolve_tenant(tenant_id)

        synthetic_entity = Entity(
            entity_type=entity_type,
            value=value,
            start=0,
            end=len(value),
            score=1.0,
            detector="manual",
        )
        return self._tokenizer.mint(synthetic_entity, tenant_id)

    def detokenize(self, token: str, tenant_id: Optional[str] = None) -> str:
        """Resolve a single token back to its original value. Raises `TokenNotFoundError` if unknown."""
        tenant_id = self._resolve_tenant(tenant_id)
        return self._tokenizer.resolve(token, tenant_id)

    # -- validation (public) -------------------------------------------------

    def validate(self, text: str) -> Dict[str, Any]:
        """
        Lightweight check for whether `text` contains any detectable
        PII, without performing masking. Returns a summary dict rather
        than a full `DetectionResult` since this is meant for quick
        pass/fail style checks (e.g. "does this outbound message need
        review before sending?").
        """
        detection = self.detect(text)
        return {
            "has_pii": len(detection.entities) > 0,
            "entity_count": len(detection.entities),
            "entity_types": detection.entity_types_found(),
            "elapsed_ms": detection.elapsed_ms,
        }

    # -- token management -----------------------------------------------------

    def list_tokens(
        self,
        tenant_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[TokenRecord]:
        """List persisted token mappings for a tenant, optionally filtered by entity type."""
        tenant_id = self._resolve_tenant(tenant_id)
        return self._storage.search(tenant_id, entity_type=entity_type, limit=limit)

    def delete_token(self, token: str, tenant_id: Optional[str] = None) -> bool:
        """Delete a single token mapping. Returns True if a mapping was actually removed."""
        tenant_id = self._resolve_tenant(tenant_id)
        deleted = self._storage.delete_mapping(token, tenant_id)
        if deleted:
            self._cache.token_cache.invalidate((tenant_id, token))
        return deleted

    def clear_tenant(self, tenant_id: Optional[str] = None) -> int:
        """Delete every token mapping for a tenant. Returns the number of rows removed."""
        tenant_id = self._resolve_tenant(tenant_id)
        count = self._storage.clear(tenant_id)
        self._cache.clear_all()
        return count

    # -- stats / introspection ----------------------------------------------

    def stats(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """Return operational stats: token counts, cache hit rates, active config."""
        tenant_id = self._resolve_tenant(tenant_id)
        return {
            "tenant_id": tenant_id,
            "token_count": self._storage.count(tenant_id),
            "cache": self._cache.stats(),
            "enabled_detectors": self.config.detector.enabled_detectors,
            "storage_backend": self.config.storage.backend,
            "default_masking_strategy": self.config.masking.default_strategy,
        }

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Release underlying resources (storage connections)."""
        self._storage.close()

    def __enter__(self) -> "PIIService":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()