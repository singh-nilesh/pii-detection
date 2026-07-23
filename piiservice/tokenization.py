"""
Tokenization engine: mints reversible tokens for detected entities and
resolves tokens back to their original values.

This is the only piece of the library that talks to `StorageBackend`
for the purpose of reading/writing token <-> value mappings (the
caching layer wraps some of these calls, but the source of truth is
always storage). `MaskingEngine` depends on this only through the
narrow `TokenMinter` protocol, so the two can be tested and reasoned
about independently.

Token counters are namespaced per (tenant_id, entity_type) so that
"[PERSON_00001]" is meaningful and sequential within a tenant, even
though the sequence is actually derived from how many rows already
exist in storage for that tenant/entity_type — no in-memory counter
state is kept (which would break correctness across processes/restarts
sharing the same SQLite file).
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from typing import Dict, Optional, Tuple

from piiservice.caching import CacheManager
from piiservice.config import TokenizationConfig
from piiservice.exceptions import TokenNotFoundError, ValidationError
from piiservice.models import Entity, TokenRecord
from piiservice.storage import StorageBackend

_TOKEN_PATTERN_CACHE: Dict[str, re.Pattern] = {}


class TokenizationEngine:
    """
    Implements the `TokenMinter` protocol (`mint`) plus the reverse
    direction (`resolve`) needed for de-tokenization.

    A per-(tenant, entity_type) lock serializes counter allocation for
    non-deterministic mode so concurrent callers within one process
    can't race onto the same counter value; SQLite's own transactional
    guarantees (`INSERT ... ON CONFLICT`) plus this lock together keep
    "[PERSON_00001]" style tokens collision-free even for multi-user
    concurrency within a shared backend, and PRIMARY KEY (tenant_id,
    token) at the storage layer guarantees no two rows can ever share a
    token even if a race were somehow missed.
    """

    def __init__(
        self,
        config: TokenizationConfig,
        storage: StorageBackend,
        cache: Optional[CacheManager] = None,
    ) -> None:
        self._config = config
        self._storage = storage
        self._cache = cache
        self._counter_locks: Dict[Tuple[str, str], threading.Lock] = {}
        self._counter_locks_guard = threading.Lock()

    def _lock_for(self, tenant_id: str, entity_type: str) -> threading.Lock:
        key = (tenant_id, entity_type)
        with self._counter_locks_guard:
            if key not in self._counter_locks:
                self._counter_locks[key] = threading.Lock()
            return self._counter_locks[key]

    # -- minting -------------------------------------------------------------

    def mint(self, entity: Entity, tenant_id: str) -> str:
        """
        Return a token for `entity.value`, creating and persisting a
        new mapping if one doesn't already exist (or always creating a
        fresh one, if `TokenizationConfig.deterministic` is False).
        """
        if self._config.deterministic:
            existing = self._lookup_by_value(entity.value, entity.entity_type, tenant_id)
            if existing is not None:
                return existing.token

        with self._lock_for(tenant_id, entity.entity_type):
            # Re-check inside the lock in deterministic mode: another
            # thread may have minted a token for this exact value while
            # we were waiting.
            if self._config.deterministic:
                existing = self._lookup_by_value(entity.value, entity.entity_type, tenant_id)
                if existing is not None:
                    return existing.token

            token = self._generate_token(entity.entity_type, tenant_id)
            expires_at = None
            if self._config.token_ttl_seconds is not None:
                expires_at = time.time() + self._config.token_ttl_seconds

            record = TokenRecord(
                token=token,
                original_value=entity.value,
                entity_type=entity.entity_type,
                tenant_id=tenant_id,
                expires_at=expires_at,
                metadata={"detector": entity.detector, "score": entity.score},
            )
            self._storage.save_mapping(record)
            if self._cache is not None:
                self._cache.token_cache.set((tenant_id, token), record)
            return token

    def _generate_token(self, entity_type: str, tenant_id: str) -> str:
        if "{counter" in self._config.token_format:
            counter = self._storage.count(tenant_id) + 1
            # Guard against the (rare) case a prior row already used
            # this exact counter value, e.g. after manual data
            # manipulation or a restored backup with gaps.
            while True:
                candidate = self._config.token_format.format(
                    entity_type=entity_type, counter=counter
                )
                if not self._storage.exists(candidate, tenant_id):
                    return candidate
                counter += 1
        else:
            # {hash}-based format: derive a short, stable digest from a
            # nonce so repeated calls for *different* values don't
            # collide, while still keeping the token short.
            nonce = f"{entity_type}:{tenant_id}:{time.time_ns()}"
            digest = hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:10]
            return self._config.token_format.format(entity_type=entity_type, hash=digest)

    # -- lookup ---------------------------------------------------------------

    def _lookup_by_value(
        self, value: str, entity_type: str, tenant_id: str
    ) -> Optional[TokenRecord]:
        return self._storage.get_mapping_by_value(value, entity_type, tenant_id)

    def resolve(self, token: str, tenant_id: str) -> str:
        """Return the original value for `token`, or raise `TokenNotFoundError`."""
        if self._cache is not None:
            cached = self._cache.token_cache.get((tenant_id, token))
            # A cached record can go stale purely by the passage of time
            # (TTL expiry), unlike other cache invalidation here which is
            # event-driven (delete/clear). So even on a cache hit, expiry
            # must be re-checked rather than trusting the cached snapshot.
            if cached is not None:
                if not cached.is_expired():
                    return cached.original_value
                self._cache.token_cache.invalidate((tenant_id, token))

        record = self._storage.get_mapping(token, tenant_id)
        if record is None:
            raise TokenNotFoundError(token, tenant_id)

        if self._cache is not None:
            self._cache.token_cache.set((tenant_id, token), record)
        return record.original_value

    def unmask(self, masked_text: str, tenant_id: str, strict: bool = False) -> str:
        """
        Replace every recognizable token in `masked_text` with its
        original value.

        strict=True raises `TokenNotFoundError` on the first
        unresolvable token; strict=False (default) leaves unresolvable
        tokens in place untouched, which is usually the safer default
        for partially-tokenized or mixed-strategy text (e.g. text that
        also contains "redact"-strategy entities with no token to
        resolve at all).
        """
        pattern = self._token_scan_pattern()

        def _replace(match: "re.Match[str]") -> str:
            token = match.group(0)
            try:
                return self.resolve(token, tenant_id)
            except TokenNotFoundError:
                if strict:
                    raise
                return token

        return pattern.sub(_replace, masked_text)

    def _token_scan_pattern(self) -> "re.Pattern[str]":
        """
        Build (and cache) a regex that matches this config's token
        shape generically, e.g. turning
        "[{entity_type}_{counter:05d}]" into a pattern matching
        "[ANYTHING_12345]" so `unmask` can find tokens without knowing
        every entity type up front.
        """
        fmt = self._config.token_format
        cached = _TOKEN_PATTERN_CACHE.get(fmt)
        if cached is not None:
            return cached

        # Escape the literal parts of the format string, then swap the
        # placeholders for permissive character classes.
        placeholder_re = re.compile(r"\{(entity_type|counter[^}]*|hash[^}]*)\}")
        pieces = []
        last_end = 0
        for m in placeholder_re.finditer(fmt):
            pieces.append(re.escape(fmt[last_end : m.start()]))
            field = m.group(1)
            if field.startswith("entity_type"):
                pieces.append(r"[A-Z0-9_]+")
            elif field.startswith("counter"):
                pieces.append(r"\d+")
            elif field.startswith("hash"):
                pieces.append(r"[0-9a-fA-F]+")
            last_end = m.end()
        pieces.append(re.escape(fmt[last_end:]))
        pattern = re.compile("".join(pieces))
        _TOKEN_PATTERN_CACHE[fmt] = pattern
        return pattern