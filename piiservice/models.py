"""
Core data model classes shared across the detection, masking, and
tokenization layers.

These are plain dataclasses (no behavior beyond simple helpers) so
they're cheap to construct, easy to serialize, and safe to pass across
whatever transport eventually wraps `PIIService` (MCP, FastAPI, CLI,
worker queue, ...).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Entity:
    """
    A single detected PII entity within a piece of text.

    start/end are character offsets into the original text (Python
    slice semantics: text[start:end] == value). Immutable and hashable
    so entities can be safely deduplicated and used as dict/set keys
    during conflict resolution.
    """

    entity_type: str
    value: str
    start: int
    end: int
    score: float
    detector: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def overlaps(self, other: "Entity") -> bool:
        """True if this entity's span overlaps `other`'s span at all."""
        return self.start < other.end and other.start < self.end

    def span_length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "value": self.value,
            "start": self.start,
            "end": self.end,
            "score": self.score,
            "detector": self.detector,
            "metadata": dict(self.metadata),
        }


@dataclass
class DetectionResult:
    """Output of `PIIService.detect(...)` / the Detection Engine."""

    text: str
    entities: List[Entity]
    tenant_id: str
    elapsed_ms: float = 0.0

    def entity_types_found(self) -> List[str]:
        return sorted({e.entity_type for e in self.entities})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "tenant_id": self.tenant_id,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class MaskResult:
    """Output of `PIIService.mask(...)`."""

    original_text: str
    masked_text: str
    entities: List[Entity]
    tenant_id: str
    tokens_created: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "masked_text": self.masked_text,
            "entities": [e.to_dict() for e in self.entities],
            "tenant_id": self.tenant_id,
            "tokens_created": list(self.tokens_created),
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class TokenRecord:
    """
    A persisted token -> original-value mapping, as stored by a
    `StorageBackend`. This is the row shape every backend must be able
    to save/load/delete, regardless of underlying engine.
    """

    token: str
    original_value: str
    entity_type: str
    tenant_id: str
    created_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        now = time.time() if now is None else now
        return now >= self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenRecord":
        return cls(**data)