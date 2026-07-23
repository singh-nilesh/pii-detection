"""
Masking engine: converts detected entities into masked string
representations.

Each strategy is a small, independent function operating on a single
`Entity`; `MaskingEngine.apply_all` is the only piece that knows how to
splice multiple entities' replacements back into the original text
without corrupting offsets. The masking engine has no knowledge of how
entities were *detected* (it only sees `Entity` objects) and, for the
"tokenize" strategy, delegates actual token minting to whatever
`TokenizationEngine` it's given — it never talks to storage directly.

Supported strategies (`MaskingConfig.default_strategy` /
`strategy_overrides`):
    redact              -> "*" * len(value)  (or custom redact_char)
    replace             -> literal label, e.g. "<PERSON>"
    tokenize            -> reversible "[ENTITY_TYPE_00001]" style token
    hash                -> stable one-way hash of the value
    partial             -> keep the last N characters, mask the rest
    format_preserving   -> keep punctuation/spacing, mask alphanumerics
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional, Protocol

from piiservice.config import MaskingConfig
from piiservice.exceptions import ValidationError
from piiservice.models import Entity, MaskResult


class TokenMinter(Protocol):
    """
    The masking engine only needs one thing from the tokenization
    engine: "give me a token string for this value". Expressed as a
    `Protocol` so `masking.py` has zero import-time dependency on
    `tokenization.py` (avoids a circular import, and keeps masking
    strategies unit-testable with a trivial stub).
    """

    def mint(self, entity: Entity, tenant_id: str) -> str:
        ...


@dataclass
class _Replacement:
    start: int
    end: int
    text: str


# ---------------------------------------------------------------------------
# Individual strategies
# ---------------------------------------------------------------------------


def _redact(entity: Entity, config: MaskingConfig) -> str:
    return config.redact_char * len(entity.value)


def _replace(entity: Entity, config: MaskingConfig) -> str:
    label = config.replace_labels.get(entity.entity_type)
    if label:
        return label
    return f"<{entity.entity_type}>"


def _hash(entity: Entity, config: MaskingConfig) -> str:
    digest = hashlib.sha256((config.hash_salt + entity.value).encode("utf-8")).hexdigest()
    return f"<{entity.entity_type}_{digest[:12]}>"


def _partial(entity: Entity, config: MaskingConfig) -> str:
    value = entity.value
    reveal = config.partial_reveal_chars
    if reveal <= 0 or reveal >= len(value):
        return config.redact_char * len(value)
    masked_len = len(value) - reveal
    return (config.redact_char * masked_len) + value[-reveal:]


def _format_preserving(entity: Entity, config: MaskingConfig) -> str:
    """
    Mask alphanumeric characters but preserve punctuation/whitespace
    layout — e.g. "212-555-5555" -> "***-***-****", useful when
    downstream systems validate the *shape* of a field.
    """
    return re.sub(r"[A-Za-z0-9]", config.redact_char, entity.value)


_STRATEGY_FUNCS = {
    "redact": _redact,
    "replace": _replace,
    "hash": _hash,
    "partial": _partial,
    "format_preserving": _format_preserving,
    # "tokenize" is handled separately in MaskingEngine since it needs
    # the TokenMinter, not just the entity + config.
}


class MaskingEngine:
    """
    Applies masking strategies to a text's detected entities and
    produces the final masked string.

    `token_minter` is optional: if no entity ever resolves to the
    "tokenize" strategy, it's never called (useful for pure
    redact/replace/hash pipelines that have no need for a
    tokenization/storage layer at all).
    """

    def __init__(self, config: MaskingConfig, token_minter: Optional[TokenMinter] = None) -> None:
        self._config = config
        self._token_minter = token_minter

    def apply_all(self, text: str, entities: List[Entity], tenant_id: str) -> MaskResult:
        if not entities:
            return MaskResult(
                original_text=text,
                masked_text=text,
                entities=[],
                tenant_id=tenant_id,
                tokens_created=[],
            )

        # Entities are assumed non-overlapping and sorted by start
        # (guaranteed by DetectionPipeline / ConflictResolver), but we
        # defend against out-of-order input defensively rather than
        # trusting caller discipline blindly.
        ordered = sorted(entities, key=lambda e: e.start)
        self._validate_no_overlap(ordered, text)

        replacements: List[_Replacement] = []
        tokens_created: List[str] = []

        for entity in ordered:
            strategy = self._config.strategy_for(entity.entity_type)
            replacement_text = self._apply_one(entity, strategy, tenant_id)
            if strategy == "tokenize":
                tokens_created.append(replacement_text)
            replacements.append(_Replacement(entity.start, entity.end, replacement_text))

        masked_text = self._splice(text, replacements)

        return MaskResult(
            original_text=text,
            masked_text=masked_text,
            entities=ordered,
            tenant_id=tenant_id,
            tokens_created=tokens_created,
        )

    def _apply_one(self, entity: Entity, strategy: str, tenant_id: str) -> str:
        if strategy == "tokenize":
            if self._token_minter is None:
                raise ValidationError(
                    f"Strategy 'tokenize' requested for {entity.entity_type!r} but no "
                    f"TokenMinter was provided to MaskingEngine"
                )
            return self._token_minter.mint(entity, tenant_id)
        func = _STRATEGY_FUNCS.get(strategy)
        if func is None:
            raise ValidationError(f"Unknown masking strategy: {strategy!r}")
        return func(entity, self._config)

    @staticmethod
    def _validate_no_overlap(ordered: List[Entity], text: str) -> None:
        for i in range(len(ordered) - 1):
            if ordered[i].end > ordered[i + 1].start:
                raise ValidationError(
                    f"Overlapping entities passed to MaskingEngine: "
                    f"{ordered[i]!r} overlaps {ordered[i + 1]!r}"
                )
        for e in ordered:
            if not (0 <= e.start <= e.end <= len(text)):
                raise ValidationError(f"Entity span out of bounds for text: {e!r}")

    @staticmethod
    def _splice(text: str, replacements: List[_Replacement]) -> str:
        pieces: List[str] = []
        cursor = 0
        for r in replacements:
            pieces.append(text[cursor : r.start])
            pieces.append(r.text)
            cursor = r.end
        pieces.append(text[cursor:])
        return "".join(pieces)