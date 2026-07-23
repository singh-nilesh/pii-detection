"""
Detection engines.

Every detector implements `BaseDetector.detect(text, entity_types) ->
List[Entity]`. `PIIService` never talks to these directly; it goes
through `DetectionPipeline` (pipeline.py), which runs whichever
detectors are enabled, merges their candidate entities, and resolves
conflicts.

Detectors kept in one file per project scope ("detectors code in one
file"). Each class is self-contained and can be tested / used
independently of the others.

Included:
    - RegexDetector       : built-in + custom regex pattern matching
    - DictionaryDetector   : exact (case-insensitive) literal lookups
    - FuzzyDetector        : RapidFuzz approximate matching against a
                             dictionary of known sensitive values
    - PresidioDetector     : wraps Microsoft Presidio's AnalyzerEngine

Presidio and RapidFuzz are optional, lazily-imported dependencies:
if they aren't installed, `PresidioDetector` / `FuzzyDetector` raise a
clear `DetectorError` only when actually invoked (not at import time),
so the rest of the package works fine without them installed and
`DetectorConfig.enabled_detectors` fully controls what actually runs.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from piiservice.config import DetectorConfig
from piiservice.exceptions import DetectorError
from piiservice.models import Entity

# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class BaseDetector(ABC):
    """Common interface every detector implements."""

    name: str = "base"

    @abstractmethod
    def detect(self, text: str, entity_types: List[str]) -> List[Entity]:
        """Return candidate entities found in `text` restricted to `entity_types`."""

    def supports(self, entity_type: str) -> bool:
        """Override if a detector only ever supports a fixed entity set."""
        return True


# ---------------------------------------------------------------------------
# Regex detector
# ---------------------------------------------------------------------------

# Built-in patterns for common structured PII. Kept intentionally
# conservative (favoring precision) since these run first in the
# default pipeline order and cheaply catch the highest-confidence,
# most standardized entity types before any NLP model is invoked.
_BUILTIN_PATTERNS: Dict[str, List[str]] = {
    "EMAIL_ADDRESS": [
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    ],
    "PHONE_NUMBER": [
        r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    ],
    "CREDIT_CARD": [
        r"\b(?:\d[ -]*?){13,19}\b",
    ],
    "US_SSN": [
        r"\b\d{3}-\d{2}-\d{4}\b",
    ],
    "IBAN_CODE": [
        r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b",
    ],
    "IP_ADDRESS": [
        r"\b(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\b",
    ],
    "URL": [
        r"\bhttps?://[^\s<>\"']+\b",
    ],
    "US_PASSPORT": [
        r"\b[A-Z]\d{8}\b",
    ],
    "CRYPTO": [
        r"\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,39}\b",
    ],
}

# Simple Luhn check keeps the (deliberately loose) CREDIT_CARD regex
# from flagging arbitrary 13-19 digit runs (e.g. long invoice or
# tracking numbers) as false positives.
def _luhn_valid(digits: str) -> bool:
    digits = re.sub(r"\D", "", digits)
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class RegexDetector(BaseDetector):
    """
    Pattern-based detector for structured PII (emails, phone numbers,
    credit cards, SSNs, IPs, URLs, ...).

    Confidence is fixed per entity type rather than computed, since a
    regex match either fires or doesn't; scores are calibrated so
    well-anchored formats (SSN, email) score higher than looser ones
    (phone numbers, which have many valid international formats).
    """

    name = "regex"

    _DEFAULT_SCORES: Dict[str, float] = {
        "EMAIL_ADDRESS": 0.95,
        "US_SSN": 0.9,
        "CREDIT_CARD": 0.9,
        "IBAN_CODE": 0.85,
        "IP_ADDRESS": 0.75,
        "PHONE_NUMBER": 0.6,
        "URL": 0.9,
        "US_PASSPORT": 0.55,
        "CRYPTO": 0.6,
    }

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._patterns: Dict[str, List[re.Pattern]] = {}
        merged: Dict[str, List[str]] = {
            k: list(v) for k, v in _BUILTIN_PATTERNS.items()
        }
        for entity_type, patterns in config.custom_regex_patterns.items():
            merged.setdefault(entity_type, [])
            merged[entity_type].extend(patterns)
        for entity_type, patterns in merged.items():
            compiled = []
            for p in patterns:
                try:
                    compiled.append(re.compile(p))
                except re.error as exc:
                    raise DetectorError(
                        self.name, ValueError(f"Bad regex for {entity_type}: {p!r} ({exc})")
                    )
            self._patterns[entity_type] = compiled

    def supports(self, entity_type: str) -> bool:
        return entity_type in self._patterns

    def detect(self, text: str, entity_types: List[str]) -> List[Entity]:
        results: List[Entity] = []
        for entity_type in entity_types:
            patterns = self._patterns.get(entity_type)
            if not patterns:
                continue
            score = self._DEFAULT_SCORES.get(entity_type, 0.7)
            for pattern in patterns:
                for match in pattern.finditer(text):
                    value = match.group(0)
                    if entity_type == "CREDIT_CARD" and not _luhn_valid(value):
                        continue
                    results.append(
                        Entity(
                            entity_type=entity_type,
                            value=value,
                            start=match.start(),
                            end=match.end(),
                            score=score,
                            detector=self.name,
                        )
                    )
        return results


# ---------------------------------------------------------------------------
# Dictionary detector
# ---------------------------------------------------------------------------


class DictionaryDetector(BaseDetector):
    """
    Exact, case-insensitive literal-value matching against a
    configured dictionary (e.g. known employee names, customer IDs,
    internal project codenames) — anything a regex can't describe but
    that's known in advance.

    Multi-word entries are matched as whole phrases; single-word
    entries are matched at word boundaries so e.g. "Al" doesn't match
    inside "Alpha".
    """

    name = "dictionary"

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._compiled: Dict[str, List[re.Pattern]] = {}
        for entity_type, values in config.dictionary_entries.items():
            patterns = []
            for value in values:
                if not value:
                    continue
                patterns.append(
                    re.compile(r"\b" + re.escape(value) + r"\b", re.IGNORECASE)
                )
            self._compiled[entity_type] = patterns

    def supports(self, entity_type: str) -> bool:
        return entity_type in self._compiled

    def detect(self, text: str, entity_types: List[str]) -> List[Entity]:
        results: List[Entity] = []
        for entity_type in entity_types:
            patterns = self._compiled.get(entity_type)
            if not patterns:
                continue
            for pattern in patterns:
                for match in pattern.finditer(text):
                    results.append(
                        Entity(
                            entity_type=entity_type,
                            value=match.group(0),
                            start=match.start(),
                            end=match.end(),
                            score=0.99,  # exact known-value match: highest confidence
                            detector=self.name,
                        )
                    )
        return results


# ---------------------------------------------------------------------------
# Fuzzy detector (RapidFuzz)
# ---------------------------------------------------------------------------


class FuzzyDetector(BaseDetector):
    """
    Approximate-matching detector for misspellings or near-matches of
    known sensitive values, using RapidFuzz. Complements
    `DictionaryDetector` (exact match) by catching typos, OCR errors,
    or minor formatting drift in otherwise-known values.

    Implementation note: RapidFuzz doesn't do span-finding in free
    text on its own, so this detector uses a sliding window over
    word-level n-grams sized to each dictionary entry's word count,
    which keeps it CPU-cheap for reasonably small dictionaries.
    """

    name = "fuzzy"

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._entries: Dict[str, List[str]] = {
            k: list(v) for k, v in config.dictionary_entries.items()
        }
        self._threshold = config.fuzzy_threshold
        self._fuzz = None  # lazily imported

    def _ensure_rapidfuzz(self):
        if self._fuzz is None:
            try:
                from rapidfuzz import fuzz  # noqa: PLC0415
            except ImportError as exc:
                raise DetectorError(
                    self.name,
                    ImportError(
                        "rapidfuzz is not installed; install with `pip install rapidfuzz` "
                        "or remove 'fuzzy' from DetectorConfig.enabled_detectors"
                    ),
                ) from exc
            self._fuzz = fuzz
        return self._fuzz

    def supports(self, entity_type: str) -> bool:
        return entity_type in self._entries

    def detect(self, text: str, entity_types: List[str]) -> List[Entity]:
        fuzz = self._ensure_rapidfuzz()
        results: List[Entity] = []
        # Precompute word spans once per call.
        word_spans = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        if not word_spans:
            return results

        for entity_type in entity_types:
            candidates = self._entries.get(entity_type)
            if not candidates:
                continue
            for candidate in candidates:
                n_words = len(candidate.split())
                if n_words <= 0:
                    continue
                for i in range(len(word_spans) - n_words + 1):
                    window_words = word_spans[i : i + n_words]
                    window_text = " ".join(w[0] for w in window_words)
                    similarity = fuzz.ratio(window_text.lower(), candidate.lower())
                    if similarity >= self._threshold:
                        start = window_words[0][1]
                        end = window_words[-1][2]
                        results.append(
                            Entity(
                                entity_type=entity_type,
                                value=text[start:end],
                                start=start,
                                end=end,
                                score=min(0.98, similarity / 100.0),
                                detector=self.name,
                                metadata={"matched_against": candidate, "similarity": similarity},
                            )
                        )
        return results


# ---------------------------------------------------------------------------
# Presidio detector
# ---------------------------------------------------------------------------


class PresidioDetector(BaseDetector):
    """
    Wraps Microsoft Presidio's `AnalyzerEngine` (see
    https://presidio.dataprivacystack.org/analyzer/) as a `BaseDetector`.

    Presidio brings its own regex + NLP (spaCy) recognizer ensemble, so
    when both "regex"/"dictionary" and "presidio" are enabled together
    there will be some overlap by design — `ConflictResolver`
    (pipeline.py) is what decides which candidate wins for a given
    span, typically by highest score.

    The underlying `AnalyzerEngine` is expensive to construct (it loads
    a spaCy model), so it's built lazily on first `detect()` call and
    cached on the instance — not at import time or `__init__`, keeping
    `DetectorConfig` and `PIIService()` construction itself fast even
    when "presidio" is in `enabled_detectors` but never actually called.
    """

    name = "presidio"

    # Presidio's default entity vocabulary overlaps with, but isn't
    # identical to, DEFAULT_ENTITY_TYPES. This maps our canonical names
    # to Presidio's; entity types not listed here are passed through
    # unchanged (Presidio will simply return nothing for unknown ones).
    _ENTITY_MAP: Dict[str, str] = {
        "PERSON": "PERSON",
        "EMAIL_ADDRESS": "EMAIL_ADDRESS",
        "PHONE_NUMBER": "PHONE_NUMBER",
        "CREDIT_CARD": "CREDIT_CARD",
        "US_SSN": "US_SSN",
        "IBAN_CODE": "IBAN_CODE",
        "IP_ADDRESS": "IP_ADDRESS",
        "LOCATION": "LOCATION",
        "DATE_TIME": "DATE_TIME",
        "URL": "URL",
        "US_PASSPORT": "US_PASSPORT",
        "US_DRIVER_LICENSE": "US_DRIVER_LICENSE",
        "MEDICAL_LICENSE": "MEDICAL_LICENSE",
        "CRYPTO": "CRYPTO",
        "NRP": "NRP",
        "ORGANIZATION": "ORGANIZATION",
    }

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._engine: Optional[Any] = None
        self._reverse_map = {v: k for k, v in self._ENTITY_MAP.items()}

    def _ensure_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            from presidio_analyzer import AnalyzerEngine  # noqa: PLC0415
            from presidio_analyzer.nlp_engine import NlpEngineProvider  # noqa: PLC0415
        except ImportError as exc:
            raise DetectorError(
                self.name,
                ImportError(
                    "presidio-analyzer (and spaCy) is not installed; install with "
                    "`pip install presidio-analyzer spacy` and download a spaCy model, "
                    "e.g. `python -m spacy download en_core_web_sm`, or remove "
                    "'presidio' from DetectorConfig.enabled_detectors"
                ),
            ) from exc

        try:
            nlp_configuration = {
                "nlp_engine_name": "spacy",
                "models": [
                    {"lang_code": self._config.language, "model_name": self._config.presidio_model}
                ],
            }
            provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
            nlp_engine = provider.create_engine()
            self._engine = AnalyzerEngine(
                nlp_engine=nlp_engine,
                supported_languages=[self._config.language],
            )
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(self.name, exc) from exc
        return self._engine

    def supports(self, entity_type: str) -> bool:
        return entity_type in self._ENTITY_MAP

    def detect(self, text: str, entity_types: List[str]) -> List[Entity]:
        presidio_entities = [
            self._ENTITY_MAP[et] for et in entity_types if et in self._ENTITY_MAP
        ]
        if not presidio_entities:
            return []

        engine = self._ensure_engine()
        try:
            raw_results = engine.analyze(
                text=text,
                entities=presidio_entities,
                language=self._config.language,
            )
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(self.name, exc) from exc

        results: List[Entity] = []
        for r in raw_results:
            canonical_type = self._reverse_map.get(r.entity_type, r.entity_type)
            results.append(
                Entity(
                    entity_type=canonical_type,
                    value=text[r.start : r.end],
                    start=r.start,
                    end=r.end,
                    score=float(r.score),
                    detector=self.name,
                    metadata={"presidio_entity_type": r.entity_type},
                )
            )
        return results


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_DETECTOR_CLASSES: Dict[str, type] = {
    "regex": RegexDetector,
    "dictionary": DictionaryDetector,
    "fuzzy": FuzzyDetector,
    "presidio": PresidioDetector,
}


def create_detector(name: str, config: DetectorConfig) -> BaseDetector:
    """Factory mapping a detector name (from `DetectorConfig.enabled_detectors`) to an instance."""
    cls = _DETECTOR_CLASSES.get(name)
    if cls is None:
        raise DetectorError(
            name, ValueError(f"Unknown detector {name!r}; available: {sorted(_DETECTOR_CLASSES)}")
        )
    return cls(config)
