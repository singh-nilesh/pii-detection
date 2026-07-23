"""
Detection pipeline: runs the configured detectors, merges their
candidate entities, resolves overlapping spans, and returns a single
unified, sorted list of entities.

This is the "Detection Pipeline" box from the architecture doc — it
sits between the individual `BaseDetector` implementations
(detectors.py) and `PIIService`, and is the only thing in the package
that knows how to reconcile multiple detectors' opinions about the
same span of text.
"""

from __future__ import annotations

import logging
from typing import List

from piiservice.config import DetectorConfig
from piiservice.detectors import BaseDetector, create_detector
from piiservice.exceptions import DetectorError
from piiservice.models import Entity

logger = logging.getLogger("piiservice.pipeline")


class ConflictResolver:
    """
    Resolves overlapping entity spans down to a non-overlapping set.

    Strategies (see `DetectorConfig.conflict_resolution`):
        highest_score   - keep whichever overlapping candidate has the
                           highest confidence score (ties broken by
                           longer span, then by earlier detector order)
        longest_span     - keep whichever overlapping candidate covers
                           the most characters (ties broken by score)
        first_detector   - keep whichever candidate came from the
                           detector that appears earliest in
                           `enabled_detectors`
    """

    def __init__(self, strategy: str, detector_order: List[str]) -> None:
        self._strategy = strategy
        self._detector_priority = {name: i for i, name in enumerate(detector_order)}

    def resolve(self, entities: List[Entity]) -> List[Entity]:
        if not entities:
            return []

        # Sort so that, when we sweep left-to-right, the "best" candidate
        # among a cluster of overlapping spans is encountered first and
        # can suppress the rest.
        ordered = sorted(entities, key=self._sort_key)

        kept: List[Entity] = []
        for candidate in ordered:
            if any(candidate.overlaps(existing) for existing in kept):
                continue
            kept.append(candidate)

        return sorted(kept, key=lambda e: e.start)

    def _sort_key(self, entity: Entity):
        priority = self._detector_priority.get(entity.detector, len(self._detector_priority))
        if self._strategy == "highest_score":
            return (-entity.score, -entity.span_length(), priority)
        if self._strategy == "longest_span":
            return (-entity.span_length(), -entity.score, priority)
        if self._strategy == "first_detector":
            return (priority, -entity.score, -entity.span_length())
        # Should be unreachable: DetectorConfig.validate() already
        # constrains this, but fail safe rather than silently misbehave.
        raise ValueError(f"Unknown conflict_resolution strategy: {self._strategy!r}")


class DetectionPipeline:
    """
    Owns the set of active detectors and runs them all against a piece
    of text, producing a single merged, conflict-resolved entity list.

    Detector instances are constructed once (in `__init__`) and reused
    across every `run()` call, so expensive one-time setup (e.g.
    Presidio's spaCy model, lazily loaded on first use within
    `PresidioDetector`) only happens once per `PIIService` instance.
    """

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._detectors: List[BaseDetector] = [
            create_detector(name, config) for name in config.enabled_detectors
        ]
        self._resolver = ConflictResolver(
            strategy=config.conflict_resolution,
            detector_order=config.enabled_detectors,
        )

    def run(self, text: str) -> List[Entity]:
        """Run every enabled detector and return a merged, non-overlapping entity list."""
        all_candidates: List[Entity] = []

        for detector in self._detectors:
            applicable_types = [
                et for et in self._config.entity_types if detector.supports(et)
            ]
            if not applicable_types:
                continue
            try:
                candidates = detector.detect(text, applicable_types)
            except DetectorError:
                # A single failing detector (e.g. an optional dependency
                # missing) shouldn't take down the whole pipeline if
                # other detectors can still contribute; log and continue.
                logger.warning(
                    "Detector %r failed and was skipped for this call", detector.name,
                    exc_info=True,
                )
                continue
            all_candidates.extend(candidates)

        thresholded = [c for c in all_candidates if c.score >= self._config.score_threshold]
        return self._resolver.resolve(thresholded)