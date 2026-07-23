"""
Test suite for piiservice.

Uses only the stdlib `unittest` (no pytest dependency) so tests run
with nothing beyond the core package installed. Tests that need
"presidio", "fuzzy", or "yaml" are skipped automatically if those
optional dependencies aren't present, via `unittest.skipUnless`.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import time
import unittest

from piiservice import PIIConfig, PIIService
from piiservice.config import (
    DetectorConfig,
    MaskingConfig,
    StorageConfig,
    TokenizationConfig,
)
from piiservice.exceptions import (
    ConfigurationError,
    TokenNotFoundError,
    ValidationError,
)
from piiservice.models import Entity, TokenRecord
from piiservice.storage import SQLiteStorageBackend

HAS_PRESIDIO = importlib.util.find_spec("presidio_analyzer") is not None
HAS_RAPIDFUZZ = importlib.util.find_spec("rapidfuzz") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig(unittest.TestCase):
    def test_defaults_are_valid(self):
        PIIConfig().validate()

    def test_from_dict(self):
        cfg = PIIConfig.from_dict(
            {
                "detector": {"enabled_detectors": ["regex"], "score_threshold": 0.5},
                "masking": {"default_strategy": "redact"},
                "storage": {"sqlite_path": ":memory:"},
            }
        )
        self.assertEqual(cfg.detector.enabled_detectors, ["regex"])
        self.assertEqual(cfg.detector.score_threshold, 0.5)
        self.assertEqual(cfg.masking.default_strategy, "redact")

    def test_from_dict_rejects_unknown_field(self):
        with self.assertRaises(ConfigurationError):
            PIIConfig.from_dict({"detector": {"not_a_real_field": 1}})

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ConfigurationError):
            PIIConfig.from_dict({"detector": {"score_threshold": 5.0}})

    def test_invalid_strategy_raises(self):
        with self.assertRaises(ConfigurationError):
            PIIConfig.from_dict({"masking": {"default_strategy": "not_a_strategy"}})

    def test_to_dict_round_trip(self):
        cfg = PIIConfig(detector=DetectorConfig(score_threshold=0.6))
        rebuilt = PIIConfig.from_dict(cfg.to_dict())
        self.assertEqual(rebuilt.detector.score_threshold, 0.6)

    def test_from_json_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"masking": {"default_strategy": "hash"}}, f)
            path = f.name
        try:
            cfg = PIIConfig.from_json(path)
            self.assertEqual(cfg.masking.default_strategy, "hash")
        finally:
            os.unlink(path)

    def test_from_json_missing_file(self):
        with self.assertRaises(ConfigurationError):
            PIIConfig.from_json("/nonexistent/path/config.json")

    @unittest.skipUnless(HAS_YAML, "pyyaml not installed")
    def test_from_yaml_file(self):
        content = "detector:\n  enabled_detectors: [regex]\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            cfg = PIIConfig.from_yaml(path)
            self.assertEqual(cfg.detector.enabled_detectors, ["regex"])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class TestSQLiteStorage(unittest.TestCase):
    def setUp(self):
        self.backend = SQLiteStorageBackend(StorageConfig(sqlite_path=":memory:"))

    def tearDown(self):
        self.backend.close()

    def _record(self, **overrides) -> TokenRecord:
        base = dict(
            token="[PERSON_00001]",
            original_value="John Smith",
            entity_type="PERSON",
            tenant_id="t1",
        )
        base.update(overrides)
        return TokenRecord(**base)

    def test_save_and_get(self):
        self.backend.save_mapping(self._record())
        record = self.backend.get_mapping("[PERSON_00001]", "t1")
        self.assertIsNotNone(record)
        self.assertEqual(record.original_value, "John Smith")

    def test_get_missing_returns_none(self):
        self.assertIsNone(self.backend.get_mapping("[NOPE_00001]", "t1"))

    def test_get_by_value(self):
        self.backend.save_mapping(self._record())
        record = self.backend.get_mapping_by_value("John Smith", "PERSON", "t1")
        self.assertIsNotNone(record)
        self.assertEqual(record.token, "[PERSON_00001]")

    def test_tenant_isolation(self):
        self.backend.save_mapping(self._record(tenant_id="tenant_a"))
        self.assertIsNone(self.backend.get_mapping("[PERSON_00001]", "tenant_b"))
        self.assertIsNone(
            self.backend.get_mapping_by_value("John Smith", "PERSON", "tenant_b")
        )

    def test_delete(self):
        self.backend.save_mapping(self._record())
        self.assertTrue(self.backend.delete_mapping("[PERSON_00001]", "t1"))
        self.assertIsNone(self.backend.get_mapping("[PERSON_00001]", "t1"))
        self.assertFalse(self.backend.delete_mapping("[PERSON_00001]", "t1"))

    def test_exists(self):
        self.assertFalse(self.backend.exists("[PERSON_00001]", "t1"))
        self.backend.save_mapping(self._record())
        self.assertTrue(self.backend.exists("[PERSON_00001]", "t1"))

    def test_search(self):
        self.backend.save_mapping(self._record(token="[PERSON_00001]"))
        self.backend.save_mapping(
            self._record(token="[EMAIL_ADDRESS_00001]", entity_type="EMAIL_ADDRESS", original_value="a@b.com")
        )
        all_results = self.backend.search("t1")
        self.assertEqual(len(all_results), 2)
        filtered = self.backend.search("t1", entity_type="PERSON")
        self.assertEqual(len(filtered), 1)

    def test_count(self):
        self.assertEqual(self.backend.count("t1"), 0)
        self.backend.save_mapping(self._record())
        self.assertEqual(self.backend.count("t1"), 1)

    def test_clear_single_tenant(self):
        self.backend.save_mapping(self._record(tenant_id="a"))
        self.backend.save_mapping(self._record(tenant_id="b"))
        deleted = self.backend.clear(tenant_id="a")
        self.assertEqual(deleted, 1)
        self.assertEqual(self.backend.count("a"), 0)
        self.assertEqual(self.backend.count("b"), 1)

    def test_clear_all_tenants(self):
        self.backend.save_mapping(self._record(tenant_id="a"))
        self.backend.save_mapping(self._record(tenant_id="b"))
        deleted = self.backend.clear()
        self.assertEqual(deleted, 2)

    def test_expired_mapping_is_purged_on_read(self):
        expired = self._record(expires_at=time.time() - 10)
        self.backend.save_mapping(expired)
        self.assertIsNone(self.backend.get_mapping("[PERSON_00001]", "t1"))
        self.assertEqual(self.backend.count("t1"), 0)

    def test_upsert_overwrites(self):
        self.backend.save_mapping(self._record(original_value="First"))
        self.backend.save_mapping(self._record(original_value="Second"))
        record = self.backend.get_mapping("[PERSON_00001]", "t1")
        self.assertEqual(record.original_value, "Second")
        self.assertEqual(self.backend.count("t1"), 1)


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


class TestRegexDetector(unittest.TestCase):
    def setUp(self):
        from piiservice.detectors import RegexDetector

        self.config = DetectorConfig()
        self.detector = RegexDetector(self.config)

    def test_email(self):
        entities = self.detector.detect("contact me at a@b.com", ["EMAIL_ADDRESS"])
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].value, "a@b.com")

    def test_ssn(self):
        entities = self.detector.detect("SSN: 123-45-6789", ["US_SSN"])
        self.assertEqual(len(entities), 1)

    def test_credit_card_luhn_valid(self):
        entities = self.detector.detect("card 4532015112830366", ["CREDIT_CARD"])
        self.assertEqual(len(entities), 1)

    def test_credit_card_luhn_invalid_rejected(self):
        # 16 digits, but fails Luhn checksum -> should NOT be flagged
        entities = self.detector.detect("ref 1234567890123456", ["CREDIT_CARD"])
        self.assertEqual(len(entities), 0)

    def test_unsupported_entity_type_returns_nothing(self):
        entities = self.detector.detect("some text", ["PERSON"])
        self.assertEqual(entities, [])

    def test_custom_pattern(self):
        from piiservice.detectors import RegexDetector

        cfg = DetectorConfig(custom_regex_patterns={"EMPLOYEE_ID": [r"EMP-\d{4}"]})
        detector = RegexDetector(cfg)
        entities = detector.detect("employee EMP-1234 checked in", ["EMPLOYEE_ID"])
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].value, "EMP-1234")


class TestDictionaryDetector(unittest.TestCase):
    def test_exact_match_case_insensitive(self):
        from piiservice.detectors import DictionaryDetector

        cfg = DetectorConfig(dictionary_entries={"PERSON": ["John Smith"]})
        detector = DictionaryDetector(cfg)
        entities = detector.detect("contact john smith today", ["PERSON"])
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].value, "john smith")

    def test_word_boundary_respected(self):
        from piiservice.detectors import DictionaryDetector

        cfg = DetectorConfig(dictionary_entries={"PERSON": ["Al"]})
        detector = DictionaryDetector(cfg)
        entities = detector.detect("Alpha Centauri", ["PERSON"])
        self.assertEqual(len(entities), 0)


@unittest.skipUnless(HAS_RAPIDFUZZ, "rapidfuzz not installed")
class TestFuzzyDetector(unittest.TestCase):
    def test_close_misspelling_matches(self):
        from piiservice.detectors import FuzzyDetector

        cfg = DetectorConfig(
            dictionary_entries={"PERSON": ["John Smith"]}, fuzzy_threshold=80
        )
        detector = FuzzyDetector(cfg)
        entities = detector.detect("meeting with Jon Smyth tomorrow", ["PERSON"])
        self.assertEqual(len(entities), 1)

    def test_dissimilar_text_no_match(self):
        from piiservice.detectors import FuzzyDetector

        cfg = DetectorConfig(dictionary_entries={"PERSON": ["John Smith"]})
        detector = FuzzyDetector(cfg)
        entities = detector.detect("completely unrelated sentence here", ["PERSON"])
        self.assertEqual(len(entities), 0)


@unittest.skipUnless(HAS_PRESIDIO, "presidio-analyzer not installed")
class TestPresidioDetector(unittest.TestCase):
    def test_detects_email_and_person(self):
        from piiservice.detectors import PresidioDetector

        cfg = DetectorConfig()
        detector = PresidioDetector(cfg)
        entities = detector.detect(
            "My name is John Smith, email john@acme.com",
            ["PERSON", "EMAIL_ADDRESS"],
        )
        types_found = {e.entity_type for e in entities}
        self.assertIn("EMAIL_ADDRESS", types_found)


# ---------------------------------------------------------------------------
# Pipeline (conflict resolution)
# ---------------------------------------------------------------------------


class TestConflictResolver(unittest.TestCase):
    def test_highest_score_wins_overlap(self):
        from piiservice.pipeline import ConflictResolver

        resolver = ConflictResolver("highest_score", ["regex", "dictionary"])
        a = Entity("PERSON", "John", 0, 4, 0.5, "regex")
        b = Entity("PERSON", "John Smith", 0, 10, 0.9, "dictionary")
        resolved = resolver.resolve([a, b])
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].value, "John Smith")

    def test_non_overlapping_both_kept(self):
        from piiservice.pipeline import ConflictResolver

        resolver = ConflictResolver("highest_score", ["regex"])
        a = Entity("EMAIL_ADDRESS", "a@b.com", 0, 7, 0.9, "regex")
        b = Entity("PHONE_NUMBER", "555-1234", 20, 28, 0.6, "regex")
        resolved = resolver.resolve([a, b])
        self.assertEqual(len(resolved), 2)

    def test_longest_span_strategy(self):
        from piiservice.pipeline import ConflictResolver

        resolver = ConflictResolver("longest_span", ["regex"])
        a = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        b = Entity("PERSON", "John Smith", 0, 10, 0.5, "regex")
        resolved = resolver.resolve([a, b])
        self.assertEqual(resolved[0].value, "John Smith")

    def test_first_detector_strategy(self):
        from piiservice.pipeline import ConflictResolver

        resolver = ConflictResolver("first_detector", ["dictionary", "regex"])
        a = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        b = Entity("PERSON", "John Smith", 0, 10, 0.5, "dictionary")
        resolved = resolver.resolve([a, b])
        self.assertEqual(resolved[0].detector, "dictionary")


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------


class TestMaskingEngine(unittest.TestCase):
    def test_redact(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="redact"))
        entity = Entity("EMAIL_ADDRESS", "a@b.com", 11, 18, 0.9, "regex")
        result = engine.apply_all("contact me a@b.com", [entity], "t1")
        self.assertEqual(result.masked_text, "contact me *******")

    def test_replace_with_label(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(
            MaskingConfig(default_strategy="replace", replace_labels={"PERSON": "<NAME>"})
        )
        entity = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        result = engine.apply_all("John is here", [entity], "t1")
        self.assertEqual(result.masked_text, "<NAME> is here")

    def test_partial(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="partial", partial_reveal_chars=4))
        entity = Entity("CREDIT_CARD", "4532015112830366", 0, 16, 0.9, "regex")
        result = engine.apply_all("4532015112830366", [entity], "t1")
        self.assertEqual(result.masked_text, "************0366")

    def test_hash_is_deterministic(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="hash", hash_salt="pepper"))
        entity = Entity("EMAIL_ADDRESS", "a@b.com", 0, 7, 0.9, "regex")
        r1 = engine.apply_all("a@b.com", [entity], "t1")
        r2 = engine.apply_all("a@b.com", [entity], "t1")
        self.assertEqual(r1.masked_text, r2.masked_text)

    def test_format_preserving(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="format_preserving"))
        entity = Entity("PHONE_NUMBER", "212-555-5555", 0, 12, 0.9, "regex")
        result = engine.apply_all("212-555-5555", [entity], "t1")
        self.assertEqual(result.masked_text, "***-***-****")

    def test_tokenize_requires_minter(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="tokenize"), token_minter=None)
        entity = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        with self.assertRaises(ValidationError):
            engine.apply_all("John is here", [entity], "t1")

    def test_no_entities_returns_original(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig())
        result = engine.apply_all("nothing sensitive here", [], "t1")
        self.assertEqual(result.masked_text, "nothing sensitive here")

    def test_overlapping_entities_rejected(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(MaskingConfig(default_strategy="redact"))
        a = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        b = Entity("PERSON", "hn Sm", 2, 7, 0.9, "regex")
        with self.assertRaises(ValidationError):
            engine.apply_all("John Smith", [a, b], "t1")

    def test_per_type_override(self):
        from piiservice.masking import MaskingEngine

        engine = MaskingEngine(
            MaskingConfig(default_strategy="redact", strategy_overrides={"PERSON": "replace"})
        )
        a = Entity("PERSON", "John", 0, 4, 0.9, "regex")
        b = Entity("EMAIL_ADDRESS", "j@x.com", 5, 12, 0.9, "regex")
        result = engine.apply_all("John j@x.com", [a, b], "t1")
        self.assertEqual(result.masked_text, "<PERSON> *******")


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


class TestTokenizationEngine(unittest.TestCase):
    def setUp(self):
        from piiservice.caching import CacheManager
        from piiservice.config import CacheConfig
        from piiservice.tokenization import TokenizationEngine

        self.storage = SQLiteStorageBackend(StorageConfig(sqlite_path=":memory:"))
        self.cache = CacheManager(CacheConfig())
        self.engine = TokenizationEngine(TokenizationConfig(), self.storage, self.cache)

    def tearDown(self):
        self.storage.close()

    def _entity(self, value="a@b.com", entity_type="EMAIL_ADDRESS") -> Entity:
        return Entity(entity_type, value, 0, len(value), 0.9, "regex")

    def test_mint_and_resolve(self):
        token = self.engine.mint(self._entity(), "t1")
        self.assertTrue(token.startswith("[EMAIL_ADDRESS_"))
        self.assertEqual(self.engine.resolve(token, "t1"), "a@b.com")

    def test_deterministic_same_value_same_token(self):
        t1 = self.engine.mint(self._entity(), "t1")
        t2 = self.engine.mint(self._entity(), "t1")
        self.assertEqual(t1, t2)

    def test_non_deterministic_same_value_different_tokens(self):
        from piiservice.tokenization import TokenizationEngine

        engine = TokenizationEngine(
            TokenizationConfig(deterministic=False), self.storage, self.cache
        )
        t1 = engine.mint(self._entity(), "t1")
        t2 = engine.mint(self._entity(), "t1")
        self.assertNotEqual(t1, t2)

    def test_resolve_unknown_token_raises(self):
        with self.assertRaises(TokenNotFoundError):
            self.engine.resolve("[EMAIL_ADDRESS_99999]", "t1")

    def test_cross_tenant_resolve_fails(self):
        token = self.engine.mint(self._entity(value="alice-only@x.com"), "tenant_a")
        with self.assertRaises(TokenNotFoundError):
            self.engine.resolve(token, "tenant_b")

    def test_unmask_replaces_all_tokens(self):
        t1 = self.engine.mint(self._entity(value="a@b.com"), "t1")
        t2 = self.engine.mint(self._entity(value="c@d.com", entity_type="EMAIL_ADDRESS"), "t1")
        masked = f"emails: {t1} and {t2}"
        unmasked = self.engine.unmask(masked, "t1")
        self.assertEqual(unmasked, "emails: a@b.com and c@d.com")

    def test_unmask_non_strict_leaves_unknown_token(self):
        result = self.engine.unmask("token [EMAIL_ADDRESS_00099] here", "t1", strict=False)
        self.assertIn("[EMAIL_ADDRESS_00099]", result)

    def test_unmask_strict_raises_on_unknown_token(self):
        with self.assertRaises(TokenNotFoundError):
            self.engine.unmask("token [EMAIL_ADDRESS_00099] here", "t1", strict=True)

    def test_ttl_expiration(self):
        from piiservice.tokenization import TokenizationEngine

        engine = TokenizationEngine(
            TokenizationConfig(token_ttl_seconds=1), self.storage, self.cache
        )
        token = engine.mint(self._entity(value="ttl-test@x.com"), "t1")
        self.assertEqual(engine.resolve(token, "t1"), "ttl-test@x.com")
        time.sleep(1.2)
        with self.assertRaises(TokenNotFoundError):
            engine.resolve(token, "t1")

    def test_ttl_expiration_via_cache_hit_path(self):
        """Regression test: a cached (but expired) record must not be
        returned as if still valid."""
        from piiservice.tokenization import TokenizationEngine

        engine = TokenizationEngine(
            TokenizationConfig(token_ttl_seconds=1), self.storage, self.cache
        )
        token = engine.mint(self._entity(value="cache-ttl@x.com"), "t1")
        # Prime the cache with a resolve call before expiry.
        engine.resolve(token, "t1")
        time.sleep(1.2)
        with self.assertRaises(TokenNotFoundError):
            engine.resolve(token, "t1")


# ---------------------------------------------------------------------------
# Full service integration
# ---------------------------------------------------------------------------


class TestPIIServiceIntegration(unittest.TestCase):
    def _service(self, **config_overrides) -> PIIService:
        cfg = PIIConfig(
            detector=DetectorConfig(enabled_detectors=["regex", "dictionary"]),
            storage=StorageConfig(sqlite_path=":memory:"),
            **config_overrides,
        )
        return PIIService(cfg)

    def test_mask_unmask_round_trip(self):
        service = self._service()
        text = "Contact me at john@acme.com or 212-555-5555. SSN 123-45-6789."
        result = service.mask(text)
        self.assertNotIn("john@acme.com", result.masked_text)
        unmasked = service.unmask(result.masked_text)
        self.assertEqual(unmasked, text)
        service.close()

    def test_detect_only_does_not_mutate_storage(self):
        service = self._service()
        service.detect("email a@b.com")
        self.assertEqual(service.stats()["token_count"], 0)
        service.close()

    def test_multi_tenant_isolation_end_to_end(self):
        service = self._service()
        r_a = service.mask("unique alice value: alice-secret@x.com", tenant_id="tenant_a")
        with self.assertRaises(TokenNotFoundError):
            service.unmask(r_a.masked_text, tenant_id="tenant_b", strict=True)
        # But tenant_a can always resolve its own token.
        self.assertIn("alice-secret@x.com", service.unmask(r_a.masked_text, tenant_id="tenant_a"))
        service.close()

    def test_validate(self):
        service = self._service()
        result = service.validate("call me at 212-555-5555")
        self.assertTrue(result["has_pii"])
        self.assertIn("PHONE_NUMBER", result["entity_types"])
        service.close()

    def test_validate_no_pii(self):
        service = self._service()
        result = service.validate("the weather is nice today")
        self.assertFalse(result["has_pii"])
        service.close()

    def test_manual_tokenize_detokenize(self):
        service = self._service()
        token = service.tokenize("secret-value-123", entity_type="CUSTOM")
        self.assertEqual(service.detokenize(token), "secret-value-123")
        service.close()

    def test_list_and_clear_tokens(self):
        service = self._service()
        service.mask("emails a@b.com and c@d.com")
        tokens = service.list_tokens()
        self.assertEqual(len(tokens), 2)
        cleared = service.clear_tenant()
        self.assertEqual(cleared, 2)
        self.assertEqual(service.list_tokens(), [])
        service.close()

    def test_delete_single_token(self):
        service = self._service()
        result = service.mask("email a@b.com")
        token = result.tokens_created[0]
        self.assertTrue(service.delete_token(token))
        self.assertFalse(service.delete_token(token))
        service.close()

    def test_explicit_entities_skips_detection(self):
        service = self._service()
        entity = Entity("CUSTOM", "hello", 0, 5, 1.0, "manual")
        result = service.mask("hello world", entities=[entity])
        self.assertNotIn("hello", result.masked_text)
        service.close()

    def test_context_manager_closes(self):
        cfg = PIIConfig(storage=StorageConfig(sqlite_path=":memory:"))
        with PIIService(cfg) as service:
            service.mask("email a@b.com")
        # No assertion beyond "doesn't raise" -- close() should be idempotent-safe.

    def test_empty_text(self):
        service = self._service()
        result = service.mask("")
        self.assertEqual(result.masked_text, "")
        service.close()

    def test_invalid_tenant_id_raises(self):
        service = self._service()
        with self.assertRaises(ValidationError):
            service.mask("text", tenant_id="")
        service.close()

    def test_text_length_guardrail(self):
        cfg = PIIConfig(
            storage=StorageConfig(sqlite_path=":memory:"),
            max_text_length=10,
        )
        service = PIIService(cfg)
        with self.assertRaises(ValidationError):
            service.detect("this text is definitely longer than ten characters")
        service.close()

    def test_stats_and_cache_hit(self):
        service = self._service()
        service.detect("email a@b.com")
        service.detect("email a@b.com")  # cache hit
        stats = service.stats()
        self.assertGreaterEqual(stats["cache"]["detection_cache"]["hits"], 1)
        service.close()


if __name__ == "__main__":
    from logger import configure_logging
    configure_logging("test.log")
    unittest.main(verbosity=2)