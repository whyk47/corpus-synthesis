#!/usr/bin/env python3
"""Unit tests for Propositionizer & Dialectic Tension Engine (CS04, CS06).

Tests cover:
1. Database schema initialization, table constraints, and indexing.
2. Pydantic AtomicClaim model instantiation and deterministic ID generation.
3. Deterministic proposition extraction (SVO, conditions, negation, contrastive clauses, anaphora).
4. Storage and idempotent upsert in SQLite.
5. Dialectic contradiction detection (polarity opposition, antonym opposition, conditional divergence).
"""

import gc
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from corpus_synthesis.propositionizer import (
    AtomicClaim,
    are_antonym_predicates,
    are_synonym_predicates,
    detect_contradictions,
    extract_propositions,
    generate_claim_id,
    init_propositions_db,
    normalize_entity,
    store_propositions,
)


class TestPropositionizerDatabase(unittest.TestCase):
    """Tests SQLite table creation, constraints, and indexes."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_corpus.db"

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_init_db_creates_table_and_indexes(self):
        init_propositions_db(self.db_path)
        self.assertTrue(self.db_path.exists())

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Check table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='atomic_claims'")
        self.assertIsNotNone(cursor.fetchone())

        # Check column names
        cursor.execute("PRAGMA table_info(atomic_claims)")
        cols = {row[1] for row in cursor.fetchall()}
        expected_cols = {
            "claim_id", "source_id", "subject", "predicate", "object",
            "context_condition", "polarity", "confidence", "raw_snippet", "created_at"
        }
        self.assertTrue(expected_cols.issubset(cols))

        # Check indexes exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
        indexes = {row[0] for row in cursor.fetchall()}
        self.assertIn("idx_atomic_claims_entities", indexes)
        self.assertIn("idx_atomic_claims_predicate", indexes)
        self.assertIn("idx_atomic_claims_source", indexes)
        conn.close()

    def test_polarity_check_constraint(self):
        init_propositions_db(self.db_path)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Valid insertion
        cursor.execute(
            """
            INSERT INTO atomic_claims (claim_id, source_id, subject, predicate, object, polarity, raw_snippet)
            VALUES ('c1', 's1', 'automation', 'reduces', 'costs', 'positive', 'automation reduces costs')
            """
        )
        conn.commit()

        # Invalid polarity value should violate CHECK constraint
        with self.assertRaises(sqlite3.IntegrityError):
            cursor.execute(
                """
                INSERT INTO atomic_claims (claim_id, source_id, subject, predicate, object, polarity, raw_snippet)
                VALUES ('c2', 's1', 'automation', 'reduces', 'costs', 'unsupported_polarity', '...')
                """
            )
            conn.commit()
        conn.close()


class TestAtomicClaimModel(unittest.TestCase):
    """Tests Pydantic validation and deterministic ID generation."""

    def test_deterministic_claim_id_generation(self):
        claim1 = AtomicClaim(
            source_id="doc_01",
            subject="Electric Vehicles",
            predicate="reduces",
            object="carbon emissions",
            context_condition="in urban transit",
            polarity="positive",
            raw_snippet="Electric Vehicles reduce carbon emissions in urban transit.",
        )
        self.assertTrue(claim1.claim_id.startswith("clm_"))

        # Identical parameters must yield identical claim_id
        claim2 = AtomicClaim(
            source_id="doc_01",
            subject="electric vehicles",
            predicate="reduces",
            object="carbon emissions",
            context_condition="in urban transit",
            polarity="positive",
            raw_snippet="Different snippet but same proposition.",
        )
        self.assertEqual(claim1.claim_id, claim2.claim_id)

    def test_explicit_claim_id_preserved(self):
        custom_id = "custom_claim_123"
        claim = AtomicClaim(
            claim_id=custom_id,
            source_id="doc_02",
            subject="Automation",
            predicate="improves",
            object="throughput",
            raw_snippet="Automation improves throughput.",
        )
        self.assertEqual(claim.claim_id, custom_id)

    def test_invalid_confidence_raises_error(self):
        with self.assertRaises(Exception):
            AtomicClaim(
                source_id="doc_03",
                subject="Subj",
                predicate="Pred",
                object="Obj",
                confidence=1.5,  # must be <= 1.0
                raw_snippet="snippet",
            )


class TestPropositionExtraction(unittest.TestCase):
    """Tests deterministic clause extraction, condition handling, and negation."""

    def test_simple_svo_extraction(self):
        text = "Automation reduces operational costs."
        claims = extract_propositions(text, source_id="src_01")
        self.assertEqual(len(claims), 1)
        c = claims[0]
        self.assertEqual(c.subject.lower(), "automation")
        self.assertEqual(c.predicate.lower(), "reduces")
        self.assertEqual(c.object.lower(), "operational costs")
        self.assertEqual(c.polarity, "positive")
        self.assertIsNone(c.context_condition)

    def test_leading_condition_extraction(self):
        text = "Under high inflation, automation increases operational costs."
        claims = extract_propositions(text, source_id="src_02")
        self.assertEqual(len(claims), 1)
        c = claims[0]
        self.assertEqual(c.subject.lower(), "automation")
        self.assertEqual(c.predicate.lower(), "increases")
        self.assertEqual(c.object.lower(), "operational costs")
        self.assertEqual(c.polarity, "positive")
        self.assertEqual(c.context_condition.lower(), "under high inflation")

    def test_trailing_condition_extraction(self):
        text = "Automation reduces warehouse operating costs for Tier-3 logistics providers."
        claims = extract_propositions(text, source_id="src_03")
        self.assertEqual(len(claims), 1)
        c = claims[0]
        self.assertEqual(c.subject.lower(), "automation")
        self.assertEqual(c.predicate.lower(), "reduces")
        self.assertIn("operating costs", c.object.lower())
        self.assertEqual(c.polarity, "positive")
        self.assertEqual(c.context_condition.lower(), "for tier-3 logistics providers")

    def test_negation_and_negative_polarity(self):
        text = "Debt financing does not increase firm bankruptcy risk."
        claims = extract_propositions(text, source_id="src_04")
        self.assertEqual(len(claims), 1)
        c = claims[0]
        self.assertEqual(c.subject.lower(), "debt financing")
        self.assertIn("increase", c.predicate.lower())
        self.assertEqual(c.polarity, "negative")

    def test_contrastive_clauses_and_anaphora_resolution(self):
        text = "Although offshore manufacturing lowers direct labor costs, it increases supply chain lead times."
        claims = extract_propositions(text, source_id="src_05")
        self.assertEqual(len(claims), 2)

        c1, c2 = claims[0], claims[1]
        self.assertEqual(c1.subject.lower(), "offshore manufacturing")
        self.assertIn("lower", c1.predicate.lower())
        self.assertEqual(c1.object.lower(), "direct labor costs")

        # Pronoun 'it' should be resolved to 'offshore manufacturing'
        self.assertEqual(c2.subject.lower(), "offshore manufacturing")
        self.assertIn("increase", c2.predicate.lower())
        self.assertEqual(c2.object.lower(), "supply chain lead times")

    def test_context_metadata_company_resolution(self):
        text = "The company accelerates green corridor investments."
        meta = {"company_subject": "Maersk"}
        claims = extract_propositions(text, source_id="src_06", context_metadata=meta)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].subject, "Maersk")

    def test_empty_and_whitespace_input(self):
        self.assertEqual(extract_propositions("", source_id="src_07"), [])
        self.assertEqual(extract_propositions("   \n\t  ", source_id="src_07"), [])


class TestStorageAndPersistence(unittest.TestCase):
    """Tests SQLite storage, batch inserts, and upsert handling."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_storage.db"

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_store_and_upsert_propositions(self):
        claims = [
            AtomicClaim(
                source_id="doc_a",
                subject="Automation",
                predicate="reduces",
                object="costs",
                polarity="positive",
                raw_snippet="Automation reduces costs.",
            ),
            AtomicClaim(
                source_id="doc_b",
                subject="Automation",
                predicate="increases",
                object="costs",
                context_condition="under high inflation",
                polarity="positive",
                raw_snippet="Under high inflation, automation increases costs.",
            ),
        ]

        inserted = store_propositions(claims, self.db_path)
        self.assertEqual(inserted, 2)

        # Upsert test: re-inserting with modified confidence
        claims[0].confidence = 0.85
        re_inserted = store_propositions([claims[0]], self.db_path)
        self.assertEqual(re_inserted, 1)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM atomic_claims")
        self.assertEqual(cursor.fetchone()[0], 2)

        cursor.execute("SELECT confidence FROM atomic_claims WHERE claim_id = ?", (claims[0].claim_id,))
        self.assertAlmostEqual(cursor.fetchone()[0], 0.85)
        conn.close()


class TestDialecticContradictionDetection(unittest.TestCase):
    """Tests surfacing dialectical tensions and contradictions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_dialectic.db"
        init_propositions_db(self.db_path)

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_semantic_predicate_helpers(self):
        self.assertTrue(are_antonym_predicates("increases", "decreases"))
        self.assertTrue(are_antonym_predicates("boosts", "reduces"))
        self.assertTrue(are_antonym_predicates("accelerates", "bottlenecks"))
        self.assertTrue(are_antonym_predicates("improves", "degrades"))
        self.assertTrue(are_antonym_predicates("enables", "prevents"))
        self.assertFalse(are_antonym_predicates("increases", "accelerates"))

        self.assertTrue(are_synonym_predicates("increases", "boosts"))
        self.assertTrue(are_synonym_predicates("reduces", "decreases"))
        self.assertTrue(are_synonym_predicates("accelerates", "accelerates"))

    def test_direct_polarity_contradiction(self):
        claims = [
            AtomicClaim(
                source_id="study_alpha",
                subject="Automation",
                predicate="reduces",
                object="operational costs",
                polarity="positive",
                raw_snippet="Automation reduces operational costs.",
            ),
            AtomicClaim(
                source_id="study_beta",
                subject="Automation",
                predicate="reduces",
                object="operational costs",
                polarity="negative",
                raw_snippet="Automation does not reduce operational costs.",
            ),
        ]
        store_propositions(claims, self.db_path)

        tensions = detect_contradictions(self.db_path)
        self.assertEqual(len(tensions), 1)
        t = tensions[0]
        self.assertEqual(t["conflict_type"], "polarity_conflict")
        self.assertEqual(normalize_entity(t["subject"]), "automation")
        self.assertIn("Direct contradiction", t["tension_summary"])
        self.assertIn("study_alpha", t["tension_summary"])
        self.assertIn("study_beta", t["tension_summary"])

    def test_antonym_predicate_contradiction(self):
        claims = [
            AtomicClaim(
                source_id="report_us",
                subject="Tariffs",
                predicate="increases",
                object="consumer prices",
                polarity="positive",
                raw_snippet="Tariffs increase consumer prices.",
            ),
            AtomicClaim(
                source_id="report_trade_body",
                subject="Tariffs",
                predicate="decreases",
                object="consumer prices",
                polarity="positive",
                raw_snippet="Tariffs decrease consumer prices.",
            ),
        ]
        store_propositions(claims, self.db_path)

        tensions = detect_contradictions(self.db_path)
        self.assertEqual(len(tensions), 1)
        t = tensions[0]
        self.assertEqual(t["conflict_type"], "antonym_conflict")
        self.assertIn("Antonym opposition", t["tension_summary"])

    def test_conditional_divergence(self):
        claims = [
            AtomicClaim(
                source_id="macro_2020",
                subject="Debt Financing",
                predicate="increases",
                object="firm valuation",
                context_condition="in low interest rate regimes",
                polarity="positive",
                raw_snippet="Debt financing increases firm valuation in low interest rate regimes.",
            ),
            AtomicClaim(
                source_id="macro_2024",
                subject="Debt Financing",
                predicate="decreases",
                object="firm valuation",
                context_condition="in high interest rate regimes",
                polarity="positive",
                raw_snippet="Debt financing decreases firm valuation in high interest rate regimes.",
            ),
        ]
        store_propositions(claims, self.db_path)

        tensions = detect_contradictions(self.db_path)
        self.assertEqual(len(tensions), 1)
        t = tensions[0]
        self.assertEqual(t["conflict_type"], "conditional_divergence")
        self.assertIn("Conditional trade-off", t["tension_summary"])
        self.assertEqual(t["condition_a"], "in low interest rate regimes")
        self.assertEqual(t["condition_b"], "in high interest rate regimes")

    def test_non_contradictory_claims_yield_no_tension(self):
        claims = [
            AtomicClaim(
                source_id="src_1",
                subject="Electric Vehicles",
                predicate="reduces",
                object="greenhouse gas emissions",
                polarity="positive",
                raw_snippet="Electric Vehicles reduce greenhouse gas emissions.",
            ),
            AtomicClaim(
                source_id="src_2",
                subject="Autonomous Ships",
                predicate="increases",
                object="port throughput",
                polarity="positive",
                raw_snippet="Autonomous ships increase port throughput.",
            ),
        ]
        store_propositions(claims, self.db_path)

        tensions = detect_contradictions(self.db_path)
        self.assertEqual(len(tensions), 0)


if __name__ == "__main__":
    unittest.main()
