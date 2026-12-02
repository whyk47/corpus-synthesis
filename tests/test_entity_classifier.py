#!/usr/bin/env python3
"""Unit tests for Configurable Entity Classifier (CS16)."""

import unittest
from pathlib import Path
import sys

from corpus_synthesis.entity_classifier import (
    ClassifierConfig,
    ConfigurableEntityClassifier,
    GazetteerClassifier,
    LightweightLocalClassifier,
    SoCLaaSClassifier,
    VALID_ENTITY_TYPES,
    get_entity_classifier,
    is_valid_entity_subject,
)


class TestEntityClassifier(unittest.TestCase):
    """Verifies all components of the entity classification engine."""

    def test_grammar_guard_rejects_stopwords_and_prepositions(self):
        """Ensures non-noun stopwords like 'Despite' or 'Develop' are rejected."""
        self.assertFalse(is_valid_entity_subject("Despite"))
        self.assertFalse(is_valid_entity_subject("despite"))
        self.assertFalse(is_valid_entity_subject("Under"))
        self.assertFalse(is_valid_entity_subject("How can"))
        self.assertFalse(is_valid_entity_subject("Develop"))
        self.assertFalse(is_valid_entity_subject("Developing"))
        self.assertFalse(is_valid_entity_subject("Why"))
        self.assertFalse(is_valid_entity_subject(""))
        self.assertFalse(is_valid_entity_subject("a"))

        # Valid entities must pass
        self.assertTrue(is_valid_entity_subject("CHAGEE"))
        self.assertTrue(is_valid_entity_subject("Singapore"))
        self.assertTrue(is_valid_entity_subject("Specialty Coffee"))
        self.assertTrue(is_valid_entity_subject("Mainstream sweet milk-tea default"))
        self.assertTrue(is_valid_entity_subject("Gross Margin"))

    def test_gazetteer_classifier_matches_authoritative_entities(self):
        """Verifies gazetteer exact matches for known companies, geography, and metrics."""
        # Geography
        res_geo = GazetteerClassifier.match("Singapore")
        self.assertIsNotNone(res_geo)
        self.assertEqual(res_geo[0], "Geography")

        # Company
        res_co = GazetteerClassifier.match("CHAGEE")
        self.assertIsNotNone(res_co)
        self.assertEqual(res_co[0], "Company")

        # Corporate suffix regex
        res_suffix = GazetteerClassifier.match("CHAGEE (SG) Pte. Ltd.")
        self.assertIsNotNone(res_suffix)
        self.assertEqual(res_suffix[0], "Company")

        # Metric
        res_metric = GazetteerClassifier.match("EBITDA margin")
        self.assertIsNotNone(res_metric)
        self.assertEqual(res_metric[0], "Metric")

        # Market
        res_mkt = GazetteerClassifier.match("freshly-made tea")
        self.assertIsNotNone(res_mkt)
        self.assertEqual(res_mkt[0], "Market")

    def test_lightweight_local_classifier_semantic_centroids(self):
        """Verifies local TF-IDF semantic centroid classification across contextual categories."""
        classifier = LightweightLocalClassifier()

        # Bottleneck test
        res_btn = classifier.classify("Mainstream sweet milk-tea default and novelty lottery trap")
        self.assertEqual(res_btn.entity_type, "Bottleneck")
        self.assertIn(res_btn.entity_type, VALID_ENTITY_TYPES)

        # CustomerSegment test
        res_seg = classifier.classify("CBD office workers and high-frequency commuters")
        self.assertEqual(res_seg.entity_type, "CustomerSegment")

        # Channel test
        res_chn = classifier.classify("Orchard Gateway retail flagship store and tea bar counter")
        self.assertEqual(res_chn.entity_type, "Channel")

        # Technology test
        res_tech = classifier.classify("9-bar pressurized extraction Teaspresso machine")
        self.assertEqual(res_tech.entity_type, "Technology")

    def test_configurable_classifier_backend_switching(self):
        """Verifies backend switching across hybrid, local, and gazetteer modes."""
        # Hybrid mode
        cfg_hybrid = ClassifierConfig(backend="hybrid")
        clf_hybrid = ConfigurableEntityClassifier(cfg_hybrid)
        res_hybrid = clf_hybrid.classify("Singapore")
        self.assertEqual(res_hybrid.entity_type, "Geography")
        self.assertEqual(res_hybrid.method, "gazetteer")

        # Local mode
        cfg_local = ClassifierConfig(backend="local")
        clf_local = ConfigurableEntityClassifier(cfg_local)
        res_local = clf_local.classify("CBD office workers")
        self.assertEqual(res_local.entity_type, "CustomerSegment")
        self.assertEqual(res_local.method, "local_lightweight")

        # Rejection of invalid subjects
        res_invalid = clf_hybrid.classify("Despite")
        self.assertEqual(res_invalid.method, "fallback")
        self.assertLess(res_invalid.confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
