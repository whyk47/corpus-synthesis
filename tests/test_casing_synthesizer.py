#!/usr/bin/env python3
"""Unit tests for Turnkey Strategic Casing Synthesizer (CS15)."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
from corpus_synthesis.casing_synthesizer import (
    ExecutiveDossier,
    StrategicCasingSynthesizer,
    TopicSentenceGenerator,
    TopicSentenceResult,
)
from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.issue_tree_generator import STAGE_TITLE_PATTERN


class TestTopicSentenceGenerator(unittest.TestCase):
    """Verifies outline counted rules enforcement for topic sentences."""

    def test_word_count_excludes_bracketed_tags(self):
        headline = "[Stage 1] Carlsberg optimizes regional cold chain distribution."
        count = TopicSentenceGenerator.count_words(headline)
        self.assertEqual(count, 6)

    def test_headline_validation_passes_concise_claim(self):
        headline = "Carlsberg expands regional capacity to secure market share."
        is_valid, notes = TopicSentenceGenerator.validate_headline(headline)
        self.assertTrue(is_valid)
        self.assertEqual(len(notes), 0)

    def test_headline_validation_fails_on_multiple_sentences(self):
        headline = "Carlsberg must expand. This will capture market share."
        is_valid, notes = TopicSentenceGenerator.validate_headline(headline)
        self.assertFalse(is_valid)
        self.assertTrue(any("Multiple sentences" in n for n in notes))

    def test_headline_validation_fails_on_machinery_stats(self):
        headline = "Capacity expansion drives revenue with p < 0.05 and high R-squared."
        is_valid, notes = TopicSentenceGenerator.validate_headline(headline)
        self.assertFalse(is_valid)
        self.assertTrue(any("forbidden statistical machinery" in n for n in notes))

    def test_cut_by_half_removes_filler_and_qualifications(self):
        raw = "Our analysis indicates that Carlsberg should expand capacity, which will improve logistics."
        cut = TopicSentenceGenerator.cut_by_half(raw, max_words=10)
        self.assertFalse(cut.lower().startswith("our analysis indicates that"))
        words = TopicSentenceGenerator.count_words(cut)
        self.assertLessEqual(words, 10)
        self.assertTrue(cut.endswith("."))

    def test_tier2_bullet_formatting(self):
        bullet = TopicSentenceGenerator.format_tier2_bullet(
            "CapEx Allocation",
            "Project requires 35 million dollars across 3 phases"
        )
        self.assertTrue(bullet.startswith("**CapEx Allocation**: Project requires"))
        self.assertTrue(bullet.endswith("."))
        self.assertLessEqual(len(bullet.split()), 60)


class TestStrategicCasingSynthesizer(unittest.TestCase):
    """Verifies end-to-end casing synthesis pipeline."""

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_corpus.db"
        self.graph_engine = PropertyGraphEngine(self.db_path)
        self.synthesizer = StrategicCasingSynthesizer(
            db_path=self.db_path,
            graph_engine=self.graph_engine,
        )

    def tearDown(self):
        self.graph_engine.close()
        self.temp_dir.cleanup()

    def test_end_to_end_casing_synthesis(self):
        dossier = self.synthesizer.synthesize_case(
            target_company="Carlsberg",
            root_question="How can Carlsberg defend market share in Vietnam?",
            industry="Beverage",
        )

        self.assertIsInstance(dossier, ExecutiveDossier)
        self.assertEqual(dossier.target_company, "Carlsberg")
        self.assertIn("Vietnam", dossier.root_question)

        # 1. Topic sentence validation
        self.assertTrue(dossier.lead_headline.is_valid)
        self.assertLessEqual(dossier.lead_headline.word_count, 14)
        self.assertGreater(len(dossier.lead_headline.tier2_evidence), 0)

        # 2. Issue tree stage title validation (strictly following Stage N. [question answered] ([brief answer]))
        tree = dossier.issue_tree
        self.assertIn("stages", tree)
        self.assertGreater(len(tree["stages"]), 0)

        for stage in tree["stages"]:
            title = stage["stage_title"]
            self.assertRegex(
                title,
                STAGE_TITLE_PATTERN,
                msg=f"Stage title '{title}' must follow 'Stage N. [question]? ([brief answer])'",
            )

        # 3. SCR validation
        self.assertTrue(dossier.situation.startswith("Carlsberg"))
        self.assertIn("Carlsberg", dossier.complication)
        self.assertIn("Carlsberg", dossier.resolution)

        # 4. Export Markdown validation
        md = self.synthesizer.export_executive_summary_markdown(dossier)
        self.assertIn("# Strategic Casing Synthesis: Carlsberg", md)
        self.assertIn("## 1. Executive Topic Sentence & Core Thesis", md)
        self.assertIn("## 2. Situation-Complication-Resolution (SCR)", md)
        self.assertIn("## 3. MECE Strategic Issue Tree", md)
        self.assertIn("flowchart TD", md)
        self.assertIn("## 4. Cross-Industry Analogies", md)
        self.assertIn("## 5. Dialectical Tensions & Trade-Offs", md)
        self.assertIn("## 6. Financial & Operational Simulation Audit", md)

    def test_casing_synthesis_with_strategic_paths(self):
        # Seed graph with competitive and customer friction triads
        self.graph_engine.add_node("node_comp_chagee", "CHAGEE", "Company")
        self.graph_engine.add_node("node_prod_jmt", "Jasmine Green Milk Tea", "Product")
        self.graph_engine.add_node("node_feat_theanine", "High Theanine Content", "ProductFeature")
        self.graph_engine.add_node("node_comp_sbux", "Starbucks Singapore", "Company")
        self.graph_engine.add_node("node_prod_latte", "Caffè Latte", "Product")
        self.graph_engine.add_node("node_bneck_crash", "Afternoon Energy Crash", "Bottleneck")
        self.graph_engine.add_node("node_seg_cbd", "CBD Deskbound Performers", "CustomerSegment")
        self.graph_engine.add_node("node_fric_tach", "Espresso Tachycardia", "CustomerFriction")
        self.graph_engine.add_node("node_vp_focus", "4-Hour Sustained Focus", "ValueProposition")
        self.graph_engine.add_node("src_test_report", "CICC Research 2024", "SourceDocument")

        self.graph_engine.add_edge("e1", "node_comp_chagee", "node_prod_jmt", "produces")
        self.graph_engine.add_edge("e2", "node_prod_jmt", "node_feat_theanine", "features")
        self.graph_engine.add_edge("e3", "node_prod_jmt", "node_prod_latte", "substitutes")
        self.graph_engine.add_edge("e4", "node_comp_sbux", "node_prod_latte", "produces")
        self.graph_engine.add_edge("e5", "node_comp_sbux", "node_bneck_crash", "constrained_by")
        self.graph_engine.add_edge("e6", "node_seg_cbd", "node_fric_tach", "faces_friction")
        self.graph_engine.add_edge("e7", "node_vp_focus", "node_fric_tach", "resolves_friction")
        self.graph_engine.add_edge("e8", "node_prod_jmt", "node_vp_focus", "delivers_value_proposition")
        self.graph_engine.add_edge("e9", "node_comp_chagee", "src_test_report", "proven_by")

        dossier = self.synthesizer.synthesize_case(
            target_company="CHAGEE",
            root_question="How can CHAGEE capture afternoon beverage share in Singapore?",
            industry="Beverage",
        )

        self.assertIn("strategic_paths", dossier.to_dict())
        self.assertGreater(len(dossier.strategic_paths.get("competitive_vectors", [])), 0)
        self.assertGreater(len(dossier.strategic_paths.get("customer_vectors", [])), 0)

        # Verify dynamic headline & tier 2 evidence
        self.assertTrue(dossier.lead_headline.is_valid)
        self.assertTrue(any("Competitive Disruption" in b for b in dossier.lead_headline.tier2_evidence))
        self.assertTrue(any("Customer Friction" in b for b in dossier.lead_headline.tier2_evidence))

        # Verify markdown export includes Section 7
        md = self.synthesizer.export_executive_summary_markdown(dossier)
        self.assertIn("## 7. Discovered Strategic Casing Trajectories & Provenance", md)
        self.assertIn("Vector 1: Competitive Disruption Paths", md)
        self.assertIn("Vector 2: Customer Friction Resolution Paths", md)
        self.assertIn("CICC Research 2024", md)


if __name__ == "__main__":
    unittest.main()
