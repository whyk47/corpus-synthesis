#!/usr/bin/env python3
"""Unit tests for CrossIndustryAnalogyMapper (CS13)."""

import unittest
from pathlib import Path

from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.analogy_mapper import CrossIndustryAnalogyMapper


def build_analogy_fixture(engine: PropertyGraphEngine) -> None:
    """Builds two isomorphic cross-industry problem-mechanism-impact structures:
    Domain 1 (Maritime Cold Chain Logistics):
        cold_spoilage (Problem) -> bottlenecks -> reefer_slot_allocation (Mechanism) -> accelerates -> cargo_loss (Metric)
    Domain 2 (Commercial Aviation):
        seat_spoilage (Problem) -> bottlenecks -> revenue_yield_management (Mechanism) -> accelerates -> seat_revenue_loss (Metric)
    """
    # Domain 1 entities
    engine.add_node("cold_spoilage", "Cold Storage Spoilage", "Technology", metadata={"industry": "Maritime Logistics"})
    engine.add_node("reefer_slot", "Reefer Slot Allocation", "StrategicConcept", metadata={"industry": "Maritime Logistics"})
    engine.add_node("cargo_loss", "Perishable Cargo Loss", "Metric", metadata={"industry": "Maritime Logistics"})

    engine.add_edge("e1", "cold_spoilage", "reefer_slot", "bottlenecks", 0.9)
    engine.add_edge("e2", "reefer_slot", "cargo_loss", "accelerates", 0.85)

    # Domain 2 entities
    engine.add_node("seat_spoilage", "Unsold Seat Perishability", "Technology", metadata={"industry": "Commercial Aviation"})
    engine.add_node("yield_mgmt", "Revenue Yield Management", "StrategicConcept", metadata={"industry": "Commercial Aviation"})
    engine.add_node("revenue_loss", "Seat Revenue Loss", "Metric", metadata={"industry": "Commercial Aviation"})

    engine.add_edge("e3", "seat_spoilage", "yield_mgmt", "bottlenecks", 0.9)
    engine.add_edge("e4", "yield_mgmt", "revenue_loss", "accelerates", 0.85)


class TestAnalogyMapper(unittest.TestCase):

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(self.engine.close)
        build_analogy_fixture(self.engine)
        self.mapper = CrossIndustryAnalogyMapper(self.engine)

    def test_find_structural_analogies_discovers_aviation(self) -> None:
        """Searching analogies for maritime cold spoilage discovers commercial aviation yield mgmt."""
        analogies = self.mapper.find_structural_analogies(
            problem_entity_id="cold_spoilage",
            source_industry="Maritime Logistics",
            min_path_similarity=0.4,
        )
        self.assertGreaterEqual(len(analogies), 1)
        target = analogies[0]
        self.assertEqual(target["analogous_domain"], "Commercial Aviation")
        self.assertIn("Revenue Yield Management", target["isomorphic_mechanism"])
        self.assertGreaterEqual(target["similarity_score"], 0.5)

    def test_domain_filtering_excludes_same_industry(self) -> None:
        """Analogies exclude nodes belonging to the source industry unless specified."""
        analogies = self.mapper.find_structural_analogies(
            problem_entity_id="cold_spoilage",
            source_industry="Maritime Logistics",
            target_industries=["Healthcare"],  # aviation excluded
            min_path_similarity=0.2,
        )
        self.assertEqual(len(analogies), 0)

    def test_format_analogy_cards_executive_output(self) -> None:
        """Executive analogy card output contains source, target, mechanism, and takeaway."""
        analogies = self.mapper.find_structural_analogies(
            problem_entity_id="cold_spoilage",
            source_industry="Maritime Logistics",
            min_path_similarity=0.4,
        )
        cards_text = self.mapper.format_analogy_cards(analogies)
        self.assertIn("CROSS-INDUSTRY ANALOGY CARDS", cards_text)
        self.assertIn("Maritime Logistics", cards_text)
        self.assertIn("Commercial Aviation", cards_text)
        self.assertIn("Strategic takeaway", cards_text)


if __name__ == "__main__":
    unittest.main()
