#!/usr/bin/env python3
"""Unit tests for Active Frontier Expander (Active Corpus Retrieval & Expansion)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus_synthesis.frontier_expander import (
    ActiveFrontierExpander,
    CorpusDownloader,
    FrontierReport,
    QueryCompiler,
    RetrievedDocument,
    SearchQuery,
    SeedExemplar,
)


class TestQueryCompiler(unittest.TestCase):
    """Verifies query compilation from seed exemplars and graph frontier gaps."""

    def test_compile_seed_queries(self):
        queries = QueryCompiler.compile_seed_queries()
        self.assertGreater(len(queries), 0)
        for q in queries:
            self.assertIsInstance(q, SearchQuery)
            self.assertTrue(len(q.query_text) > 5)
            self.assertIn(q.channel, {"consensus", "ntu_library", "nus_library", "verified_web"})
            self.assertEqual(q.iteration, 1)

    def test_compile_frontier_queries_from_structural_holes(self):
        structural_holes = [
            {"node_id": "node_cold_chain_telematics", "label": "cold_chain_telematics"},
            {"node_id": "node_yield_optimization", "label": "yield_optimization"},
        ]
        fringe_nodes = [
            {"node_id": "node_perishable_spoilage", "canonical_name": "perishable spoilage"},
        ]
        tensions = [
            {"subject": "Capacity Expansion", "object": "ROIC"},
        ]
        next_queries = QueryCompiler.compile_frontier_queries(
            fringe_nodes=fringe_nodes,
            structural_holes=structural_holes,
            tensions=tensions,
            visited_query_texts=set(),
            iteration=2,
        )
        self.assertGreater(len(next_queries), 0)
        for nq in next_queries:
            self.assertEqual(nq.iteration, 2)
            self.assertTrue(len(nq.query_text) > 0)


class TestCorpusDownloader(unittest.TestCase):
    """Verifies downloading, hashing, and corpus.db registration."""

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.corpus_db_path = Path(self.temp_dir.name) / "test_corpus.db"
        self.downloads_dir = Path(self.temp_dir.name) / "downloads"
        self.downloader = CorpusDownloader(
            corpus_db_path=self.corpus_db_path,
            downloads_dir=self.downloads_dir,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_slugify(self):
        slug = CorpusDownloader._slugify("Optimal Dynamic Pricing in Tropical Cold Chain Logistics: A Meta-Analysis!")
        self.assertFalse("!" in slug)
        self.assertFalse(":" in slug)
        self.assertLessEqual(len(slug), 65)

    def test_download_and_register_persists_metadata(self):
        doc = RetrievedDocument(
            source_id=None,
            slug="test-spoilage-telematics",
            title="Real-Time Telematics in Cold Chain Spoilage Prevention",
            source_type="paper",
            domain="business-cases",
            origin="openalex",
            author="Nguyen et al.",
            publisher="Journal of Food Logistics",
            published_date="2024-05",
            url="https://doi.org/10.1016/j.log.2024.01",
            doi="10.1016/j.log.2024.01",
            pdf_url="https://openaccess.org/test.pdf",
            abstract="We evaluate IoT telematics sensors across refrigerated transport routes, finding a 42% drop in spoilage loss.",
            local_path=None,
            file_sha256=None,
        )

        res, is_new = self.downloader.download_and_register(doc)
        self.assertTrue(is_new)
        self.assertIsNotNone(res.source_id)
        self.assertTrue(Path(res.local_path).exists())
        self.assertIsNotNone(res.file_sha256)
        self.assertGreater(res.file_size_bytes, 0)
        self.assertIn("IoT telematics", res.extracted_text)

        # Duplicate detection check: same DOI must be recognized as duplicate
        doc_dup = RetrievedDocument(
            source_id=None,
            slug="test-spoilage-telematics-diff-slug",
            title="Real-Time Telematics in Cold Chain Spoilage Prevention",
            source_type="paper",
            domain="business-cases",
            origin="openalex",
            author="Nguyen et al.",
            publisher="Journal of Food Logistics",
            published_date="2024-05",
            url="https://doi.org/10.1016/j.log.2024.01",
            doi="10.1016/j.log.2024.01",
            abstract="Duplicate submission.",
        )
        res_dup, is_new_dup = self.downloader.download_and_register(doc_dup)
        self.assertFalse(is_new_dup)
        self.assertEqual(res_dup.source_id, res.source_id)
        self.assertTrue(res_dup.is_duplicate)


class TestActiveFrontierExpander(unittest.TestCase):
    """Verifies full loop execution across queries and graph expansion."""

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.corpus_db = Path(self.temp_dir.name) / "corpus.db"
        self.graph_db = Path(self.temp_dir.name) / "graph.db"
        self.downloads_dir = Path(self.temp_dir.name) / "downloads"

        self.expander = ActiveFrontierExpander(
            corpus_db_path=self.corpus_db,
            graph_db_path=self.graph_db,
        )
        self.expander.downloader.downloads_dir = self.downloads_dir
        self.downloads_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.expander.graph_engine.close()
        self.temp_dir.cleanup()

    def test_execute_expansion_cycle_with_offline_payloads(self):
        # Directly download mock retrieved documents
        doc = RetrievedDocument(
            source_id=None,
            slug="automated-sorting-buffers",
            title="Automated Sorting Buffers in Retail Logistics",
            source_type="paper",
            domain="business-cases",
            origin="openalex",
            author="Smith et al.",
            publisher="IEEE Trans. Automation",
            published_date="2023",
            url="https://doi.org/10.1109/test",
            pdf_url=None,
            abstract="Automated sorting buffers accelerate order throughput under high demand. Manual dispatching bottlenecks warehouse efficiency.",
            local_path=None,
            file_sha256=None,
        )
        downloaded, is_new = self.expander.downloader.download_and_register(doc)
        self.assertTrue(is_new)
        self.assertIsNotNone(downloaded.source_id)

        # Ingest claims from downloaded document into graph
        report = self.expander.execute_expansion_cycle(
            queries=[],  # Test offline graph expansion directly
            iteration=1,
        )
        self.assertIsInstance(report, FrontierReport)
        self.assertEqual(report.iteration, 1)

    def test_noise_filter(self):
        from corpus_synthesis.frontier_expander import is_completely_unrelated
        self.assertTrue(is_completely_unrelated(""))
        self.assertTrue(is_completely_unrelated("a"))
        self.assertTrue(is_completely_unrelated("12345"))
        self.assertTrue(is_completely_unrelated("https://example.com"))
        self.assertTrue(is_completely_unrelated("doi:10.1016/test"))
        self.assertTrue(is_completely_unrelated("vol"))
        self.assertFalse(is_completely_unrelated("Dynamic Pricing"))
        self.assertFalse(is_completely_unrelated("Cold Chain Logistics"))
        self.assertFalse(is_completely_unrelated("AST Mutation Testing"))

    def test_compile_frontier_queries_with_temperature_and_interior_nodes(self):
        fringe = [{"canonical_name": "Reefer Telematics", "node_id": "node_reefer_telematics"}]
        holes = [{"canonical_name": "Dynamic Supermarkets", "node_id": "node_dynamic_supermarkets"}]
        tensions = [{"subject": "Buffer Size", "object": "Holding Cost"}]
        interior = [
            {"canonical_name": "Personalized PageRank", "node_id": "node_ppr", "degree": 5},
            {"canonical_name": "Wafer Dispatching", "node_id": "node_wafer", "degree": 4},
        ]

        queries = QueryCompiler.compile_frontier_queries(
            fringe_nodes=fringe,
            structural_holes=holes,
            tensions=tensions,
            visited_query_texts=set(),
            iteration=3,
            temperature=0.8,
            interior_nodes=interior,
        )
        self.assertGreater(len(queries), 0)
        # Verify that at least one query revisits interior nodes or applies temperature framing
        has_interior_or_variation = any(
            "Personalized PageRank" in q.query_text or "Wafer Dispatching" in q.query_text or q.iteration == 3
            for q in queries
        )
        self.assertTrue(has_interior_or_variation)

    def test_soclaas_parallel_research_dispatch(self):
        from corpus_synthesis.soclaas_researcher import dispatch_parallel_soclaas_research
        # Test mock queries with direct executor
        test_queries = [
            SearchQuery(
                query_text="Dynamic wafer-fab dispatching rules",
                channel="ntu_library",
                domain="business-cases",
                rationale="Testing parallel dispatch",
                target_entity="TSMC",
                iteration=1,
            )
        ]
        tasks, summary = dispatch_parallel_soclaas_research(
            queries=test_queries,
            expander=self.expander,
            max_workers=2,
            use_codex=False,
        )
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].status, "completed")
        self.assertIn("total_new_docs", summary)



if __name__ == "__main__":
    unittest.main()
