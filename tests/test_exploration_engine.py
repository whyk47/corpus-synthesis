#!/usr/bin/env python3
"""Unit tests for Fast GraphRAG dynamic query subgraph explorer (CS08).

Covered:
  1. QuerySubgraphExplorer construction (engine instance, memory path, file path)
  2. Dynamic query subgraph extraction (union of ego-networks)
  3. Personalized PageRank relevance propagation (exact values)
  4. Structural hole / fringe node detection (bridge + low-degree ranking)
  5. Orthogonal bridge query synthesis
  6. CLI `explore` command end-to-end (JSON and human-readable output)
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.exploration_engine import QuerySubgraphExplorer

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_ARGS = ["-m", "corpus_synthesis.exploration_engine"]


def build_fixture(engine: PropertyGraphEngine) -> PropertyGraphEngine:
    """Seed the canonical 8-node cold-chain fixture graph.

    Topology (directed):
        cc -> a1 -> a2        cc -> a3 -> a2
        cc -> a3 -> bridge -> b1 -> b2 -> reg

    `a3` (Telematics Platform) is the articulation point between the
    core cluster {cc, a1, a2} and the bridge tail {bridge, b1}.
    `bridge` (Revenue Management, a StrategicConcept from a different
    domain) is the cross-domain structural hole.
    """
    nodes = [
        ("cc", "Cold Chain Infrastructure", "Technology"),
        ("a1", "Refrigerated Container", "Technology"),
        ("a2", "Temperature Sensor", "Metric"),
        ("a3", "Telematics Platform", "Technology"),
        ("bridge", "Revenue Management", "StrategicConcept"),
        ("b1", "Pharma Logistics", "Industry"),
        ("b2", "Vaccine Distribution", "Industry"),
        ("reg", "Cold Chain Regulation", "RegulatoryRule"),
    ]
    for node_id, name, etype in nodes:
        engine.add_node(node_id, name, etype)
    edges = [
        ("e1", "cc", "a1", "accelerates", 1.0),
        ("e2", "cc", "a3", "accelerates", 0.9),
        ("e3", "a1", "a2", "accelerates", 1.0),
        ("e4", "a3", "a2", "accelerates", 0.8),
        ("e5", "a3", "bridge", "disrupts", 0.9),
        ("e6", "bridge", "b1", "bottlenecks", 0.7),
        ("e7", "b1", "b2", "accelerates", 1.0),
        ("e8", "b2", "reg", "regulates", 1.0),
    ]
    for edge_id, src, tgt, rel, weight in edges:
        engine.add_edge(edge_id, src, tgt, rel, weight)
    return engine


class TestConstructor(unittest.TestCase):
    """Construction from engine instance, memory path, and file path."""

    def test_engine_instance(self) -> None:
        """Accepts a PropertyGraphEngine instance directly."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        build_fixture(engine)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        self.assertIs(explorer.engine, engine)

    def test_memory_path_string(self) -> None:
        """Accepts ':memory:' and opens its own in-memory engine."""
        explorer = QuerySubgraphExplorer(engine_or_path=":memory:")
        self.addCleanup(explorer.engine.close)
        self.assertEqual(explorer.engine.stats()["node_count"], 0)

    def test_file_path(self) -> None:
        """Accepts a Path to a persistent SQLite file."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fixture.db"
            with PropertyGraphEngine(db_path=db_path) as engine:
                build_fixture(engine)
            explorer = QuerySubgraphExplorer(engine_or_path=db_path)
            self.assertEqual(explorer.engine.stats()["node_count"], 8)
            explorer.engine.close()

    def test_seed_resolution_by_canonical_name(self) -> None:
        """Seeds may be canonical names, not only node ids."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        build_fixture(engine)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        by_id = explorer.compute_personalized_pagerank(["cc"])
        by_name = explorer.compute_personalized_pagerank(
            ["Cold Chain Infrastructure"]
        )
        self.assertEqual(by_id, by_name)


class TestQuerySubgraphExtraction(unittest.TestCase):
    """Union of ego-networks around query seeds."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(self.engine.close)
        build_fixture(self.engine)
        self.explorer = QuerySubgraphExplorer(engine_or_path=self.engine)

    def test_single_seed_two_hops(self) -> None:
        """Radius-3 ego of cc captures 6 nodes and 6 internal edges."""
        sub = self.explorer.extract_query_subgraph(["cc"], max_hops=3)
        node_ids = {n["node_id"] for n in sub["nodes"]}
        self.assertEqual(node_ids, {"cc", "a1", "a3", "a2", "bridge", "b1"})
        self.assertEqual(sub["node_count"], 6)
        self.assertEqual(sub["edge_count"], 6)
        self.assertEqual(sub["seeds"], ["cc"])
        self.assertEqual(sub["missing_seeds"], [])

    def test_single_seed_one_hop(self) -> None:
        """Radius-1 ego of cc captures only direct neighbours."""
        sub = self.explorer.extract_query_subgraph(["cc"], max_hops=1)
        node_ids = {n["node_id"] for n in sub["nodes"]}
        self.assertEqual(node_ids, {"cc", "a1", "a3"})
        self.assertEqual(sub["node_count"], 3)
        self.assertEqual(sub["edge_count"], 2)

    def test_edges_internal_to_subgraph(self) -> None:
        """Edges whose endpoint lies outside the neighbourhood are excluded."""
        sub = self.explorer.extract_query_subgraph(["cc"], max_hops=2)
        edge_pairs = {(e["source_node"], e["target_node"]) for e in sub["edges"]}
        # b1->b2 and b2->reg leave the radius-2 neighbourhood of cc.
        self.assertNotIn(("b1", "b2"), edge_pairs)
        self.assertNotIn(("b2", "reg"), edge_pairs)
        self.assertIn(("cc", "a1"), edge_pairs)
        self.assertIn(("a3", "bridge"), edge_pairs)

    def test_multiple_seeds_union(self) -> None:
        """Two seeds produce the union of their ego-networks (all 8 nodes)."""
        sub = self.explorer.extract_query_subgraph(["cc", "b2"], max_hops=2)
        node_ids = {n["node_id"] for n in sub["nodes"]}
        self.assertEqual(node_ids,
                         {"cc", "a1", "a3", "a2", "bridge", "b1", "b2", "reg"})
        self.assertEqual(sub["node_count"], 8)
        self.assertEqual(sub["edge_count"], 8)
        self.assertEqual(sub["seeds"], ["b2", "cc"])

    def test_node_payload_fields(self) -> None:
        """Node entries carry the graph_db node format."""
        sub = self.explorer.extract_query_subgraph(["cc"], max_hops=1)
        by_id = {n["node_id"]: n for n in sub["nodes"]}
        a1 = by_id["a1"]
        self.assertEqual(a1["canonical_name"], "Refrigerated Container")
        self.assertEqual(a1["entity_type"], "Technology")
        self.assertIn("description", a1)
        self.assertIn("metadata", a1)

    def test_missing_seed_reported(self) -> None:
        """Unknown seeds are reported in missing_seeds, not raised."""
        sub = self.explorer.extract_query_subgraph(["cc", "ghost"], max_hops=3)
        self.assertEqual(sub["seeds"], ["cc"])
        self.assertEqual(sub["missing_seeds"], ["ghost"])
        self.assertEqual(sub["node_count"], 6)

    def test_no_seed_matches_empty_result(self) -> None:
        """All seeds unknown yields an empty subgraph, not an error."""
        sub = self.explorer.extract_query_subgraph(["ghost1", "ghost2"])
        self.assertEqual(sub["seeds"], [])
        self.assertEqual(sub["missing_seeds"], ["ghost1", "ghost2"])
        self.assertEqual(sub["node_count"], 0)
        self.assertEqual(sub["edge_count"], 0)

    def test_empty_seeds_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.extract_query_subgraph([])

    def test_invalid_hops_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.extract_query_subgraph(["cc"], max_hops=0)

    def test_empty_graph(self) -> None:
        """Explorer over an empty graph returns an empty subgraph."""
        explorer = QuerySubgraphExplorer(engine_or_path=":memory:")
        self.addCleanup(explorer.engine.close)
        sub = explorer.extract_query_subgraph(["cc"])
        self.assertEqual(sub["node_count"], 0)
        self.assertEqual(sub["missing_seeds"], ["cc"])


class TestPersonalizedPageRank(unittest.TestCase):
    """Personalized PageRank relevance propagation from query seeds."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(self.engine.close)
        build_fixture(self.engine)
        self.explorer = QuerySubgraphExplorer(engine_or_path=self.engine)

    def test_exact_scores_fixture(self) -> None:
        """Scores match hand-computed PPR for the 8-node fixture.

        Power iteration converged values (networkx, alpha=0.85,
        weight='weight', teleport and dangling mass on the seed).
        """
        expected = {
            "cc": 0.336848,
            "a2": 0.182343,
            "a1": 0.150696,
            "a3": 0.135627,
            "bridge": 0.061032,
            "b1": 0.051877,
            "b2": 0.044096,
            "reg": 0.037481,
        }
        scores = self.explorer.compute_personalized_pagerank(["cc"], alpha=0.85)
        self.assertEqual(set(scores), set(expected))
        for node_id, value in expected.items():
            self.assertAlmostEqual(scores[node_id], value, places=6)

    def test_scores_sum_to_one(self) -> None:
        scores = self.explorer.compute_personalized_pagerank(["cc"])
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)

    def test_seed_ranks_first(self) -> None:
        """The seed entity must outrank every other node."""
        scores = self.explorer.compute_personalized_pagerank(["cc"])
        self.assertEqual(max(scores, key=scores.get), "cc")

    def test_two_node_chain_exact(self) -> None:
        """Chain s->t (weight 1.0): s = 1/(1+alpha), t = alpha/(1+alpha)."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        engine.add_node("s", "Seed", "Technology")
        engine.add_node("t", "Target", "Technology")
        engine.add_edge("e1", "s", "t", "accelerates", 1.0)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        scores = explorer.compute_personalized_pagerank(["s"], alpha=0.85)
        self.assertAlmostEqual(scores["s"], 1.0 / 1.85, places=6)
        self.assertAlmostEqual(scores["t"], 0.85 / 1.85, places=6)

    def test_two_seeds_split_teleport_mass(self) -> None:
        """Two disconnected chains: each seed chain gets half the teleport mass."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        for node_id in ("a", "b", "c", "d"):
            engine.add_node(node_id, node_id.upper(), "Technology")
        engine.add_edge("e1", "a", "b", "accelerates", 1.0)
        engine.add_edge("e2", "c", "d", "accelerates", 1.0)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        scores = explorer.compute_personalized_pagerank(["a", "c"], alpha=0.85)
        self.assertAlmostEqual(scores["a"], 0.5 / 1.85, places=6)
        self.assertAlmostEqual(scores["b"], 0.425 / 1.85, places=6)
        self.assertAlmostEqual(scores["c"], 0.5 / 1.85, places=6)
        self.assertAlmostEqual(scores["d"], 0.425 / 1.85, places=6)

    def test_unreachable_component_scores_zero(self) -> None:
        """Nodes in a component unreachable from any seed score exactly 0."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        for node_id in ("s", "t", "c", "d"):
            engine.add_node(node_id, node_id.upper(), "Technology")
        engine.add_edge("e1", "s", "t", "accelerates", 1.0)
        engine.add_edge("e2", "c", "d", "accelerates", 1.0)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        scores = explorer.compute_personalized_pagerank(["s"], alpha=0.85)
        self.assertEqual(scores["c"], 0.0)
        self.assertEqual(scores["d"], 0.0)

    def test_isolated_node_scores_zero(self) -> None:
        """A node with no edges at all scores exactly 0."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        engine.add_node("s", "S", "Technology")
        engine.add_node("t", "T", "Technology")
        engine.add_node("i", "I", "Technology")
        engine.add_edge("e1", "s", "t", "accelerates", 1.0)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        scores = explorer.compute_personalized_pagerank(["s"])
        self.assertEqual(scores["i"], 0.0)

    def test_empty_graph_returns_empty(self) -> None:
        explorer = QuerySubgraphExplorer(engine_or_path=":memory:")
        self.addCleanup(explorer.engine.close)
        self.assertEqual(explorer.compute_personalized_pagerank(["x"]), {})

    def test_unknown_seed_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.compute_personalized_pagerank(["ghost"])

    def test_empty_seeds_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.compute_personalized_pagerank([])

    def test_invalid_alpha_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.compute_personalized_pagerank(["cc"], alpha=0.0)
        with self.assertRaises(ValueError):
            self.explorer.compute_personalized_pagerank(["cc"], alpha=1.0)
        with self.assertRaises(ValueError):
            self.explorer.compute_personalized_pagerank(["cc"], alpha=1.5)


class TestStructuralHoles(unittest.TestCase):
    """Fringe node / structural hole detection in the query neighbourhood."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(self.engine.close)
        build_fixture(self.engine)
        self.explorer = QuerySubgraphExplorer(engine_or_path=self.engine)

    def test_ranking_order(self) -> None:
        """Expected order: a3 (bridge to core), a1 (low-degree core
        neighbour of the seed), bridge (cross-domain articulation),
        b1 (leaf), a2 (low-degree interior)."""
        holes = self.explorer.identify_structural_holes(
            ["cc"], top_n=5, max_hops=3
        )
        self.assertEqual(
            [h["node_id"] for h in holes], ["a3", "a1", "bridge", "b1", "a2"]
        )
        self.assertEqual([h["rank"] for h in holes], [1, 2, 3, 4, 5])

    def test_bridge_flags(self) -> None:
        """Articulation points are flagged is_bridge; leaves are low-degree."""
        holes = self.explorer.identify_structural_holes(["cc"], top_n=5, max_hops=3)
        by_id = {h["node_id"]: h for h in holes}
        self.assertTrue(by_id["a3"]["is_bridge"])
        self.assertTrue(by_id["bridge"]["is_bridge"])
        self.assertFalse(by_id["a1"]["is_bridge"])
        self.assertTrue(by_id["a1"]["low_degree"])
        self.assertTrue(by_id["b1"]["low_degree"])
        self.assertEqual(by_id["b1"]["degree"], 1)

    def test_seed_neighbour_tracking(self) -> None:
        """Fringe nodes directly attached to a seed report that seed."""
        holes = self.explorer.identify_structural_holes(["cc"], top_n=5, max_hops=3)
        by_id = {h["node_id"]: h for h in holes}
        self.assertEqual(by_id["a3"]["seed_neighbors"], ["cc"])
        self.assertEqual(by_id["a1"]["seed_neighbors"], ["cc"])
        self.assertEqual(by_id["bridge"]["seed_neighbors"], [])

    def test_top_n_limits_results(self) -> None:
        holes = self.explorer.identify_structural_holes(["cc"], top_n=2, max_hops=3)
        self.assertEqual([h["node_id"] for h in holes], ["a3", "a1"])

    def test_seeds_excluded_from_results(self) -> None:
        """Seeds themselves are never reported as fringe nodes."""
        holes = self.explorer.identify_structural_holes(
            ["cc", "b2"], top_n=10, max_hops=2
        )
        self.assertNotIn("cc", [h["node_id"] for h in holes])
        self.assertNotIn("b2", [h["node_id"] for h in holes])

    def test_cross_domain_bridge_detected(self) -> None:
        """The StrategicConcept 'Revenue Management' is surfaced as a
        cross-domain structural hole by its entity_type."""
        holes = self.explorer.identify_structural_holes(["cc"], top_n=5)
        bridge = next(h for h in holes if h["node_id"] == "bridge")
        self.assertEqual(bridge["entity_type"], "StrategicConcept")
        self.assertEqual(bridge["canonical_name"], "Revenue Management")

    def test_unknown_seed_returns_empty(self) -> None:
        self.assertEqual(
            self.explorer.identify_structural_holes(["ghost"]), []
        )

    def test_empty_seeds_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.identify_structural_holes([])

    def test_invalid_top_n_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explorer.identify_structural_holes(["cc"], top_n=0)

    def test_isolated_seed_no_holes(self) -> None:
        """A seed with no edges has an empty fringe."""
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        engine.add_node("solo", "Solo", "Technology")
        engine.add_node("other", "Other", "Technology")
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        self.assertEqual(explorer.identify_structural_holes(["solo"]), [])


class TestBridgeQuerySynthesis(unittest.TestCase):
    """Deterministic bridge literature search strings."""

    def test_contains_both_entities(self) -> None:
        q = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(
            "Airline Revenue Management", "Cold Chain Infrastructure"
        )
        self.assertIn('"airline revenue management"', q)
        self.assertIn('"cold chain infrastructure"', q)

    def test_contains_cross_domain_operators(self) -> None:
        q = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(
            "Fringe", "Core"
        )
        self.assertIn("cross-domain", q)
        self.assertIn("transfer", q)

    def test_target_sector_appended(self) -> None:
        q = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(
            "Fringe", "Core", target_sector="Maritime"
        )
        self.assertIn('"maritime"', q)
        self.assertIn("case study", q)

    def test_entities_lowercased(self) -> None:
        q = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(
            "Revenue Management", "Cold Chain Infrastructure"
        )
        self.assertNotIn("Revenue Management", q)
        self.assertIn("revenue management", q)

    def test_deterministic(self) -> None:
        args = ("Fringe", "Core", "Maritime")
        q1 = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(*args)
        q2 = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(*args)
        self.assertEqual(q1, q2)

    def test_blank_fringe_raises(self) -> None:
        with self.assertRaises(ValueError):
            QuerySubgraphExplorer.generate_orthogonal_bridge_queries("", "Core")

    def test_blank_core_raises(self) -> None:
        with self.assertRaises(ValueError):
            QuerySubgraphExplorer.generate_orthogonal_bridge_queries("Fringe", "  ")


class TestCLIBridgeQueriesWithHoles(unittest.TestCase):
    """End-to-end: detect a fringe node, then synthesise its bridge query."""

    def test_hole_to_query_pipeline(self) -> None:
        engine = PropertyGraphEngine(db_path=":memory:")
        self.addCleanup(engine.close)
        build_fixture(engine)
        explorer = QuerySubgraphExplorer(engine_or_path=engine)
        holes = explorer.identify_structural_holes(["cc"], top_n=1)
        fringe = holes[0]
        q = QuerySubgraphExplorer.generate_orthogonal_bridge_queries(
            fringe["canonical_name"],
            "Cold Chain Infrastructure",
            target_sector="Pharma Logistics",
        )
        self.assertIn(f'"{fringe["canonical_name"].lower()}"', q)
        self.assertIn('"cold chain infrastructure"', q)
        self.assertIn('"pharma logistics"', q)


class TestCLI(unittest.TestCase):
    """CLI `explore` command end-to-end against a temp database."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "cli_test.db"
        with PropertyGraphEngine(db_path=self.db_path) as engine:
            build_fixture(engine)

    def _run(self, *extra: str) -> subprocess.CompletedProcess:
        cmd = [
            sys.executable, *ENGINE_ARGS, "explore",
            "--seeds", "Cold Chain Infrastructure",
            "--hops", "3",
            "--db", str(self.db_path),
        ] + list(extra)
        return subprocess.run(
            cmd, capture_output=True, text=True, cwd=str(REPO_ROOT)
        )

    def test_explore_json(self) -> None:
        result = self._run("--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["seeds"], ["cc"])
        self.assertEqual(data["missing_seeds"], [])
        self.assertEqual(data["node_count"], 6)
        self.assertEqual(data["edge_count"], 6)
        self.assertAlmostEqual(
            data["personalized_pagerank"]["cc"], 0.336848, places=5
        )
        self.assertEqual(data["structural_holes"][0]["node_id"], "a3")
        self.assertTrue(data["structural_holes"][0]["is_bridge"])

    def test_explore_human_readable(self) -> None:
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("seeds found: ['cc']", result.stdout)
        self.assertIn("personalized PageRank", result.stdout)
        self.assertIn("structural holes / fringe nodes", result.stdout)
        self.assertIn("Revenue Management", result.stdout)

    def test_explore_missing_seed_graceful(self) -> None:
        result = self._run("--seeds", "Ghost Entity")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("missing seeds: ['Ghost Entity']", result.stdout)

    def test_explore_empty_db_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_db = Path(tmp) / "empty.db"
            with PropertyGraphEngine(db_path=empty_db):
                cmd = [
                    sys.executable, *ENGINE_ARGS, "explore",
                    "--seeds", "Cold Chain Infrastructure",
                    "--hops", "2",
                    "--db", str(empty_db),
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, cwd=str(REPO_ROOT)
                )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("seeds found: none", result.stdout)
            self.assertIn("nodes: 0", result.stdout)


class TestFrontierTraversal(unittest.TestCase):
    """Tests for frontier-centric adaptive multi-hop traversal."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        build_fixture(self.engine)
        self.explorer = QuerySubgraphExplorer(engine_or_path=self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def test_identify_subgraph_frontier_nodes(self) -> None:
        """Correctly identifies border nodes connecting outward to main graph."""
        # Case subgraph: {cc, a1, a2, a3}
        case_nodes = ["cc", "a1", "a2", "a3"]
        frontier = self.explorer.identify_subgraph_frontier_nodes(case_nodes)
        
        # 'a3' has an edge to 'bridge' (which is not in case_nodes)
        frontier_ids = [f["node_id"] for f in frontier]
        self.assertIn("a3", frontier_ids)
        
        a3_info = next(f for f in frontier if f["node_id"] == "a3")
        self.assertEqual(a3_info["canonical_name"], "Telematics Platform")
        self.assertGreaterEqual(a3_info["external_degree"], 1)
        self.assertIn("bridge", a3_info["external_neighbors"])

    def test_extract_frontier_adaptive_subgraph(self) -> None:
        """Traverses outward from frontier nodes into the wider graph with noise controls."""
        case_nodes = ["cc", "a1", "a2", "a3"]
        res = self.explorer.extract_frontier_adaptive_subgraph(
            case_subgraph_nodes=case_nodes,
            max_hops=3,
            beam_width=4,
        )

        self.assertEqual(res["case_subgraph_nodes"], sorted(["cc", "a1", "a2", "a3"]))
        frontier_ids = [f["node_id"] for f in res["frontier_nodes"]]
        self.assertIn("a3", frontier_ids)

        # External nodes reached from a3: 'bridge', 'b1', 'b2'
        ext_ids = [n["node_id"] for n in res["external_nodes"]]
        self.assertIn("bridge", ext_ids)
        self.assertIn("b1", ext_ids)

        # Broad Permissive Schema check: bridge (StrategicConcept) and b1 (Industry) are preserved
        bridge_node = next(n for n in res["external_nodes"] if n["node_id"] == "bridge")
        self.assertEqual(bridge_node["entity_type"], "StrategicConcept")

        # Check frontier paths
        self.assertGreater(len(res["frontier_paths"]), 0)
        origins = {p["origin_frontier_node"] for p in res["frontier_paths"]}
        self.assertIn("a3", origins)

        # Check metrics
        metrics = res["metrics"]
        self.assertEqual(metrics["case_node_count"], 4)
        self.assertGreater(metrics["external_node_count"], 0)
        self.assertEqual(metrics["total_nodes"], 4 + len(res["external_nodes"]))

    def test_validation_errors(self) -> None:
        """Validates input constraints."""
        with self.assertRaises(ValueError):
            self.explorer.identify_subgraph_frontier_nodes([])
        with self.assertRaises(ValueError):
            self.explorer.extract_frontier_adaptive_subgraph([], max_hops=2)
        with self.assertRaises(ValueError):
            self.explorer.extract_frontier_adaptive_subgraph(["cc"], max_hops=0)
        with self.assertRaises(ValueError):
            self.explorer.extract_frontier_adaptive_subgraph(["cc"], max_hops=2, beam_width=0)

