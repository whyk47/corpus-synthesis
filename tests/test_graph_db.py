#!/usr/bin/env python3
"""Unit tests for Embedded Property Graph Engine (CS07 & CS09)."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from corpus_synthesis.graph_db import (
    VALID_ENTITY_TYPES,
    VALID_RELATIONSHIP_TYPES,
    PropertyGraphEngine,
)


class TestNodeOperations(unittest.TestCase):
    """Test node insertion, retrieval, validation, and deletion."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")

    def tearDown(self) -> None:
        self.engine.close()

    def test_add_valid_nodes_all_types(self) -> None:
        """Verify all permitted entity types can be inserted."""
        for i, entity_type in enumerate(sorted(VALID_ENTITY_TYPES)):
            node_id = f"node_{i}"
            res = self.engine.add_node(
                node_id=node_id,
                canonical_name=f"Entity {i}",
                entity_type=entity_type,
                description=f"Description for {entity_type}",
                metadata={"test_index": i},
            )
            self.assertEqual(res["node_id"], node_id)
            self.assertEqual(res["entity_type"], entity_type)

            fetched = self.engine.get_node(node_id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched["canonical_name"], f"Entity {i}")
            self.assertEqual(fetched["entity_type"], entity_type)
            self.assertEqual(fetched["metadata"]["test_index"], i)

    def test_add_node_invalid_entity_type(self) -> None:
        """Verify invalid entity type raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            self.engine.add_node(
                node_id="invalid_1",
                canonical_name="Invalid Node",
                entity_type="NonExistentType",
            )
        self.assertIn("Invalid entity_type", str(ctx.exception))

    def test_add_node_upsert(self) -> None:
        """Verify adding an existing node ID updates fields without duplicate error."""
        self.engine.add_node(
            node_id="tech_1",
            canonical_name="Old Name",
            entity_type="Technology",
            description="Old Desc",
        )
        self.engine.add_node(
            node_id="tech_1",
            canonical_name="New Name",
            entity_type="Technology",
            description="Updated Desc",
            metadata={"version": 2},
        )
        node = self.engine.get_node("tech_1")
        self.assertIsNotNone(node)
        assert node is not None
        self.assertEqual(node["canonical_name"], "New Name")
        self.assertEqual(node["description"], "Updated Desc")
        self.assertEqual(node["metadata"]["version"], 2)

    def test_delete_node(self) -> None:
        """Verify node deletion."""
        self.engine.add_node(
            node_id="to_delete",
            canonical_name="Delete Me",
            entity_type="Metric",
        )
        self.assertTrue(self.engine.delete_node("to_delete"))
        self.assertIsNone(self.engine.get_node("to_delete"))
        # Second delete should return False (row not found)
        self.assertFalse(self.engine.delete_node("to_delete"))


class TestEdgeOperations(unittest.TestCase):
    """Test edge insertion, foreign keys, validation, and cascade deletion."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        # Seed two base nodes
        self.engine.add_node("company_a", "Company A", "Company")
        self.engine.add_node("tech_b", "Technology B", "Technology")

    def tearDown(self) -> None:
        self.engine.close()

    def test_add_valid_edges_all_types(self) -> None:
        """Verify all valid relationship types can be created."""
        for i, rel in enumerate(sorted(VALID_RELATIONSHIP_TYPES)):
            edge_id = f"edge_{i}"
            res = self.engine.add_edge(
                edge_id=edge_id,
                source_node="company_a",
                target_node="tech_b",
                relationship_type=rel,
                weight=0.75,
                supporting_claim_id=f"claim_{i}",
                metadata={"rel_idx": i},
            )
            self.assertEqual(res["edge_id"], edge_id)
            self.assertEqual(res["relationship_type"], rel)
            self.assertEqual(res["weight"], 0.75)

            edge = self.engine.get_edge(edge_id)
            self.assertIsNotNone(edge)
            assert edge is not None
            self.assertEqual(edge["relationship_type"], rel)
            self.assertEqual(edge["supporting_claim_id"], f"claim_{i}")
            self.assertEqual(edge["metadata"]["rel_idx"], i)

    def test_add_edge_invalid_relationship_type(self) -> None:
        """Verify invalid relationship type raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            self.engine.add_edge(
                edge_id="bad_edge",
                source_node="company_a",
                target_node="tech_b",
                relationship_type="influences",  # not in allowed types
            )
        self.assertIn("Invalid relationship_type", str(ctx.exception))

    def test_add_edge_foreign_key_violation(self) -> None:
        """Verify referencing non-existent nodes raises IntegrityError."""
        with self.assertRaises(sqlite3.IntegrityError):
            self.engine.add_edge(
                edge_id="fk_fail_1",
                source_node="non_existent_source",
                target_node="tech_b",
                relationship_type="accelerates",
            )

        with self.assertRaises(sqlite3.IntegrityError):
            self.engine.add_edge(
                edge_id="fk_fail_2",
                source_node="company_a",
                target_node="non_existent_target",
                relationship_type="accelerates",
            )

    def test_cascade_delete_on_node_removal(self) -> None:
        """Verify deleting a node cascade-deletes its associated edges."""
        self.engine.add_edge(
            edge_id="edge_cascade",
            source_node="company_a",
            target_node="tech_b",
            relationship_type="accelerates",
        )
        self.assertIsNotNone(self.engine.get_edge("edge_cascade"))

        # Delete source node
        self.engine.delete_node("company_a")
        self.assertIsNone(self.engine.get_node("company_a"))
        # Associated edge should now be deleted
        self.assertIsNone(self.engine.get_edge("edge_cascade"))


class TestNetworkXExport(unittest.TestCase):
    """Test graph conversion to NetworkX DiGraph."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.engine.add_node("n1", "Node One", "Company", description="First", metadata={"m": 1})
        self.engine.add_node("n2", "Node Two", "Technology", description="Second", metadata={"m": 2})
        self.engine.add_edge("e1", "n1", "n2", "accelerates", weight=0.85, metadata={"k": "v"})

    def tearDown(self) -> None:
        self.engine.close()

    def test_to_networkx(self) -> None:
        """Verify DiGraph structure and preserved node/edge attributes."""
        G = self.engine.to_networkx()
        self.assertIsInstance(G, nx.DiGraph)
        self.assertEqual(G.number_of_nodes(), 2)
        self.assertEqual(G.number_of_edges(), 1)

        node_n1 = G.nodes["n1"]
        self.assertEqual(node_n1["canonical_name"], "Node One")
        self.assertEqual(node_n1["entity_type"], "Company")
        self.assertEqual(node_n1["description"], "First")
        self.assertEqual(node_n1["metadata"]["m"], 1)

        edge_data = G.get_edge_data("n1", "n2")
        self.assertEqual(edge_data["relationship_type"], "accelerates")
        self.assertEqual(edge_data["weight"], 0.85)
        self.assertEqual(edge_data["metadata"]["k"], "v")


class TestMultiHopPathFinding(unittest.TestCase):
    """Test multi-hop path finding for k=2, k=3, and path weight composite scoring."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        # Build causal graph:
        # A: Maersk (Company)
        # B: Green_Methanol (Technology)
        # C: Scope_1_Emissions (Metric)
        # D: EU_ETS_Compliance (RegulatoryRule)
        # E: Green_Corridor_Advantage (StrategicConcept)
        # F: Ammonia_Power (Technology) - alternative branch
        self.engine.add_node("maersk", "Maersk", "Company")
        self.engine.add_node("green_methanol", "Green Methanol", "Technology")
        self.engine.add_node("scope_1", "Scope 1 Emissions", "Metric")
        self.engine.add_node("eu_ets", "EU ETS Maritime", "RegulatoryRule")
        self.engine.add_node("green_corridor", "Green Corridor Advantage", "StrategicConcept")
        self.engine.add_node("ammonia", "Ammonia Propulsion", "Technology")

        # Primary chain:
        # maersk --[accelerates, 0.9]--> green_methanol
        # green_methanol --[bottlenecks, 0.8]--> scope_1
        # scope_1 --[regulates, 0.7]--> eu_ets
        # eu_ets --[manifests_in, 0.6]--> green_corridor
        self.engine.add_edge("e_m_gm", "maersk", "green_methanol", "accelerates", weight=0.9)
        self.engine.add_edge("e_gm_s1", "green_methanol", "scope_1", "bottlenecks", weight=0.8)
        self.engine.add_edge("e_s1_ets", "scope_1", "eu_ets", "regulates", weight=0.7)
        self.engine.add_edge("e_ets_gc", "eu_ets", "green_corridor", "manifests_in", weight=0.6)

        # Secondary branch:
        # maersk --[disrupts, 0.5]--> ammonia
        # ammonia --[manifests_in, 0.4]--> scope_1
        self.engine.add_edge("e_m_amm", "maersk", "ammonia", "disrupts", weight=0.5)
        self.engine.add_edge("e_amm_s1", "ammonia", "scope_1", "manifests_in", weight=0.4)

    def tearDown(self) -> None:
        self.engine.close()

    def test_find_two_hop_paths_k2(self) -> None:
        """Verify discovery of 2-hop causal paths (k=2) with composite weights."""
        paths = self.engine.find_multi_hop_paths("maersk", max_hops=2, min_hops=2)
        # Expected two 2-hop paths ending at 'scope_1':
        # 1. maersk -> green_methanol -> scope_1: weight = 0.9 * 0.8 = 0.72
        # 2. maersk -> ammonia -> scope_1: weight = 0.5 * 0.4 = 0.20
        self.assertEqual(len(paths), 2)

        # Paths should be sorted descending by composite_weight
        path1, path2 = paths[0], paths[1]
        self.assertEqual(path1["end_node"], "scope_1")
        self.assertEqual(path1["hops"], 2)
        self.assertEqual(path1["nodes"], ["maersk", "green_methanol", "scope_1"])
        self.assertEqual(path1["relationships"], ["accelerates", "bottlenecks"])
        self.assertAlmostEqual(path1["composite_weight"], 0.72, places=4)
        self.assertIn("maersk --[accelerates]--> green_methanol --[bottlenecks]--> scope_1", path1["chain"])

        self.assertEqual(path2["end_node"], "scope_1")
        self.assertEqual(path2["hops"], 2)
        self.assertEqual(path2["nodes"], ["maersk", "ammonia", "scope_1"])
        self.assertAlmostEqual(path2["composite_weight"], 0.20, places=4)

    def test_find_three_hop_paths_k3(self) -> None:
        """Verify discovery of 3-hop causal paths (k=3) with composite weights."""
        paths = self.engine.find_multi_hop_paths("maersk", max_hops=3, min_hops=3)
        # Expected two 3-hop paths ending at 'eu_ets':
        # 1. maersk -> green_methanol -> scope_1 -> eu_ets: 0.9 * 0.8 * 0.7 = 0.504
        # 2. maersk -> ammonia -> scope_1 -> eu_ets: 0.5 * 0.4 * 0.7 = 0.140
        self.assertEqual(len(paths), 2)

        p1, p2 = paths[0], paths[1]
        self.assertEqual(p1["end_node"], "eu_ets")
        self.assertEqual(p1["hops"], 3)
        self.assertEqual(p1["nodes"], ["maersk", "green_methanol", "scope_1", "eu_ets"])
        self.assertAlmostEqual(p1["composite_weight"], 0.504, places=4)

        self.assertEqual(p2["end_node"], "eu_ets")
        self.assertEqual(p2["hops"], 3)
        self.assertEqual(p2["nodes"], ["maersk", "ammonia", "scope_1", "eu_ets"])
        self.assertAlmostEqual(p2["composite_weight"], 0.140, places=4)

    def test_multi_hop_min_weight_filtering(self) -> None:
        """Verify min_weight filters out weaker paths."""
        # Minimum weight 0.3 should keep 0.504 path, but drop 0.140 path
        paths = self.engine.find_multi_hop_paths("maersk", max_hops=3, min_hops=3, min_weight=0.3)
        self.assertEqual(len(paths), 1)
        self.assertAlmostEqual(paths[0]["composite_weight"], 0.504, places=4)

    def test_target_node_filter(self) -> None:
        """Verify target_node_id restricts destination to specified entity."""
        paths = self.engine.find_multi_hop_paths(
            "maersk", max_hops=4, min_hops=2, target_node_id="green_corridor"
        )
        # Only paths leading to green_corridor should be returned
        self.assertTrue(len(paths) > 0)
        for p in paths:
            self.assertEqual(p["end_node"], "green_corridor")

    def test_cycle_avoidance(self) -> None:
        """Verify cyclical edges do not cause infinite loops or repeated nodes."""
        # Add a backward cycle: eu_ets -> maersk
        self.engine.add_edge("e_cycle", "eu_ets", "maersk", "accelerates", weight=0.5)

        paths = self.engine.find_multi_hop_paths("maersk", max_hops=4, min_hops=2)
        for p in paths:
            # Nodes in any simple path must be unique
            self.assertEqual(len(p["nodes"]), len(set(p["nodes"])))

    def test_nonexistent_start_node(self) -> None:
        """Verify start_node not in graph returns empty list."""
        paths = self.engine.find_multi_hop_paths("unknown_node", max_hops=3)
        self.assertEqual(paths, [])


class TestPageRankCentrality(unittest.TestCase):
    """Test PageRank algorithm for identifying bridge and core nodes."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.engine.add_node("hub", "Strategic Hub", "StrategicConcept")
        self.engine.add_node("feeder_1", "Feeder 1", "Company")
        self.engine.add_node("feeder_2", "Feeder 2", "Technology")
        self.engine.add_node("feeder_3", "Feeder 3", "Industry")
        self.engine.add_node("leaf", "Downstream Leaf", "Metric")

        # Feeders point to hub, hub points to leaf
        self.engine.add_edge("e1", "feeder_1", "hub", "manifests_in", weight=1.0)
        self.engine.add_edge("e2", "feeder_2", "hub", "manifests_in", weight=1.0)
        self.engine.add_edge("e3", "feeder_3", "hub", "manifests_in", weight=1.0)
        self.engine.add_edge("e4", "hub", "leaf", "accelerates", weight=1.0)

    def tearDown(self) -> None:
        self.engine.close()

    def test_pagerank_computation(self) -> None:
        """Verify PageRank scores sum to 1.0 and hub/leaf have higher scores than source feeders."""
        scores = self.engine.compute_pagerank(alpha=0.85)
        self.assertEqual(len(scores), 5)
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=4)

        # Feeders only have outgoing edges, so hub and leaf receive more flow
        self.assertGreater(scores["hub"], scores["feeder_1"])
        self.assertGreater(scores["hub"], scores["feeder_2"])
        self.assertGreater(scores["leaf"], scores["feeder_1"])

    def test_pagerank_empty_graph(self) -> None:
        """Verify empty graph returns empty dictionary."""
        empty_engine = PropertyGraphEngine(db_path=":memory:")
        scores = empty_engine.compute_pagerank()
        self.assertEqual(scores, {})
        empty_engine.close()


class TestEgoSubgraph(unittest.TestCase):
    """Test ego network extraction around a focal entity."""

    def setUp(self) -> None:
        self.engine = PropertyGraphEngine(db_path=":memory:")
        self.engine.add_node("c0", "Center Node", "Company")
        self.engine.add_node("n1", "Neighbor 1", "Technology")
        self.engine.add_node("n2", "Neighbor 2", "Metric")
        self.engine.add_node("f1", "Far Node 1", "StrategicConcept")

        self.engine.add_edge("e01", "c0", "n1", "accelerates", weight=0.9)
        self.engine.add_edge("e02", "n2", "c0", "regulates", weight=0.8)
        self.engine.add_edge("e1f", "n1", "f1", "manifests_in", weight=0.7)

    def tearDown(self) -> None:
        self.engine.close()

    def test_ego_subgraph_radius_1(self) -> None:
        """Verify radius=1 extracts center and direct 1-hop neighbors."""
        ego = self.engine.get_ego_subgraph("c0", radius=1, undirected=True)
        self.assertEqual(ego["center_node"], "c0")
        self.assertEqual(ego["radius"], 1)
        node_ids = {n["node_id"] for n in ego["nodes"]}
        self.assertEqual(node_ids, {"c0", "n1", "n2"})
        self.assertNotIn("f1", node_ids)

    def test_ego_subgraph_radius_2(self) -> None:
        """Verify radius=2 includes 2-hop neighbor f1."""
        ego = self.engine.get_ego_subgraph("c0", radius=2, undirected=True)
        node_ids = {n["node_id"] for n in ego["nodes"]}
        self.assertEqual(node_ids, {"c0", "n1", "n2", "f1"})

    def test_ego_subgraph_not_found(self) -> None:
        """Verify non-existent entity raises KeyError."""
        with self.assertRaises(KeyError):
            self.engine.get_ego_subgraph("missing_entity")


class TestFileDatabasePersistence(unittest.TestCase):
    """Test persistence across separate engine instances on disk."""

    def test_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_persist.db"

            # Instance 1: write nodes and edges
            with PropertyGraphEngine(db_path=db_file) as engine1:
                engine1.add_node("node_a", "Node A", "Company")
                engine1.add_node("node_b", "Node B", "Technology")
                engine1.add_node("node_c", "Node C", "Metric")
                engine1.add_edge("e_ab", "node_a", "node_b", "accelerates", weight=0.8)
                engine1.add_edge("e_bc", "node_b", "node_c", "bottlenecks", weight=0.6)

            # Instance 2: read from disk and query
            with PropertyGraphEngine(db_path=db_file) as engine2:
                stats = engine2.stats()
                self.assertEqual(stats["node_count"], 3)
                self.assertEqual(stats["edge_count"], 2)

                paths = engine2.find_multi_hop_paths("node_a", max_hops=2, min_hops=2)
                self.assertEqual(len(paths), 1)
                self.assertEqual(paths[0]["end_node"], "node_c")
                self.assertAlmostEqual(paths[0]["composite_weight"], 0.48, places=4)


if __name__ == "__main__":
    unittest.main()
