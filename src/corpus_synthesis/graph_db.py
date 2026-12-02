#!/usr/bin/env python3
"""Embedded Property Graph Engine for Corpus Synthesis & Strategic Casing.

Provides an embedded, zero-server property graph engine utilizing SQLite
for persistent node/edge storage and NetworkX for in-memory graph algorithms
(multi-hop causal traversals, PageRank centrality, BFS ego networks, composite path weights).

Database: corpus_synthesis/corpus_synthesis.db (SQLite)
"""

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import networkx as nx

from .config import DB_PATH as DEFAULT_DB_PATH

VALID_ENTITY_TYPES: Set[str] = {
    "Bottleneck",
    "Channel",
    "Company",
    "ConsumptionOccasion",
    "CustomerFriction",
    "CustomerNeed_JTBD",
    "CustomerSegment",
    "DriverTreeMetric",
    "EcosystemPartner",
    "Geography",
    "Industry",
    "Market",
    "Metric",
    "OperationalRelay",
    "OpportunityAssessment",
    "Product",
    "ProductFeature",
    "RegulatoryRule",
    "RiskMitigation",
    "SourceDocument",
    "StrategicConcept",
    "StrategicPillar",
    "Technology",
    "ValueProposition",
}

VALID_RELATIONSHIP_TYPES: Set[str] = {
    "accelerates",
    "active_during",
    "bottlenecks",
    "constrained_by",
    "coordinated_by",
    "couples_with",
    "decomposes_into",
    "delivers_value_proposition",
    "disrupts",
    "distributed_through",
    "evaluated_in",
    "experiences_need",
    "faces_friction",
    "features",
    "located_in",
    "manifests_in",
    "mitigates",
    "mitigated_by",
    "partners_with",
    "produces",
    "proven_by",
    "quantified_by",
    "regulates",
    "resolves_friction",
    "satisfies_job",
    "sells",
    "serves",
    "sourced_from",
    "substitutes",
    "substitutes_for",
    "targets",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kg_nodes (
    node_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    entity_type TEXT NOT NULL CHECK(entity_type IN (
        'Bottleneck', 'Channel', 'Company', 'ConsumptionOccasion', 'CustomerFriction',
        'CustomerNeed_JTBD', 'CustomerSegment', 'DriverTreeMetric', 'EcosystemPartner',
        'Geography', 'Industry', 'Market', 'Metric', 'OperationalRelay',
        'OpportunityAssessment', 'Product', 'ProductFeature', 'RegulatoryRule',
        'RiskMitigation', 'SourceDocument', 'StrategicConcept', 'StrategicPillar',
        'Technology', 'ValueProposition'
    )),
    description TEXT,
    metadata_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS kg_edges (
    edge_id TEXT PRIMARY KEY,
    source_node TEXT NOT NULL REFERENCES kg_nodes(node_id) ON DELETE CASCADE,
    target_node TEXT NOT NULL REFERENCES kg_nodes(node_id) ON DELETE CASCADE,
    relationship_type TEXT NOT NULL CHECK(relationship_type IN (
        'accelerates', 'active_during', 'bottlenecks', 'constrained_by',
        'coordinated_by', 'couples_with', 'decomposes_into',
        'delivers_value_proposition', 'disrupts', 'distributed_through',
        'evaluated_in', 'experiences_need', 'faces_friction', 'features',
        'located_in', 'manifests_in', 'mitigates', 'mitigated_by',
        'partners_with', 'produces', 'proven_by', 'quantified_by',
        'regulates', 'resolves_friction', 'satisfies_job', 'sells',
        'serves', 'sourced_from', 'substitutes', 'substitutes_for', 'targets'
    )),
    weight REAL DEFAULT 1.0,
    supporting_claim_id TEXT,
    metadata_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_kg_nodes_entity_type ON kg_nodes(entity_type);
CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_node);
CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_node);
CREATE INDEX IF NOT EXISTS idx_kg_edges_rel_type ON kg_edges(relationship_type);
"""


class PropertyGraphEngine:
    """Embedded property graph engine backed by SQLite and NetworkX."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        """Initialise property graph engine with database path.
        
        Args:
            db_path: Path to SQLite database file or ':memory:'. Defaults to
                corpus_synthesis/corpus_synthesis.db.
        """
        if db_path is None:
            self.db_path: Union[str, Path] = DEFAULT_DB_PATH
        elif isinstance(db_path, str) and db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = Path(db_path)

        self._is_memory = self.db_path == ":memory:"
        if not self._is_memory and isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 30000;")
        self._conn.execute("PRAGMA foreign_keys = ON;")

        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Return active database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA busy_timeout = 30000;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
        return self._conn

    def _init_schema(self) -> None:
        """Initialise database tables, indexes, and migrate legacy schemas."""
        conn = self._get_connection()
        conn.executescript(SCHEMA_SQL)
        cursor = conn.cursor()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='kg_nodes';")
        row = cursor.fetchone()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='kg_edges';")
        edge_row = cursor.fetchone()
        if (row and "ProductFeature" not in row[0]) or (edge_row and "produces" not in edge_row[0]):
            self._migrate_schema()
        conn.commit()

    def _migrate_schema(self) -> None:
        """Migrate legacy tables with narrow CHECK constraints to comprehensive ontology schema."""
        conn = self._get_connection()
        entity_types_sql = ", ".join(f"'{t}'" for t in sorted(VALID_ENTITY_TYPES))
        rel_types_sql = ", ".join(f"'{r}'" for r in sorted(VALID_RELATIONSHIP_TYPES))

        migration_sql = f"""
        PRAGMA foreign_keys = OFF;
        BEGIN TRANSACTION;

        CREATE TABLE IF NOT EXISTS kg_nodes_migrated (
            node_id TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL,
            entity_type TEXT NOT NULL CHECK(entity_type IN ({entity_types_sql})),
            description TEXT,
            metadata_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT OR IGNORE INTO kg_nodes_migrated (node_id, canonical_name, entity_type, description, metadata_json, created_at)
        SELECT node_id, canonical_name, entity_type, description, metadata_json, created_at FROM kg_nodes;
        DROP TABLE kg_nodes;
        ALTER TABLE kg_nodes_migrated RENAME TO kg_nodes;

        CREATE TABLE IF NOT EXISTS kg_edges_migrated (
            edge_id TEXT PRIMARY KEY,
            source_node TEXT NOT NULL REFERENCES kg_nodes(node_id) ON DELETE CASCADE,
            target_node TEXT NOT NULL REFERENCES kg_nodes(node_id) ON DELETE CASCADE,
            relationship_type TEXT NOT NULL CHECK(relationship_type IN ({rel_types_sql})),
            weight REAL DEFAULT 1.0,
            supporting_claim_id TEXT,
            metadata_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT OR IGNORE INTO kg_edges_migrated (edge_id, source_node, target_node, relationship_type, weight, supporting_claim_id, metadata_json, created_at)
        SELECT edge_id, source_node, target_node, relationship_type, weight, supporting_claim_id, metadata_json, created_at FROM kg_edges;
        DROP TABLE kg_edges;
        ALTER TABLE kg_edges_migrated RENAME TO kg_edges;

        CREATE INDEX IF NOT EXISTS idx_kg_nodes_entity_type ON kg_nodes(entity_type);
        CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_node);
        CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_node);
        CREATE INDEX IF NOT EXISTS idx_kg_edges_rel_type ON kg_edges(relationship_type);

        COMMIT;
        PRAGMA foreign_keys = ON;
        """
        conn.executescript(migration_sql)
        conn.commit()

    def add_node(
        self,
        node_id: str,
        canonical_name: str,
        entity_type: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Add or update an entity node in the knowledge graph.

        Args:
            node_id: Unique string identifier for node.
            canonical_name: Human-readable standard entity name.
            entity_type: One of ('Bottleneck', 'Channel', 'Company', 'CustomerSegment',
                'EcosystemPartner', 'Geography', 'Industry', 'Market', 'Metric',
                'RegulatoryRule', 'StrategicConcept', 'StrategicPillar', 'Technology').
            description: Optional textual description or context.
            metadata: Optional dictionary of arbitrary metadata.

        Returns:
            Dictionary representing stored node.

        Raises:
            ValueError: If entity_type is invalid.
        """
        if entity_type not in VALID_ENTITY_TYPES:
            raise ValueError(
                f"Invalid entity_type '{entity_type}'. Must be one of: {sorted(VALID_ENTITY_TYPES)}"
            )

        metadata_json = json.dumps(metadata) if metadata is not None else None

        sql = """
        INSERT INTO kg_nodes (node_id, canonical_name, entity_type, description, metadata_json)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(node_id) DO UPDATE SET
            canonical_name = excluded.canonical_name,
            entity_type = excluded.entity_type,
            description = excluded.description,
            metadata_json = excluded.metadata_json;
        """

        conn = self._get_connection()
        conn.execute(
            sql,
            (node_id, canonical_name, entity_type, description, metadata_json),
        )
        conn.commit()

        return {
            "node_id": node_id,
            "canonical_name": canonical_name,
            "entity_type": entity_type,
            "description": description,
            "metadata": metadata or {},
        }

    def add_edge(
        self,
        edge_id: str,
        source_node: str,
        target_node: str,
        relationship_type: str,
        weight: float = 1.0,
        supporting_claim_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Add or update a directed relationship edge in the knowledge graph.

        Args:
            edge_id: Unique string identifier for edge.
            source_node: Identifier of origin node.
            target_node: Identifier of destination node.
            relationship_type: One of ('accelerates', 'bottlenecks', 'couples_with',
                'decomposes_into', 'disrupts', 'distributed_through', 'located_in',
                'manifests_in', 'mitigates', 'partners_with', 'regulates', 'serves',
                'sourced_from', 'substitutes', 'targets').
            weight: Confidence or strength weight (default 1.0).
            supporting_claim_id: Optional claim ID supporting this relation.
            metadata: Optional dictionary of arbitrary metadata.

        Returns:
            Dictionary representing stored edge.

        Raises:
            ValueError: If relationship_type is invalid.
            sqlite3.IntegrityError: If source or target node does not exist.
        """
        if relationship_type not in VALID_RELATIONSHIP_TYPES:
            raise ValueError(
                f"Invalid relationship_type '{relationship_type}'. Must be one of: {sorted(VALID_RELATIONSHIP_TYPES)}"
            )

        metadata_json = json.dumps(metadata) if metadata is not None else None

        sql = """
        INSERT INTO kg_edges (
            edge_id, source_node, target_node, relationship_type, weight,
            supporting_claim_id, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(edge_id) DO UPDATE SET
            source_node = excluded.source_node,
            target_node = excluded.target_node,
            relationship_type = excluded.relationship_type,
            weight = excluded.weight,
            supporting_claim_id = excluded.supporting_claim_id,
            metadata_json = excluded.metadata_json;
        """

        conn = self._get_connection()
        conn.execute(
            sql,
            (
                edge_id,
                source_node,
                target_node,
                relationship_type,
                float(weight),
                supporting_claim_id,
                metadata_json,
            ),
        )
        conn.commit()

        return {
            "edge_id": edge_id,
            "source_node": source_node,
            "target_node": target_node,
            "relationship_type": relationship_type,
            "weight": float(weight),
            "supporting_claim_id": supporting_claim_id,
            "metadata": metadata or {},
        }

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve node by ID."""
        sql = "SELECT * FROM kg_nodes WHERE node_id = ?"
        conn = self._get_connection()
        row = conn.execute(sql, (node_id,)).fetchone()
        if row is None:
            return None
        return {
            "node_id": row["node_id"],
            "canonical_name": row["canonical_name"],
            "entity_type": row["entity_type"],
            "description": row["description"],
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            "created_at": row["created_at"],
        }

    def get_edge(self, edge_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve edge by ID."""
        sql = "SELECT * FROM kg_edges WHERE edge_id = ?"
        conn = self._get_connection()
        row = conn.execute(sql, (edge_id,)).fetchone()
        if row is None:
            return None
        return {
            "edge_id": row["edge_id"],
            "source_node": row["source_node"],
            "target_node": row["target_node"],
            "relationship_type": row["relationship_type"],
            "weight": float(row["weight"]),
            "supporting_claim_id": row["supporting_claim_id"],
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            "created_at": row["created_at"],
        }

    def delete_node(self, node_id: str) -> bool:
        """Delete node by ID. Cascade-deletes connected edges."""
        sql = "DELETE FROM kg_nodes WHERE node_id = ?"
        conn = self._get_connection()
        cur = conn.execute(sql, (node_id,))
        conn.commit()
        return cur.rowcount > 0

    def delete_edge(self, edge_id: str) -> bool:
        """Delete edge by ID."""
        sql = "DELETE FROM kg_edges WHERE edge_id = ?"
        conn = self._get_connection()
        cur = conn.execute(sql, (edge_id,))
        conn.commit()
        return cur.rowcount > 0

    def to_networkx(self) -> nx.DiGraph:
        """Load graph into NetworkX DiGraph for analytical algorithms.

        Returns:
            NetworkX DiGraph with node and edge attributes populated.
        """
        G = nx.DiGraph()
        conn = self._get_connection()
        # Add nodes
        node_cur = conn.execute(
            "SELECT node_id, canonical_name, entity_type, description, metadata_json, created_at FROM kg_nodes"
        )
        for row in node_cur.fetchall():
            meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            G.add_node(
                row["node_id"],
                canonical_name=row["canonical_name"],
                entity_type=row["entity_type"],
                description=row["description"],
                metadata=meta,
                created_at=row["created_at"],
            )

        # Add edges
        edge_cur = conn.execute(
            "SELECT edge_id, source_node, target_node, relationship_type, weight, supporting_claim_id, metadata_json, created_at FROM kg_edges ORDER BY weight ASC"
        )
        for row in edge_cur.fetchall():
            meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            G.add_edge(
                row["source_node"],
                row["target_node"],
                edge_id=row["edge_id"],
                relationship_type=row["relationship_type"],
                weight=float(row["weight"]) if row["weight"] is not None else 1.0,
                supporting_claim_id=row["supporting_claim_id"],
                metadata=meta,
                created_at=row["created_at"],
            )

        return G

    def find_multi_hop_paths(
        self,
        start_node_id: str,
        max_hops: int = 3,
        min_weight: float = 0.0,
        min_hops: int = 2,
        target_node_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Discover multi-hop causal paths connecting distant entities.

        Traverses directed edges to find paths of length k between min_hops
        and max_hops, calculating composite multiplicative path weights.

        Args:
            start_node_id: Node ID where traversal originates.
            max_hops: Maximum path length in edges (default 3).
            min_weight: Minimum composite path weight threshold (default 0.0).
            min_hops: Minimum path length in edges (default 2).
            target_node_id: Optional target node ID to restrict destinations.

        Returns:
            List of path dictionaries sorted by composite_weight descending.
        """
        G = self.to_networkx()
        if start_node_id not in G:
            return []

        effective_min_hops = min(min_hops, max_hops) if max_hops > 0 else min_hops
        results: List[Dict[str, Any]] = []

        # DFS Stack: (current_node, [node_ids], [edge_dicts], current_composite_weight)
        stack = [(start_node_id, [start_node_id], [], 1.0)]

        while stack:
            curr, path_nodes, path_edges, curr_weight = stack.pop()
            hop_count = len(path_edges)

            if hop_count >= effective_min_hops:
                if target_node_id is None or curr == target_node_id:
                    if curr_weight >= min_weight:
                        relationships = [e["relationship_type"] for e in path_edges]
                        chain_parts = [path_nodes[0]]
                        for i, edge in enumerate(path_edges):
                            rel = edge.get("relationship_type", "RELATES_TO")
                            chain_parts.append(f"--[{rel}]--> {path_nodes[i + 1]}")
                        chain_str = " ".join(chain_parts)

                        results.append({
                            "start_node": start_node_id,
                            "end_node": curr,
                            "target_node": curr,
                            "hops": hop_count,
                            "nodes": list(path_nodes),
                            "relationships": relationships,
                            "edges": list(path_edges),
                            "composite_weight": curr_weight,
                            "path_weight": curr_weight,
                            "chain": chain_str,
                        })

            if hop_count < max_hops:
                for nbr in G.successors(curr):
                    if nbr not in path_nodes:  # Avoid cycles
                        edge_data = G.get_edge_data(curr, nbr)
                        edge_weight = float(edge_data.get("weight", 1.0))
                        edge_info = {
                            "edge_id": edge_data.get("edge_id"),
                            "source_node": curr,
                            "target_node": nbr,
                            "relationship_type": edge_data.get("relationship_type"),
                            "weight": edge_weight,
                            "supporting_claim_id": edge_data.get("supporting_claim_id"),
                            "metadata": edge_data.get("metadata", {}),
                        }
                        new_weight = curr_weight * edge_weight
                        stack.append((
                            nbr,
                            path_nodes + [nbr],
                            path_edges + [edge_info],
                            new_weight,
                        ))

        # Sort descending by composite_weight, then ascending by hop count, then node name
        results.sort(key=lambda x: (-x["composite_weight"], x["hops"], x["end_node"]))
        return results

    def compute_pagerank(
        self, alpha: float = 0.85, weight: Optional[str] = "weight"
    ) -> Dict[str, float]:
        """Compute PageRank centrality scores across all graph nodes.

        Identifies bridge nodes and authoritative entities.

        Args:
            alpha: Damping parameter (default 0.85).
            weight: Edge attribute key for weighted PageRank (default 'weight').

        Returns:
            Dictionary mapping node_id to PageRank centrality score.
        """
        G = self.to_networkx()
        if len(G) == 0:
            return {}

        try:
            return nx.pagerank(G, alpha=alpha, weight=weight)
        except Exception:
            # Fallback to unweighted PageRank if edge weight distribution diverges
            return nx.pagerank(G, alpha=alpha, weight=None)

    def get_ego_subgraph(
        self, node_id: str, radius: int = 2, undirected: bool = True
    ) -> Dict[str, Any]:
        """Extract local neighborhood around a query entity.

        Args:
            node_id: Center entity identifier.
            radius: Graph hop distance around ego node (default 2).
            undirected: Whether to traverse incoming as well as outgoing edges.

        Returns:
            Dictionary containing ego subgraph nodes, edges, and counts.

        Raises:
            KeyError: If node_id does not exist in graph.
        """
        G = self.to_networkx()
        if node_id not in G:
            raise KeyError(f"Node '{node_id}' not found in knowledge graph.")

        ego = nx.ego_graph(G, node_id, radius=radius, undirected=undirected)

        nodes = []
        for n in ego.nodes:
            attrs = ego.nodes[n]
            nodes.append({
                "node_id": n,
                "canonical_name": attrs.get("canonical_name", n),
                "entity_type": attrs.get("entity_type"),
                "description": attrs.get("description"),
                "metadata": attrs.get("metadata", {}),
                "created_at": attrs.get("created_at"),
            })

        edges = []
        for u, v, data in ego.edges(data=True):
            edges.append({
                "edge_id": data.get("edge_id"),
                "source_node": u,
                "target_node": v,
                "relationship_type": data.get("relationship_type"),
                "weight": float(data.get("weight", 1.0)),
                "supporting_claim_id": data.get("supporting_claim_id"),
                "metadata": data.get("metadata", {}),
                "created_at": data.get("created_at"),
            })

        return {
            "center_node": node_id,
            "radius": radius,
            "nodes": nodes,
            "edges": edges,
            "node_count": ego.number_of_nodes(),
            "edge_count": ego.number_of_edges(),
        }

    def stats(self) -> Dict[str, Any]:
        """Return knowledge graph entity and relationship statistics."""
        conn = self._get_connection()
        node_count = conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0]
        edge_count = conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0]

        entity_types = {}
        for r in conn.execute(
            "SELECT entity_type, COUNT(*) as cnt FROM kg_nodes GROUP BY entity_type"
        ).fetchall():
            entity_types[r["entity_type"]] = r["cnt"]

        rel_types = {}
        for r in conn.execute(
            "SELECT relationship_type, COUNT(*) as cnt FROM kg_edges GROUP BY relationship_type"
        ).fetchall():
            rel_types[r["relationship_type"]] = r["cnt"]

        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "entity_types": entity_types,
            "relationship_types": rel_types,
            "database_path": str(self.db_path),
        }

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "PropertyGraphEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def main() -> None:
    """CLI entrypoint for property graph management."""
    parser = argparse.ArgumentParser(description="Corpus Synthesis Property Graph Engine CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    subparsers.add_parser("init", help="Initialise graph tables and indexes")
    subparsers.add_parser("stats", help="Show knowledge graph summary statistics")

    pagerank_p = subparsers.add_parser("pagerank", help="Display PageRank scores")
    pagerank_p.add_argument("--top", type=int, default=10, help="Top N nodes to display")

    query_p = subparsers.add_parser("query", help="Query multi-hop paths from start node")
    query_p.add_argument("start_node", help="Starting node ID")
    query_p.add_argument("--max-hops", type=int, default=3, help="Maximum traversal hops")
    query_p.add_argument("--min-weight", type=float, default=0.0, help="Minimum composite weight")

    args = parser.parse_args()
    engine = PropertyGraphEngine()

    if args.command == "init":
        print(f"Graph schema initialised at {engine.db_path}")
    elif args.command == "stats":
        print(json.dumps(engine.stats(), indent=2))
    elif args.command == "pagerank":
        scores = engine.compute_pagerank()
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[: args.top]
        print(f"Top {len(ranked)} entities by PageRank centrality:")
        for node_id, score in ranked:
            print(f"  {node_id:30s} : {score:.5f}")
    elif args.command == "query":
        paths = engine.find_multi_hop_paths(
            args.start_node, max_hops=args.max_hops, min_weight=args.min_weight
        )
        print(f"Discovered {len(paths)} paths radiating from '{args.start_node}':")
        for p in paths:
            print(f"  [{p['hops']} hops | weight: {p['composite_weight']:.4f}] {p['chain']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
