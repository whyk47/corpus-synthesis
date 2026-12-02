#!/usr/bin/env python3
"""Fast GraphRAG dynamic query-centric subgraph explorer.

Implements Fast GraphRAG's (circlemind-ai/fast-graphrag) query-centric
exploration pattern over the persistent embedded property graph
(``PropertyGraphEngine`` in ``graph_db.py``):

1. Dynamic query subgraph extraction - the union of ego-networks around
   seed entities from a case query (architecture doc section 2.3 / step 5).
2. Personalized PageRank entity relevance propagation - teleport mass is
   concentrated on the seed entities so every reachable node is scored
   by relevance to the query, not by global centrality.
3. Structural-hole (fringe node) detection - low-degree or articulation
   nodes inside the query neighbourhood that can form non-obvious
   cross-domain bridges (architecture doc section 5, step 5).
4. Orthogonal bridge query synthesis - deterministic search strings for
   bridging literature between a fringe entity and a core entity.

Personalized PageRank is computed directly with NetworkX's battle-tested
``nx.pagerank`` personalization/dangling support; this satisfies the
Fast GraphRAG requirement without pulling in a heavyweight LLM indexing
stack that the embedded single-machine engine does not need.

Database: corpus_synthesis/corpus_synthesis.db (SQLite, kg_nodes/kg_edges).

CLI:
    python -m corpus_synthesis.exploration_engine explore \
        --seeds "Cold Chain Infrastructure" --hops 2
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx

from .config import DB_PATH as DEFAULT_DB_PATH
from .graph_db import VALID_ENTITY_TYPES as VALID_ONTOLOGY_TYPES
from .graph_db import PropertyGraphEngine

# Canonical ontology types (Broad Permissive Schema Guidance)

# Stopwords and grammatical pronouns blacklisted from acting as bridge hops
STOPWORD_BLACKLIST: Set[str] = {
    "node_we", "node_what", "node_there", "node_also", "node_how", "node_as",
    "node_thi", "node_d", "node_article", "node_its", "node_our", "node_they",
    "node_it", "node_this", "node_that", "node_these", "node_those", "node_the",
    "node_a", "node_an", "node_at", "node_in", "node_on", "node_and", "node_or"
}


class QuerySubgraphExplorer:
    """Fast GraphRAG dynamic subgraph explorer over a PropertyGraphEngine."""

    def __init__(
        self,
        engine_or_path: Union["PropertyGraphEngineLike", str, Path] = None,
    ) -> None:
        """Attach to a graph engine or open the database at a path.

        Args:
            engine_or_path: A ``PropertyGraphEngine`` instance, a database
                path (str/Path, or ``':memory:'``), or None for the default
                corpus_synthesis.db location.

        Raises:
            TypeError: If the argument is neither an engine nor a path.
        """
        if engine_or_path is None:
            self.engine = PropertyGraphEngine()
        elif isinstance(engine_or_path, (str, Path)):
            self.engine = PropertyGraphEngine(db_path=str(engine_or_path))
        else:
            self.engine = engine_or_path

    # ------------------------------------------------------------------
    # 1. Dynamic query subgraph extraction
    # ------------------------------------------------------------------
    def extract_query_subgraph(
        self, seed_entities: List[str], max_hops: int = 2
    ) -> Dict[str, Any]:
        """Extract the union of ego-networks around the seed entities.

        The ego radius is taken on the undirected view of the graph so a
        node reachable by a mix of incoming and outgoing edges is inside
        the query neighbourhood, while the stored edges keep their stored
        direction.

        Args:
            seed_entities: Seed entity identifiers (node_id or canonical
                name) from the query decomposition.
            max_hops: Ego radius in edges (default 2).

        Returns:
            Dictionary with keys:
              seeds: valid seed ids found in the graph
              missing_seeds: requested seeds with no graph match
              nodes: node dictionaries (graph_db node format)
              edges: edge dictionaries internal to the subgraph (graph_db format)
              node_count, edge_count

        Raises:
            ValueError: If seed_entities is empty or max_hops < 1.
        """
        if not seed_entities:
            raise ValueError("seed_entities must not be empty")
        if not isinstance(max_hops, int) or max_hops < 1:
            raise ValueError(f"max_hops must be an integer >= 1 (got {max_hops!r})")

        G = self.engine.to_networkx()
        valid_seeds = self._resolve_seeds(seed_entities, G)
        if not valid_seeds:
            return {
                "seeds": [],
                "missing_seeds": list(seed_entities),
                "nodes": [],
                "edges": [],
                "node_count": 0,
                "edge_count": 0,
            }

        U = G.to_undirected()
        neigh: set = set()
        for seed in valid_seeds:
            neigh |= set(nx.ego_graph(U, seed, radius=max_hops, undirected=True).nodes)

        nodes = [self._node_payload(n, G) for n in sorted(neigh)]
        seen_edges: Dict[str, Dict[str, Any]] = {}
        for u, v, data in G.edges(data=True):
            if u in neigh and v in neigh:
                edge = self._edge_payload(u, v, data)
                seen_edges.setdefault(edge["edge_id"], edge)
        edges = [seen_edges[k] for k in sorted(seen_edges)]

        by_name = {
            G.nodes[n].get("canonical_name"): n
            for n in G
            if G.nodes[n].get("canonical_name")
        }
        resolved_inputs = {str(s) for s in seed_entities if str(s) in G or str(s) in by_name}
        missing_seeds = sorted(set(seed_entities) - resolved_inputs)

        return {
            "seeds": sorted(valid_seeds),
            "missing_seeds": missing_seeds,
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    # ------------------------------------------------------------------
    # 2. Personalized PageRank
    # ------------------------------------------------------------------
    def compute_personalized_pagerank(
        self, seed_entities: List[str], alpha: float = 0.85
    ) -> Dict[str, float]:
        """Score all reachable nodes by relevance to the query seeds.

        Teleport mass is concentrated on the seed entities
        (personalization vector), and dangling mass is re-injected onto
        the seeds so relevance propagates outward from the query without
        leaking to unrelated parts of the graph.

        Args:
            seed_entities: Seed entity identifiers (node_id or canonical
                name). At least one must resolve to a graph node.
            alpha: Damping parameter in (0, 1) (default 0.85).

        Returns:
            Dictionary mapping node_id to PPR score; scores sum to 1.0.

        Raises:
            ValueError: If seeds are empty, alpha is out of (0, 1), or no
                seed resolves to a graph node.
        """
        if not seed_entities:
            raise ValueError("seed_entities must not be empty")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1) (got {alpha!r})")

        G = self.engine.to_networkx()
        if len(G) == 0:
            return {}

        valid_seeds = self._resolve_seeds(seed_entities, G)
        if not valid_seeds:
            raise ValueError(f"no seed entity found in graph: {list(seed_entities)}")

        vector = {seed: 1.0 / len(valid_seeds) for seed in valid_seeds}
        return nx.pagerank(G, alpha=alpha, weight="weight",
                           personalization=vector, dangling=vector)

    # ------------------------------------------------------------------
    # 3. Structural hole / fringe node detection
    # ------------------------------------------------------------------
    def identify_structural_holes(
        self,
        seed_entities: List[str],
        top_n: int = 5,
        max_hops: int = 2,
    ) -> List[Dict[str, Any]]:
        """Find fringe nodes that can form non-obvious cross-domain links.

        A fringe candidate is any non-seed node in the query neighbourhood
        that is (a) low-degree (degree <= 2 in the neighbourhood, a
        sparse periphery node) or (b) a structural bridge (removing it
        splits the neighbourhood into distinct connected components).

        Ranking: nodes that attach to several distinct seed neighbourhoods
        first, then true bridges, then lowest degree, then name.

        Args:
            seed_entities: Seed entity identifiers.
            top_n: Maximum number of fringe nodes to return (default 5).
            max_hops: Ego radius for the query neighbourhood (default 2).

        Returns:
            List of fringe node dictionaries: node_id, canonical_name,
            entity_type, degree, is_bridge, seed_neighbors, low_degree,
            rank. Empty if there are no seeds or no candidates.

        Raises:
            ValueError: If seed_entities is empty or top_n < 1.
        """
        if not seed_entities:
            raise ValueError("seed_entities must not be empty")
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError(f"top_n must be an integer >= 1 (got {top_n!r})")

        G = self.engine.to_networkx()
        valid_seeds = self._resolve_seeds(seed_entities, G)
        if not valid_seeds:
            return []

        U = G.to_undirected()
        neigh: set = set()
        for seed in valid_seeds:
            neigh |= set(nx.ego_graph(U, seed, radius=max_hops, undirected=True).nodes)
        H = U.subgraph(neigh)

        articulation = set(nx.articulation_points(H)) if len(H) > 1 else set()
        seed_neighbours: Dict[str, set] = {}
        for seed in valid_seeds:
            for n in U.neighbors(seed):
                if n in neigh:
                    seed_neighbours.setdefault(n, set()).add(seed)

        candidates = []
        for n in H:
            if n in valid_seeds:
                continue
            deg = H.degree(n)
            low_degree = deg <= 2
            is_bridge = n in articulation
            if not (low_degree or is_bridge):
                continue
            candidates.append({
                "node_id": n,
                "canonical_name": H.nodes[n].get("canonical_name", n),
                "entity_type": H.nodes[n].get("entity_type"),
                "degree": deg,
                "is_bridge": is_bridge,
                "seed_neighbors": sorted(seed_neighbours.get(n, ())),
                "seed_neighborhoods": len(seed_neighbours.get(n, ())),
                "low_degree": low_degree,
            })

        def sort_key(item: Dict[str, Any]) -> tuple:
            return (
                -item["seed_neighborhoods"],
                0 if item["is_bridge"] else 1,
                item["degree"],
                item["node_id"],
            )

        candidates.sort(key=sort_key)
        for rank, item in enumerate(candidates[:top_n], start=1):
            item["rank"] = rank
        return candidates[:top_n]

    # ------------------------------------------------------------------
    # 4. Orthogonal bridge query synthesis
    # ------------------------------------------------------------------
    @staticmethod
    def generate_orthogonal_bridge_queries(
        fringe_entity: str,
        core_entity: str,
        target_sector: Optional[str] = None,
    ) -> str:
        """Synthesise a search string for bridging literature.

        The query pairs the fringe (peripheral) entity with the core
        entity and, optionally, a target sector, phrased to surface
        transfer/adaptation studies rather than same-domain repetition.

        Args:
            fringe_entity: The peripheral/structural-hole entity name.
            core_entity: The central query-domain entity name.
            target_sector: Optional sector to anchor the bridge search.

        Returns:
            A single search query string (lower-cased entity names,
            quoted phrases, cross-domain keywords).

        Raises:
            ValueError: If either entity name is blank.
        """
        if not fringe_entity or not str(fringe_entity).strip():
            raise ValueError("fringe_entity must be a non-empty string")
        if not core_entity or not str(core_entity).strip():
            raise ValueError("core_entity must be a non-empty string")

        fringe = str(fringe_entity).strip().lower()
        core = str(core_entity).strip().lower()
        sector = str(target_sector).strip().lower() if target_sector else None

        base = f'"{fringe}" AND "{core}" (cross-domain OR transfer OR "applying" OR "adapting")'
        if sector:
            base = f'{base} "{sector}" (applications OR practice OR case study)'
        return base

    # ------------------------------------------------------------------
    # 5. Frontier-Centric Multi-Hop Traversal (Perimeter Exploration)
    # ------------------------------------------------------------------
    def identify_subgraph_frontier_nodes(
        self,
        case_subgraph_nodes: List[str],
    ) -> List[Dict[str, Any]]:
        """Identify border/frontier nodes in the case subgraph that connect directly to the main graph.

        A node u in case_subgraph_nodes is a frontier node if there exists
        an edge (u, v) or (v, u) in the full graph where v is NOT in case_subgraph_nodes.

        Args:
            case_subgraph_nodes: List of node IDs or canonical names defining
                the case booklet subgraph.

        Returns:
            List of frontier node dictionaries:
              node_id: ID of the frontier node
              canonical_name: Canonical entity name
              entity_type: Ontology type
              external_degree: Number of edges connecting outward to the main graph
              external_neighbors: List of external neighbor node IDs
              internal_degree: Number of edges connecting inward within the case subgraph

        Raises:
            ValueError: If case_subgraph_nodes is empty.
        """
        if not case_subgraph_nodes:
            raise ValueError("case_subgraph_nodes must not be empty")

        G = self.engine.to_networkx()
        if len(G) == 0:
            return []

        valid_case = self._resolve_seeds(case_subgraph_nodes, G)
        if not valid_case:
            return []

        case_set = set(valid_case)
        U = G.to_undirected()
        frontier = []

        for node_id in valid_case:
            all_neighbors = list(U.neighbors(node_id))
            ext_neighbors = [nbr for nbr in all_neighbors if nbr not in case_set and nbr not in STOPWORD_BLACKLIST]
            int_neighbors = [nbr for nbr in all_neighbors if nbr in case_set]

            if ext_neighbors:
                frontier.append({
                    "node_id": node_id,
                    "canonical_name": G.nodes[node_id].get("canonical_name", node_id),
                    "entity_type": G.nodes[node_id].get("entity_type"),
                    "external_degree": len(ext_neighbors),
                    "external_neighbors": ext_neighbors,
                    "internal_degree": len(int_neighbors),
                })

        # Rank frontier nodes by external connectivity descending
        frontier.sort(key=lambda item: (-item["external_degree"], item["node_id"]))
        return frontier

    def extract_frontier_adaptive_subgraph(
        self,
        case_subgraph_nodes: List[str],
        query_text: Optional[str] = None,
        max_hops: int = 3,
        beam_width: int = 4,
        similarity_floor: float = 0.30,
        hub_degree_cap: int = 80,
        hub_penalty_gamma: float = 0.7,
        alpha: float = 0.85,
        prohibited_nodes: Optional[Union[Set[str], List[str]]] = None,
    ) -> Dict[str, Any]:
        """Executes adaptive multi-hop graph traversal originating from each frontier node.

        Rather than anchoring the search solely to a single root node, this identifies
        every frontier node of the case booklet subgraph that directly borders the main
        graph and traverses outward from each frontier boundary in parallel.

        Noise filtering mechanisms applied:
        1. Hub penalization: Weights scaled inversely by target node degree and log-degree.
        2. Broad Permissive Schema Guidance: Retains any node belonging to the 13 canonical
           ontology types; filters only non-entity noise and stopword fragments.
        3. Semantic Beam Search: Retains top-k candidate paths per hop.
        4. Multi-Seed Grounding: Concentrates Personalized PageRank teleport mass
           evenly across all active frontier nodes (TraceRAG paradigm).

        Args:
            case_subgraph_nodes: List of seed entity identifiers representing the case booklet subgraph.
            query_text: Optional query intent string to steer semantic beam scoring.
            max_hops: Outward exploration radius from frontier nodes (default 3).
            beam_width: Number of top candidate extensions retained per hop (default 4).
            similarity_floor: Broad semantic similarity threshold (default 0.30).
            hub_degree_cap: Maximum degree before a node is treated as an uninformative hub sink (default 80).
            hub_penalty_gamma: Hub attenuation exponent (default 0.7).
            alpha: Personalized PageRank damping factor (default 0.85).

        Returns:
            Dictionary containing:
              case_subgraph_nodes: List of resolved case node IDs.
              frontier_nodes: Detected frontier border nodes that connect to the main graph.
              external_nodes: Discovered external context and analogy nodes.
              all_nodes: Union of all nodes in the resulting subgraph.
              all_edges: Union of all internal and frontier-crossing edges.
              frontier_paths: High-scoring reasoning paths traced from each frontier node.
              personalized_pagerank: Re-grounded PPR scores across the resulting graph.
              metrics: Summary statistics.

        Raises:
            ValueError: If case_subgraph_nodes is empty, max_hops < 1, or beam_width < 1.
        """
        if not case_subgraph_nodes:
            raise ValueError("case_subgraph_nodes must not be empty")
        if not isinstance(max_hops, int) or max_hops < 1:
            raise ValueError(f"max_hops must be an integer >= 1 (got {max_hops!r})")
        if not isinstance(beam_width, int) or beam_width < 1:
            raise ValueError(f"beam_width must be an integer >= 1 (got {beam_width!r})")

        G = self.engine.to_networkx()
        if len(G) == 0:
            return {
                "case_subgraph_nodes": [],
                "frontier_nodes": [],
                "external_nodes": [],
                "all_nodes": [],
                "all_edges": [],
                "frontier_paths": [],
                "personalized_pagerank": {},
                "metrics": {"case_node_count": 0, "frontier_node_count": 0, "external_node_count": 0, "total_nodes": 0, "total_edges": 0, "hops": max_hops},
            }

        valid_case = self._resolve_seeds(case_subgraph_nodes, G)
        if not valid_case:
            return {
                "case_subgraph_nodes": [],
                "frontier_nodes": [],
                "external_nodes": [],
                "all_nodes": [],
                "all_edges": [],
                "frontier_paths": [],
                "personalized_pagerank": {},
                "metrics": {"case_node_count": 0, "frontier_node_count": 0, "external_node_count": 0, "total_nodes": 0, "total_edges": 0, "hops": max_hops},
            }

        case_set = set(valid_case)
        U = G.to_undirected()

        # Step 1: Identify frontier nodes bordering the main graph
        frontier = self.identify_subgraph_frontier_nodes(valid_case)
        frontier_ids = [f["node_id"] for f in frontier]

        # If no external frontier nodes exist (island component), fallback to all case nodes
        start_nodes = frontier_ids if frontier_ids else list(valid_case)

        # Tokenize query for semantic steering if provided
        query_tokens = set(re.findall(r"\b[A-Za-z0-9]{3,}\b", query_text.lower())) if query_text else set()

        external_nodes_set: Set[str] = set()
        frontier_paths: List[Dict[str, Any]] = []
        collected_edges: Dict[str, Dict[str, Any]] = {}

        # Include internal case subgraph edges
        for u, v, data in G.edges(data=True):
            if u in case_set and v in case_set:
                edge_p = self._edge_payload(u, v, data)
                collected_edges[edge_p["edge_id"]] = edge_p

        # Step 2: Traverse outward from EACH frontier node using semantic beam search
        prohibited_set = set(prohibited_nodes or [])
        for f_id in start_nodes:
            active_beam = [(f_id, [f_id], [], 1.0)]

            for hop in range(1, max_hops + 1):
                candidate_extensions = []

                for curr, path_nodes, path_edges, cum_score in active_beam:
                    curr_deg = max(1, U.degree(curr))

                    for nbr in U.neighbors(curr):
                        if nbr in path_nodes:
                            continue  # avoid cycles

                        # Do not loop back into the seed case subgraph or prohibited nodes (e.g. trivial baseline)
                        if nbr in case_set or nbr in prohibited_set:
                            continue

                        # 1. Hub degree cap & stopword filter
                        nbr_deg = U.degree(nbr)
                        if nbr_deg > hub_degree_cap or nbr in STOPWORD_BLACKLIST:
                            continue

                        # 2. Broad Permissive Schema Guidance (all 13 canonical ontology types allowed)
                        nbr_type = G.nodes[nbr].get("entity_type")
                        if nbr_type and nbr_type not in VALID_ONTOLOGY_TYPES:
                            continue

                        # 3. Fetch edge data in directed G (or reverse if undirected)
                        edge_data = None
                        if G.has_edge(curr, nbr):
                            edge_data = G.get_edge_data(curr, nbr)
                            direction = "forward"
                        elif G.has_edge(nbr, curr):
                            edge_data = G.get_edge_data(nbr, curr)
                            direction = "reverse"
                        else:
                            continue

                        base_weight = float(edge_data.get("weight", 1.0)) if edge_data.get("weight") is not None else 1.0

                        # 4. Topological Hub Penalisation Formula
                        deg_penalty = (math.sqrt(curr_deg * max(1, nbr_deg)) *
                                       ((1.0 + math.log(1.0 + nbr_deg)) ** hub_penalty_gamma))
                        trans_weight = base_weight / max(1.0, deg_penalty)

                        # 5. Semantic Steering & Lexical Alignment if query provided
                        sem_multiplier = 1.0
                        if query_tokens:
                            nbr_name = str(G.nodes[nbr].get("canonical_name", nbr)).lower()
                            nbr_tokens = set(re.findall(r"\b[A-Za-z0-9]{3,}\b", nbr_name))
                            overlap = len(nbr_tokens & query_tokens)
                            if overlap > 0:
                                sem_multiplier += 2.0 * (overlap / len(query_tokens))

                        hop_score = trans_weight * sem_multiplier
                        new_cum_score = cum_score * hop_score

                        edge_p = self._edge_payload(
                            curr if direction == "forward" else nbr,
                            nbr if direction == "forward" else curr,
                            edge_data
                        )

                        candidate_extensions.append((
                            nbr,
                            path_nodes + [nbr],
                            path_edges + [edge_p],
                            new_cum_score
                        ))

                if not candidate_extensions:
                    break

                # Sort by cumulative score descending and retain top beam_width
                candidate_extensions.sort(key=lambda x: -x[3])
                active_beam = candidate_extensions[:beam_width]

                # Record discovered external nodes and edges
                for nbr, p_nodes, p_edges, p_score in active_beam:
                    for node_in_p in p_nodes:
                        if node_in_p not in case_set:
                            external_nodes_set.add(node_in_p)
                    for e in p_edges:
                        collected_edges[e["edge_id"]] = e

            # Record final completed paths from this frontier node
            for curr, p_nodes, p_edges, p_score in active_beam:
                if len(p_edges) > 0:
                    frontier_paths.append({
                        "origin_frontier_node": f_id,
                        "destination_node": curr,
                        "hops": len(p_edges),
                        "path_nodes": list(p_nodes),
                        "path_edges": [e["edge_id"] for e in p_edges],
                        "cumulative_score": round(p_score, 6),
                    })

        # Step 3: Union nodes and edges
        all_node_ids = case_set | external_nodes_set
        all_nodes = [self._node_payload(n, G) for n in sorted(all_node_ids)]
        all_edges = list(collected_edges.values())

        # Step 4: TraceRAG Multi-Seed Personalized PageRank
        teleport_seeds = frontier_ids if frontier_ids else list(case_set)
        ppr_vector = {seed: 1.0 / len(teleport_seeds) for seed in teleport_seeds}

        H = G.subgraph(all_node_ids)
        try:
            ppr_scores = nx.pagerank(
                H,
                alpha=alpha,
                weight="weight",
                personalization=ppr_vector,
                dangling=ppr_vector
            )
            ppr_result = {k: round(v, 6) for k, v in sorted(ppr_scores.items(), key=lambda x: -x[1])}
        except Exception:
            ppr_result = {n: round(1.0 / max(1, len(all_node_ids)), 6) for n in all_node_ids}

        external_nodes = [self._node_payload(n, G) for n in sorted(external_nodes_set)]

        return {
            "case_subgraph_nodes": sorted(valid_case),
            "frontier_nodes": frontier,
            "external_nodes": external_nodes,
            "all_nodes": all_nodes,
            "all_edges": all_edges,
            "frontier_paths": frontier_paths,
            "personalized_pagerank": ppr_result,
            "metrics": {
                "case_node_count": len(valid_case),
                "frontier_node_count": len(frontier),
                "external_node_count": len(external_nodes),
                "total_nodes": len(all_nodes),
                "total_edges": len(all_edges),
                "hops": max_hops,
            },
        }

    # ------------------------------------------------------------------
    # 6. Schema-Constrained Strategic Motif Traversal
    # ------------------------------------------------------------------
    def find_strategic_casing_paths(
        self,
        company_id: str,
    ) -> Dict[str, Any]:
        """Finds structurally grounded strategic casing paths satisfying the Strategic Casing Triad Grammar:
        
        1. Competitive Disruption Vector:
           Company -> Product -> Feature -> substitutes_for -> CompetitorProduct <- Competitor -> Bottleneck
        2. Customer Friction Resolution Vector:
           CustomerSegment -> faces_friction -> Friction <- resolves_friction <- ValueProp <- delivers <- Product
           plus CustomerSegment -> active_during -> ConsumptionOccasion
        3. Operational Relay & Margin Defense Vector:
           Company -> Channel -> Relay -> mitigated_by -> RiskMitigation -> Metric
        """
        G = self.engine.to_networkx()
        resolved = self._resolve_seeds([company_id], G)
        if not resolved:
            return {
                "company_id": company_id,
                "competitive_vectors": [],
                "customer_vectors": [],
                "operational_vectors": [],
                "provenance_index": {}
            }

        target_comp = resolved[0]
        comp_name = G.nodes[target_comp].get("canonical_name", target_comp)

        competitive_vectors = []
        customer_vectors = []
        operational_vectors = []
        provenance_index = {}

        def _track_provenance(meta: Optional[Dict[str, Any]]) -> None:
            if not meta:
                return
            source = meta.get("source") or meta.get("provenance")
            if isinstance(source, dict) and source.get("source_id"):
                provenance_index[source["source_id"]] = source
            elif isinstance(source, str) and source.startswith("src_"):
                if source in G:
                    attrs = G.nodes[source]
                    provenance_index[source] = {
                        "source_id": source,
                        "document_title": attrs.get("canonical_name", source),
                        "description": attrs.get("description", ""),
                        "metadata": attrs.get("metadata", {}),
                    }

        def _check_node_provenance(node_id: str) -> None:
            if not node_id or node_id not in G:
                return
            for _, src, s_data in G.out_edges(node_id, data=True):
                if s_data.get("relationship_type") in ("proven_by", "cites", "sourced_from"):
                    _track_provenance({"source": src})

        _check_node_provenance(target_comp)

        # --- Vector 1: Competitive Disruption ---
        for u, prod, data in G.out_edges(target_comp, data=True):
            if data.get("relationship_type") in ("produces", "sells"):
                prod_name = G.nodes[prod].get("canonical_name", prod)
                _track_provenance(data.get("metadata"))
                _check_node_provenance(prod)

                features = []
                for _, feat, f_data in G.out_edges(prod, data=True):
                    if f_data.get("relationship_type") == "features":
                        features.append(self._node_payload(feat, G))
                        _track_provenance(f_data.get("metadata"))
                        _check_node_provenance(feat)

                for _, comp_prod, s_data in G.out_edges(prod, data=True):
                    if s_data.get("relationship_type") in ("substitutes", "substitutes_for"):
                        comp_prod_name = G.nodes[comp_prod].get("canonical_name", comp_prod)
                        _track_provenance(s_data.get("metadata"))
                        _check_node_provenance(comp_prod)

                        for rival, _, r_data in G.in_edges(comp_prod, data=True):
                            if r_data.get("relationship_type") in ("produces", "sells"):
                                rival_name = G.nodes[rival].get("canonical_name", rival)
                                _check_node_provenance(rival)

                                rival_flaws = []
                                for _, bneck, b_data in G.out_edges(rival, data=True):
                                    if b_data.get("relationship_type") in ("bottlenecks", "constrained_by"):
                                        rival_flaws.append(self._node_payload(bneck, G))
                                        _check_node_provenance(bneck)
                                for _, bneck, b_data in G.out_edges(comp_prod, data=True):
                                    if b_data.get("relationship_type") in ("bottlenecks", "constrained_by"):
                                        rival_flaws.append(self._node_payload(bneck, G))
                                        _check_node_provenance(bneck)

                                traj_str = f"{comp_name} --[produces]--> {prod_name} --[substitutes]--> {comp_prod_name} <--[produces]-- {rival_name}"
                                if rival_flaws:
                                    traj_str += f" --[constrained_by]--> {rival_flaws[0]['canonical_name']}"

                                competitive_vectors.append({
                                    "target_product": self._node_payload(prod, G),
                                    "features": features,
                                    "competitor_product": self._node_payload(comp_prod, G),
                                    "competitor": self._node_payload(rival, G),
                                    "competitor_flaws": rival_flaws,
                                    "trajectory_string": traj_str
                                })

        for _, rival, d_data in G.out_edges(target_comp, data=True):
            if d_data.get("relationship_type") == "disrupts":
                rival_name = G.nodes[rival].get("canonical_name", rival)
                rival_flaws = [
                    self._node_payload(bneck, G)
                    for _, bneck, b_data in G.out_edges(rival, data=True)
                    if b_data.get("relationship_type") in ("bottlenecks", "constrained_by")
                ]
                competitive_vectors.append({
                    "target_product": None,
                    "features": [],
                    "competitor_product": None,
                    "competitor": self._node_payload(rival, G),
                    "competitor_flaws": rival_flaws,
                    "trajectory_string": f"{comp_name} --[disrupts]--> {rival_name}" + (f" --[constrained_by]--> {rival_flaws[0]['canonical_name']}" if rival_flaws else "")
                })

        # --- Vector 2: Customer Friction Resolution ---
        for seg in G.nodes:
            if G.nodes[seg].get("entity_type") == "CustomerSegment":
                seg_name = G.nodes[seg].get("canonical_name", seg)

                frictions = [
                    self._node_payload(f, G)
                    for _, f, data in G.out_edges(seg, data=True)
                    if data.get("relationship_type") == "faces_friction"
                ]
                occasions = [
                    self._node_payload(o, G)
                    for _, o, data in G.out_edges(seg, data=True)
                    if data.get("relationship_type") == "active_during"
                ]
                needs = [
                    self._node_payload(n, G)
                    for _, n, data in G.out_edges(seg, data=True)
                    if data.get("relationship_type") == "experiences_need"
                ]

                resolving_vps = []
                for f_node in frictions:
                    f_id = f_node["node_id"]
                    for vp, _, vp_data in G.in_edges(f_id, data=True):
                        if vp_data.get("relationship_type") == "resolves_friction":
                            resolving_vps.append(self._node_payload(vp, G))

                for n_node in needs:
                    n_id = n_node["node_id"]
                    for vp, _, vp_data in G.in_edges(n_id, data=True):
                        if vp_data.get("relationship_type") == "satisfies_job":
                            resolving_vps.append(self._node_payload(vp, G))

                delivering_prods = []
                for vp_node in resolving_vps:
                    vp_id = vp_node["node_id"]
                    for prod, _, p_data in G.in_edges(vp_id, data=True):
                        if p_data.get("relationship_type") == "delivers_value_proposition":
                            if G.has_edge(target_comp, prod):
                                delivering_prods.append(self._node_payload(prod, G))

                # Filter customer vectors to segments connected to target company's products
                target_prods = [
                    p for _, p, data in G.out_edges(target_comp, data=True)
                    if data.get("relationship_type") in ("produces", "sells")
                ]
                if target_prods and not delivering_prods:
                    continue

                if frictions or needs or occasions:
                    _check_node_provenance(seg)
                    for f_node in frictions:
                        _check_node_provenance(f_node["node_id"])
                    for o_node in occasions:
                        _check_node_provenance(o_node["node_id"])
                    for n_node in needs:
                        _check_node_provenance(n_node["node_id"])
                    for v_node in resolving_vps:
                        _check_node_provenance(v_node["node_id"])
                    for p_node in delivering_prods:
                        _check_node_provenance(p_node["node_id"])

                    traj_parts = [seg_name]
                    if frictions:
                        traj_parts.append(f"--[faces_friction]--> {frictions[0]['canonical_name']}")
                    if resolving_vps:
                        traj_parts.append(f"<--[resolves]-- {resolving_vps[0]['canonical_name']}")
                    if delivering_prods:
                        traj_parts.append(f"<--[delivers]-- {delivering_prods[0]['canonical_name']}")
                    if occasions:
                        traj_parts.append(f"(active during {occasions[0]['canonical_name']})")

                    customer_vectors.append({
                        "customer_segment": self._node_payload(seg, G),
                        "occasions": occasions,
                        "needs": needs,
                        "frictions": frictions,
                        "resolving_value_propositions": resolving_vps,
                        "delivering_products": delivering_prods,
                        "trajectory_string": " ".join(traj_parts)
                    })

        # --- Vector 3: Operational Relay & Margin Defense ---
        for _, ch, c_data in G.out_edges(target_comp, data=True):
            if c_data.get("relationship_type") == "distributed_through":
                ch_name = G.nodes[ch].get("canonical_name", ch)
                _check_node_provenance(ch)

                relays = [
                    self._node_payload(r, G)
                    for _, r, r_data in G.out_edges(ch, data=True)
                    if r_data.get("relationship_type") == "coordinated_by"
                ]
                for r_node in relays:
                    _check_node_provenance(r_node["node_id"])

                mitigations = []
                for r_node in relays:
                    r_id = r_node["node_id"]
                    for _, m, m_data in G.out_edges(r_id, data=True):
                        if m_data.get("relationship_type") in ("mitigated_by", "mitigates"):
                            mitigations.append(self._node_payload(m, G))
                            _check_node_provenance(m)

                metrics = [
                    self._node_payload(m, G)
                    for _, m, q_data in G.out_edges(target_comp, data=True)
                    if q_data.get("relationship_type") in ("quantified_by", "decomposes_into")
                ]
                for m_node in metrics:
                    _check_node_provenance(m_node["node_id"])

                traj_str = f"{comp_name} --[distributed_through]--> {ch_name}"
                if relays:
                    traj_str += f" --[coordinated_by]--> {relays[0]['canonical_name']}"
                if mitigations:
                    traj_str += f" --[mitigated_by]--> {mitigations[0]['canonical_name']}"

                operational_vectors.append({
                    "channel": self._node_payload(ch, G),
                    "relays": relays,
                    "mitigations": mitigations,
                    "metrics": metrics,
                    "trajectory_string": traj_str
                })

        for _, src, s_data in G.out_edges(target_comp, data=True):
            if s_data.get("relationship_type") == "proven_by":
                _track_provenance({"source": src})

        return {
            "company_id": target_comp,
            "company_name": comp_name,
            "competitive_vectors": competitive_vectors,
            "customer_vectors": customer_vectors,
            "operational_vectors": operational_vectors,
            "provenance_index": provenance_index
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_seeds(seed_entities: List[str], G: nx.DiGraph) -> List[str]:
        """Map seed identifiers to node ids, accepting canonical names."""
        by_name = {
            G.nodes[n].get("canonical_name"): n
            for n in G
            if G.nodes[n].get("canonical_name")
        }
        resolved = []
        for seed in seed_entities:
            key = str(seed)
            if key in G:
                node_id = key
            elif key in by_name:
                node_id = by_name[key]
            else:
                continue
            if node_id not in resolved:
                resolved.append(node_id)
        return resolved

    @staticmethod
    def _node_payload(node_id: str, G: nx.DiGraph) -> Dict[str, Any]:
        attrs = G.nodes[node_id]
        return {
            "node_id": node_id,
            "canonical_name": attrs.get("canonical_name", node_id),
            "entity_type": attrs.get("entity_type"),
            "description": attrs.get("description"),
            "metadata": attrs.get("metadata", {}),
            "created_at": attrs.get("created_at"),
        }

    @staticmethod
    def _edge_payload(u: str, v: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "edge_id": data.get("edge_id"),
            "source_node": u,
            "target_node": v,
            "relationship_type": data.get("relationship_type"),
            "weight": float(data.get("weight", 1.0)) if data.get("weight") is not None else 1.0,
            "supporting_claim_id": data.get("supporting_claim_id"),
            "metadata": data.get("metadata", {}),
            "created_at": data.get("created_at"),
        }


# Alias for the engine type hint; kept as Any so this module imports
# without the graph engine package installed in the current path.
PropertyGraphEngineLike = Any


def _cli_explore(args: argparse.Namespace) -> None:
    db_path = args.db if args.db else DEFAULT_DB_PATH
    explorer = QuerySubgraphExplorer(engine_or_path=db_path)
    subgraph = explorer.extract_query_subgraph(
        seed_entities=args.seeds, max_hops=args.hops
    )
    result: Dict[str, Any] = {
        "seeds": subgraph["seeds"],
        "missing_seeds": subgraph["missing_seeds"],
        "node_count": subgraph["node_count"],
        "edge_count": subgraph["edge_count"],
        "nodes": [
            {"node_id": n["node_id"], "canonical_name": n["canonical_name"],
             "entity_type": n["entity_type"]}
            for n in subgraph["nodes"]
        ],
    }

    try:
        scores = explorer.compute_personalized_pagerank(
            seed_entities=subgraph["seeds"] or args.seeds, alpha=args.alpha
        )
        result["personalized_pagerank"] = {
            node_id: round(score, 6)
            for node_id, score in sorted(
                scores.items(), key=lambda item: (-item[1], item[0])
            )[:args.top]
        }
    except ValueError as exc:
        result["personalized_pagerank"] = None
        result["pagerank_error"] = str(exc)

    holes = explorer.identify_structural_holes(
        seed_entities=subgraph["seeds"] or args.seeds,
        top_n=args.top,
        max_hops=args.hops,
    )
    result["structural_holes"] = holes

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
        return

    print(f"Query subgraph for seeds {args.seeds} (hops={args.hops}):")
    print(f"  seeds found: {subgraph['seeds'] or 'none'}")
    if subgraph["missing_seeds"]:
        print(f"  missing seeds: {subgraph['missing_seeds']}")
    print(f"  nodes: {subgraph['node_count']}   edges: {subgraph['edge_count']}")
    for n in subgraph["nodes"]:
        print(f"    - {n['node_id']}  ({n['canonical_name']}, {n['entity_type']})")

    if result["personalized_pagerank"]:
        print("  personalized PageRank (top "
              f"{len(result['personalized_pagerank'])}):")
        for node_id, score in result["personalized_pagerank"].items():
            print(f"    {node_id:30s} : {score:.6f}")
    else:
        print("  personalized PageRank: unavailable "
              f"({result.get('pagerank_error', 'no seeds')})")

    if result["structural_holes"]:
        print(f"  structural holes / fringe nodes (top {len(result['structural_holes'])}):")
        for h in result["structural_holes"]:
            flags = "bridge" if h["is_bridge"] else "low-degree"
            print(f"    {h['rank']}. {h['node_id']}  [{flags}, deg={h['degree']}] "
                  f"connects to seeds: {h['seed_neighbors'] or 'none'}")
    else:
        print("  structural holes / fringe nodes: none")


def main() -> None:
    """CLI entrypoint for dynamic query subgraph exploration."""
    parser = argparse.ArgumentParser(
        description="Fast GraphRAG dynamic query subgraph explorer"
    )
    subparsers = parser.add_subparsers(dest="command")

    explore_p = subparsers.add_parser(
        "explore", help="Extract a query subgraph and rank its nodes"
    )
    explore_p.add_argument(
        "--seeds", nargs="+", required=True,
        help="Seed entity ids or canonical names (space separated)",
    )
    explore_p.add_argument(
        "--hops", type=int, default=2, help="Ego radius in hops (default 2)"
    )
    explore_p.add_argument(
        "--alpha", type=float, default=0.85,
        help="Personalized PageRank damping (default 0.85)",
    )
    explore_p.add_argument(
        "--top", type=int, default=10, help="Top N scores/holes to show (default 10)"
    )
    explore_p.add_argument(
        "--db", default=None, help="Database path (default corpus_synthesis.db)"
    )
    explore_p.add_argument(
        "--json", action="store_true", help="Emit full result as JSON"
    )

    args = parser.parse_args()
    if args.command == "explore":
        _cli_explore(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
