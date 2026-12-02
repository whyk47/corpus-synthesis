#!/usr/bin/env python3
"""Cross-Industry Structural Hole & Analogy Mapper (CS13).

Standard RAG retrieves keyword matches inside one industry. Casing
competitions reward non-obvious analogies: entities in a *different*
industry whose local relational topology (predicate structure around a
problem node) is isomorphic or near-isomorphic to the case problem's.

The mapper works over the embedded property graph from
``corpus_synthesis/graph_db.py``:

1. Fingerprint the problem node's ego-network (radius-1, labelled by
   (predicate, direction)).
2. Exact isomorphism test with scipy VF2 (``GraphMatcher``), falling back
   to a structural label multiset when the ego graph is too large.
3. Rank candidates with a composite similarity: structural isomorphism
   (0.60), predicate overlap (0.25), entity-type overlap (0.10), edge
   weight profile (0.05).
4. Surface structural holes: mechanism nodes bridging multiple
   industries, ranked by cross-industry breadth and bipartite
   betweenness centrality.
5. Emit executive analogy cards for case deliverables.

Industry of a node is resolved from ``metadata["industry"]`` first, then
from the industry reachable via a ``manifests_in`` edge.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx

try:  # scipy >= 1.8 exposes the VF2 matcher
    from scipy.sparse.csgraph import GraphMatcher  # type: ignore
    _HAVE_GRAPH_MATCHER = True
except Exception:  # pragma: no cover
    try:
        from scipy.sparse.csgraph._match import GraphMatcher  # type: ignore
        _HAVE_GRAPH_MATCHER = True
    except Exception:
        GraphMatcher = None  # type: ignore
        _HAVE_GRAPH_MATCHER = False

from .graph_db import PropertyGraphEngine  # noqa: F401

# Composite similarity weights (sum to 1.0).
W_ISO = 0.60
W_PREDICATE = 0.25
W_ENTITY = 0.10
W_WEIGHT = 0.05

# Node types that may host a problem structure or an analogous structure.
ANALOGY_NODE_TYPES = {"StrategicConcept", "Technology", "Metric"}

# Ego graphs larger than this (nodes) skip the exact VF2 test and rely on
# the structural label multiset + degree sequence instead.
MAX_ISO_SIZE = 24


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is all-zero)."""
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard index of two label collections."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


class CrossIndustryAnalogyMapper:
    """Find cross-industry structural analogies in the property graph.

    An *analogy* pairs the case problem with an entity from another
    industry whose local relational structure (predicate directions and
    labels around the node) is isomorphic or near-isomorphic. The shared
    mechanism is the lever a strategy team can transplant.
    """

    def __init__(self, graph_engine: PropertyGraphEngine) -> None:
        """Connect to the knowledge graph.

        Args:
            graph_engine: Initialised ``PropertyGraphEngine`` instance.
        """
        self.engine = graph_engine

    # ------------------------------------------------------------------
    # Industry resolution
    # ------------------------------------------------------------------

    def _node(self, node_id: str) -> Dict[str, Any]:
        node = self.engine.get_node(node_id)
        if node is None:
            raise KeyError(f"Node '{node_id}' not found in knowledge graph.")
        return node

    def resolve_industry(self, node_id: str) -> Optional[str]:
        """Return the industry of a node, or None if unresolvable.

        Resolution order:
        1. ``metadata["industry"]`` on the node itself.
        2. Industry reachable via an outgoing ``manifests_in`` edge to an
           ``Industry`` entity (or any node carrying ``metadata["industry"]``).
        """
        node = self.engine.get_node(node_id)
        if node is None:
            return None
        industry = (node.get("metadata") or {}).get("industry")
        if industry:
            return str(industry)

        G = self.engine.to_networkx()
        for _, target, data in G.out_edges(node_id, data=True):
            if data.get("relationship_type") != "manifests_in":
                continue
            target_node = self.engine.get_node(target)
            if target_node is None:
                continue
            if target_node.get("entity_type") == "Industry":
                return target_node.get("canonical_name")
            meta_industry = (target_node.get("metadata") or {}).get("industry")
            if meta_industry:
                return str(meta_industry)
        return None

    # ------------------------------------------------------------------
    # Ego topology fingerprints
    # ------------------------------------------------------------------

    def _ego_labels(
        self, G: nx.DiGraph, center: str
    ) -> Dict[str, Tuple[str, str]]:
        """Map each ego node (center included) to its structural label.

        The center maps to ('CENTER', ''). A neighbour maps to the tuple
        (relationship_type, direction) of its edge to the center. Neighbours
        with edges in both directions keep the 'out' label (deterministic).
        """
        labels: Dict[str, Tuple[str, str]] = {center: ("CENTER", "")}
        for _, target, data in G.out_edges(center, data=True):
            rel = data.get("relationship_type", "relates_to")
            labels.setdefault(target, (rel, "out"))
        for source, _, data in G.in_edges(center, data=True):
            rel = data.get("relationship_type", "relates_to")
            labels.setdefault(source, (rel, "in"))
        return labels

    def _ego_struct(self, G: nx.DiGraph, center: str) -> nx.Graph:
        """Build an undirected, node-labelled ego graph for isomorphism.

        Nodes: center + all radius-1 neighbours.
        Edges: center-to-neighbour edges, plus neighbour-to-neighbour edges
        when two neighbours share a third neighbour (2-hop structural glue
        that distinguishes chains from star topologies).
        Node labels: (relationship_type, direction) pairs from the center.
        """
        labels = self._ego_labels(G, center)
        H = nx.Graph()
        H.add_nodes_from(labels)
        for _, target, data in G.out_edges(center, data=True):
            H.add_edge(center, target, rel=data.get("relationship_type", "relates_to"))
        for source, _, data in G.in_edges(center, data=True):
            H.add_edge(source, center, rel=data.get("relationship_type", "relates_to"))
        neighbours = [n for n in labels if n != center]
        for i, n1 in enumerate(neighbours):
            for n2 in neighbours[i + 1 :]:
                common = set(G.neighbors(n1)) & set(G.neighbors(n2))
                if common:
                    H.add_edge(n1, n2, rel="glue")
        for node, label in labels.items():
            H.nodes[node]["label"] = label
        return H

    def _ego_edge_weights(self, G: nx.DiGraph, center: str) -> List[float]:
        weights = []
        for _, _, data in G.out_edges(center, data=True):
            weights.append(float(data.get("weight", 1.0) or 1.0))
        for _, _, data in G.in_edges(center, data=True):
            weights.append(float(data.get("weight", 1.0) or 1.0))
        return sorted(weights, reverse=True)

    def _ego_predicate_labels(self, G: nx.DiGraph, center: str) -> List[str]:
        labels = []
        for _, _, data in G.out_edges(center, data=True):
            labels.append(f"{data.get('relationship_type', 'relates_to')}:out")
        for _, _, data in G.in_edges(center, data=True):
            labels.append(f"{data.get('relationship_type', 'relates_to')}:in")
        return labels

    def _ego_entity_types(self, G: nx.DiGraph, center: str) -> List[str]:
        types = []
        for _, target in G.out_edges(center):
            types.append(str(G.nodes[target].get("entity_type") or ""))
        for source, _ in G.in_edges(center):
            types.append(str(G.nodes[source].get("entity_type") or ""))
        return types

    # ------------------------------------------------------------------
    # Isomorphism
    # ------------------------------------------------------------------

    def _structural_fallback(
        self,
        H1: nx.Graph, H2: nx.Graph,
        labels1: Dict[str, Tuple[str, str]],
        labels2: Dict[str, Tuple[str, str]],
    ) -> bool:
        """Deterministic structural equality: label multiset + degree seq + edges."""
        if H1.number_of_nodes() != H2.number_of_nodes():
            return False
        if H1.number_of_edges() != H2.number_of_edges():
            return False
        l1 = sorted(labels1.values())
        l2 = sorted(labels2.values())
        if l1 != l2:
            return False
        d1 = sorted(d for _, d in H1.degree())
        d2 = sorted(d for _, d in H2.degree())
        return d1 == d2

    def _exact_isomorphic(
        self,
        H1: nx.Graph, H2: nx.Graph,
        labels1: Dict[str, Tuple[str, str]],
        labels2: Dict[str, Tuple[str, str]],
    ) -> bool:
        """Exact isomorphism on label-equal ego graphs (scipy VF2).

        Falls back to the structural label-multiset test when the ego graph
        exceeds ``MAX_ISO_SIZE`` nodes or scipy is unavailable.
        """
        if H1.number_of_nodes() > MAX_ISO_SIZE:
            return self._structural_fallback(H1, H2, labels1, labels2)
        if not _HAVE_GRAPH_MATCHER:  # pragma: no cover - scipy missing
            return self._structural_fallback(H1, H2, labels1, labels2)

        def node_match(n1: Dict[str, Any], n2: Dict[str, Any]) -> bool:
            return n1.get("label") == n2.get("label")

        matcher = GraphMatcher(H1, H2, node_match=node_match)
        for _ in matcher.isomorphisms_iter():
            return True
        return False

    # ------------------------------------------------------------------
    # Structural holes
    # ------------------------------------------------------------------

    def find_structural_holes(self, max_results: int = 10) -> List[Dict[str, Any]]:
        """Rank mechanism nodes that bridge multiple industries.

        A mechanism node is a *structural hole* when problem nodes from two
        or more distinct industries all connect to it. Ranked by
        cross-industry breadth, then bipartite betweenness centrality,
        then node id (deterministic).

        Args:
            max_results: Maximum number of holes to return.

        Returns:
            List of dicts: ``mechanism_id``, ``mechanism_name``,
            ``industries`` (sorted list), ``cross_industry_count``,
            ``betweenness``, ``bridges_problem_count``.
        """
        G = self.engine.to_networkx()

        B = nx.Graph()
        mechanism_name: Dict[str, str] = {}
        for u, v, data in G.edges(data=True):
            if data.get("relationship_type") not in (
                "bottlenecks", "accelerates", "disrupts", "substitutes"
            ):
                continue
            u_node = G.nodes[u]
            v_node = G.nodes[v]
            if u_node.get("entity_type") not in ANALOGY_NODE_TYPES:
                continue
            if v_node.get("entity_type") not in ANALOGY_NODE_TYPES:
                continue
            industry_u = (u_node.get("metadata") or {}).get("industry")
            industry_v = (v_node.get("metadata") or {}).get("industry")
            if industry_u and not industry_v:
                problem, mechanism = u, v
            elif industry_v and not industry_u:
                problem, mechanism = v, u
            else:
                continue
            B.add_edge(problem, mechanism)
            mechanism_name.setdefault(
                mechanism, str(v_node.get("canonical_name") or mechanism)
            )

        if not B.edges:
            return []

        betweenness = nx.betweenness_centrality(B)
        industries_by_mechanism: Dict[str, set] = {}
        problems_by_mechanism: Dict[str, int] = {}
        for problem, mechanism in B.edges:
            industry = self.resolve_industry(problem)
            problems_by_mechanism[mechanism] = (
                problems_by_mechanism.get(mechanism, 0) + 1
            )
            if industry:
                industries_by_mechanism.setdefault(mechanism, set()).add(industry)

        holes: List[Dict[str, Any]] = []
        for mechanism, industries in industries_by_mechanism.items():
            if len(industries) < 2:
                continue
            holes.append(
                {
                    "mechanism_id": mechanism,
                    "mechanism_name": mechanism_name.get(mechanism, mechanism),
                    "industries": sorted(industries),
                    "cross_industry_count": len(industries),
                    "betweenness": betweenness.get(mechanism, 0.0),
                    "bridges_problem_count": problems_by_mechanism.get(mechanism, 0),
                }
            )

        holes.sort(
            key=lambda h: (
                -h["cross_industry_count"],
                -h["betweenness"],
                h["mechanism_id"],
            )
        )
        return holes[:max_results]

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def find_structural_analogies(
        self,
        problem_entity_id: str,
        source_industry: str,
        target_industries: Optional[List[str]] = None,
        min_path_similarity: float = 0.5,
        include_same_domain: bool = False,
    ) -> List[Dict[str, Any]]:
        """Find cross-industry structural analogies for a problem node.

        Identifies the relational structure around ``problem_entity_id``
        (e.g. ``Problem -> [bottlenecks] -> Mechanism -> [accelerates] ->
        Metric``), then scans entities outside ``source_industry`` for
        isomorphic relational topologies.

        Args:
            problem_entity_id: Node id of the case problem.
            source_industry: Industry of the problem (card label, and the
                domain excluded from results by default).
            target_industries: Optional whitelist of industries to search.
                Nodes whose industry cannot be resolved are excluded when a
                whitelist is supplied.
            min_path_similarity: Minimum composite similarity score (0-1).
            include_same_domain: When True, same-industry candidates are
                retained and flagged ``same_domain=True`` (default False).

        Returns:
            Ranked list of analogy dicts, each with: ``analogy_title``,
            ``source_domain``, ``analogous_domain``,
            ``isomorphic_mechanism``, ``strategic_takeaway``,
            ``similarity_score``, ``exact_isomorphism``, ``source_node_id``,
            ``target_node_id``, ``target_name``, ``same_domain``,
            ``structural_hole``.

        Raises:
            KeyError: If ``problem_entity_id`` is not in the graph.
            ValueError: If ``min_path_similarity`` is outside [0, 1].
        """
        if not 0.0 <= min_path_similarity <= 1.0:
            raise ValueError("min_path_similarity must be within [0, 1].")
        self._node(problem_entity_id)  # raises KeyError if missing

        G = self.engine.to_networkx()
        problem_node = G.nodes[problem_entity_id]
        H_p = self._ego_struct(G, problem_entity_id)
        labels_p = self._ego_labels(G, problem_entity_id)
        w_p = self._ego_edge_weights(G, problem_entity_id)
        p_p = self._ego_predicate_labels(G, problem_entity_id)
        e_p = self._ego_entity_types(G, problem_entity_id)
        problem_name = str(problem_node.get("canonical_name") or problem_entity_id)

        hole_index = {h["mechanism_id"]: h for h in self.find_structural_holes()}

        candidates: List[Dict[str, Any]] = []
        for node_id in sorted(G.nodes):
            if node_id == problem_entity_id:
                continue
            node = G.nodes[node_id]
            if node.get("entity_type") not in ANALOGY_NODE_TYPES:
                continue
            if not (list(G.out_edges(node_id)) or list(G.in_edges(node_id))):
                continue  # isolated node: no relational structure

            industry = self.resolve_industry(node_id)
            same_domain = bool(industry) and industry == source_industry
            if same_domain and not include_same_domain:
                continue
            if target_industries is not None:
                if industry is None or industry not in target_industries:
                    continue

            H_c = self._ego_struct(G, node_id)
            labels_c = self._ego_labels(G, node_id)
            p_c = self._ego_predicate_labels(G, node_id)
            e_c = self._ego_entity_types(G, node_id)
            w_c = self._ego_edge_weights(G, node_id)

            exact = self._exact_isomorphic(H_p, H_c, labels_p, labels_c)
            score = (
                W_ISO * (1.0 if exact else 0.0)
                + W_PREDICATE * _jaccard(p_p, p_c)
                + W_ENTITY * _jaccard(e_p, e_c)
                + W_WEIGHT * _cosine(w_p, w_c)
            )
            if not exact and H_p.number_of_nodes() == H_c.number_of_nodes():
                # Near-isomorphic bonus: same ego size + full predicate overlap.
                if _jaccard(p_p, p_c) >= 1.0:
                    score += 0.25

            if score < min_path_similarity:
                continue

            target_name = str(node.get("canonical_name") or node_id)
            mechanism_p = self._dominant_mechanism(G, problem_entity_id)
            mechanism_c = self._dominant_mechanism(G, node_id)

            hole = None
            if mechanism_c and mechanism_c in hole_index:
                h = hole_index[mechanism_c]
                hole = {
                    "mechanism_id": h["mechanism_id"],
                    "industries": h["industries"],
                    "cross_industry_count": h["cross_industry_count"],
                }

            candidates.append(
                {
                    "analogy_title": f"{target_name} $\\approx$ {problem_name}",
                    "source_domain": source_industry,
                    "analogous_domain": industry or "unclassified",
                    "isomorphic_mechanism": self._mechanism_pattern(
                        G, mechanism_p, mechanism_c, problem_name, target_name
                    ),
                    "strategic_takeaway": self._takeaway(
                        G, problem_name, source_industry, target_name,
                        industry or "unclassified", mechanism_p, mechanism_c,
                    ),
                    "similarity_score": round(score, 4),
                    "exact_isomorphism": exact,
                    "source_node_id": problem_entity_id,
                    "target_node_id": node_id,
                    "target_name": target_name,
                    "same_domain": same_domain,
                    "structural_hole": hole,
                }
            )

        candidates.sort(
            key=lambda c: (
                -c["similarity_score"],
                not c["exact_isomorphism"],
                c["analogous_domain"],
                c["target_node_id"],
            )
        )
        return candidates

    # ------------------------------------------------------------------
    # Card content helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dominant_mechanism(G: nx.DiGraph, center: str) -> Optional[str]:
        """Highest-weight causal neighbour (out or in) of the center."""
        best_id: Optional[str] = None
        best_weight = -1.0
        edges = list(G.out_edges(center, data=True)) + list(
            G.in_edges(center, data=True)
        )
        for u, v, data in edges:
            rel = data.get("relationship_type")
            if rel not in ("bottlenecks", "accelerates", "disrupts", "substitutes"):
                continue
            other = v if u == center else u
            weight = float(data.get("weight", 1.0) or 1.0)
            if weight > best_weight:
                best_weight = weight
                best_id = other
        return best_id

    def _mechanism_pattern(
        self,
        G: nx.DiGraph,
        mech_p: Optional[str],
        mech_c: Optional[str],
        problem_name: str,
        target_name: str,
    ) -> str:
        if mech_p and mech_c:
            name_p = str(G.nodes[mech_p].get("canonical_name") or mech_p)
            name_c = str(G.nodes[mech_c].get("canonical_name") or mech_c)
            return (
                f"Shared relational pattern: '{problem_name}' and "
                f"'{target_name}' both route through a {name_p} mechanism "
                f"({name_p} $\\to$ {name_c}) — the causal lever transfers."
            )
        if mech_p:
            name_p = str(G.nodes[mech_p].get("canonical_name") or mech_p)
            return f"Shared relational pattern anchored on {name_p}."
        return "Shared relational topology (no single dominant mechanism)."

    def _takeaway(
        self,
        G: nx.DiGraph,
        problem_name: str,
        source_industry: str,
        target_name: str,
        target_industry: str,
        mech_p: Optional[str],
        mech_c: Optional[str],
    ) -> str:
        detail = ""
        if mech_p and mech_c:
            name_p = str(G.nodes[mech_p].get("canonical_name") or mech_p)
            name_c = str(G.nodes[mech_c].get("canonical_name") or mech_c)
            detail = (
                f" The transferable lever is {name_p} ({source_industry}) "
                f"applied through {name_c} ({target_industry})."
            )
        return (
            f"Transplant the proven play from {target_industry}: apply "
            f"{target_name}'s handling of this structure to "
            f"'{problem_name}' in {source_industry}.{detail}"
        )

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def format_analogy_cards(self, analogies: List[Dict[str, Any]]) -> str:
        """Format analogies as executive case cards.

        Args:
            analogies: Output of ``find_structural_analogies``.

        Returns:
            Plain-text block with one card per analogy, ranked by
            similarity score. Empty input yields a header plus a no-match
            note.
        """
        if not analogies:
            return (
                "CROSS-INDUSTRY ANALOGY CARDS\n"
                "================================\n"
                "No structural analogies met the similarity threshold.\n"
            )

        lines: List[str] = []
        lines.append("CROSS-INDUSTRY ANALOGY CARDS")
        lines.append("================================")
        ranked = sorted(
            analogies,
            key=lambda c: (
                -float(c.get("similarity_score", 0.0)),
                not c.get("exact_isomorphism", False),
                str(c.get("target_node_id", "")),
            ),
        )
        for i, card in enumerate(ranked, start=1):
            title = card.get("analogy_title", "Untitled")
            lines.append("")
            lines.append(f"ANALOGY {i} — {title}")
            lines.append("-" * len(f"ANALOGY {i} — {title}"))
            lines.append(f"  Source domain:      {card.get('source_domain', 'n/a')}")
            lines.append(f"  Analogous domain:   {card.get('analogous_domain', 'n/a')}")
            lines.append(
                f"  Similarity score:   {float(card.get('similarity_score', 0.0)):.4f}"
            )
            if card.get("exact_isomorphism"):
                lines.append("  Structural match:   EXACT ISOMORPHIC TOPOLOGY")
            if card.get("same_domain"):
                lines.append("  Domain note:          Same-industry (intra-domain)")
            hole = card.get("structural_hole")
            if hole:
                industries = ", ".join(hole.get("industries", []))
                lines.append(
                    f"  Structural hole:    bridges {hole.get('cross_industry_count')} "
                    f"industries ({industries})"
                )
            lines.append(f"  Mechanism:          {card.get('isomorphic_mechanism', '')}")
            lines.append(f"  Strategic takeaway: {card.get('strategic_takeaway', '')}")
        lines.append("")
        return "\n".join(lines)
