"""Offline demo on invented data.

"Northwind Chill" and every statement about it are fictional. The demo uses a
temporary database. It needs no network, no API key and no private data.

Run from the repository root:

    python examples/synthetic_demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from corpus_synthesis.action_simulator import StrategicActionSimulator
from corpus_synthesis.exploration_engine import QuerySubgraphExplorer
from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.issue_tree_generator import IssueTreeGenerator
from corpus_synthesis.kinetic_ontology import get_standard_casing_actions
from corpus_synthesis.propositionizer import (
    detect_contradictions,
    extract_propositions,
    store_propositions,
)

# Two invented "sources" that disagree with each other.
SOURCES = {
    "fictional_report_a": "Automation increases operating margin. Northwind Chill expands depot capacity.",
    "fictional_report_b": "Automation reduces operating margin during demand downturns.",
}

NODES = [
    ("northwind", "Northwind Chill", "Company"),
    ("depot", "Automated Depot", "Technology"),
    ("throughput", "Depot Throughput", "Metric"),
    ("spoilage", "Spoilage Risk", "Bottleneck"),
    ("shops", "Corner Shops", "CustomerSegment"),
    ("unrelated", "Unrelated Topic", "StrategicConcept"),
]

EDGES = [
    ("northwind", "depot", "targets"),
    ("depot", "throughput", "accelerates"),
    ("depot", "spoilage", "mitigates"),
    ("northwind", "shops", "serves"),
]


def section(title: str) -> None:
    print()
    print(f"== {title} ==")


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = Path(tmp) / "demo.db"

        section("1. Atomic claims (deterministic regex parser)")
        for source_id, text in SOURCES.items():
            claims = extract_propositions(text, source_id=source_id)
            store_propositions(claims, db_path=db)
            for c in claims:
                condition = f" [condition: {c.context_condition}]" if c.context_condition else ""
                print(f"{source_id}: ({c.subject} | {c.predicate} | {c.object}){condition}")

        section("2. Contradictions (antonym and polarity rules)")
        tensions = detect_contradictions(db_path=db)
        if not tensions:
            print("none found")
        for t in tensions:
            print(f"{t['conflict_type']}: {t['tension_summary']}")

        engine = PropertyGraphEngine(db)
        try:
            for node_id, name, entity_type in NODES:
                engine.add_node(node_id, name, entity_type)
            for source, target, relation in EDGES:
                engine.add_edge(f"{source}__{target}", source, target, relation)

            explorer = QuerySubgraphExplorer(engine)
            section("3. Two-hop subgraph around the company (hand-built graph)")
            subgraph = explorer.extract_query_subgraph(["Northwind Chill"], max_hops=2)
            print(f"nodes: {subgraph['node_count']}  edges: {subgraph['edge_count']}")

            section("4. Personalized PageRank, seeded on the company")
            scores = explorer.compute_personalized_pagerank(["Northwind Chill"])
            names = {node_id: name for node_id, name, _ in NODES}
            for node_id, score in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
                print(f"{score:.3f}  {names[node_id]}")
        finally:
            engine.close()

        section("5. Action simulation (rule gates on made-up numbers)")
        actions = get_standard_casing_actions()
        baseline = {
            "capex_budget": 50_000_000.0,
            "unencumbered_cash_reserve": 25_000_000.0,
            "capacity_units": 100,
            "automated_depot_count": 0,
            "throughput_capacity": 2000,
            "ebitda_margin": 0.14,
        }
        plan = [
            (
                actions["ExpandCapacity"],
                {
                    "capex_required": 10_000_000.0,
                    "expected_roi": 0.18,
                    "timeline_months": 12,
                    "additional_capacity_units": 50,
                },
            ),
            (
                actions["ProcureAutomatedDepot"],
                {
                    "depot_cost": 8_000_000.0,
                    "logistics_throughput": 6000,
                    "payback_period_years": 3.0,
                    "throughput_capacity_added": 500,
                },
            ),
        ]
        result = StrategicActionSimulator(baseline).simulate_action_sequence(plan, horizon_years=3)
        for event in result["audit_log"]:
            print(f"year {event['year']}: {event['action']} -> {event['status']}")
        print(f"capex committed: {result['accumulated_capex']:,.0f}")
        print(f"risks listed: {len(result['identified_risks'])}")

        section("6. Issue tree (template-based, not validated for MECE)")
        generator = IssueTreeGenerator()
        tree = generator.build_issue_tree(
            case_question="How can Northwind Chill reduce spoilage?",
            target_company="Northwind Chill",
        )
        for stage in tree["stages"]:
            print(stage["stage_title"])


if __name__ == "__main__":
    main()
