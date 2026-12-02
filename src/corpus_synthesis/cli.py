#!/usr/bin/env python3
"""Corpus Synthesis CLI Entrypoint.

Provides a turnkey command-line interface for the Dynamic Kinetic Graph &
Hierarchical Synthesis Engine:
- stats: Display database metrics across documents, claims, and graph elements
- extract: Run multi-modal document extraction pipeline (CS02)
- ingest-claims: Extract atomic claims and seed property knowledge graph (CS04, CS07)
- explore: Explore dynamic query subgraphs and Personalized PageRank (CS08)
- tree: Generate MECE issue trees with strict stage title conventions (CS14)
- synthesize: Execute end-to-end turnkey casing cracking and deliverable export (CS15)

Usage:
    python -m corpus_synthesis stats
    python -m corpus_synthesis synthesize --company "Carlsberg" --question "How can Carlsberg defend market share in Vietnam?"
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import CORPUS_DB, DB_PATH as DEFAULT_DB_PATH, EXTRACTIONS_DIR

from .casing_synthesizer import StrategicCasingSynthesizer
from .exploration_engine import QuerySubgraphExplorer
from .extractor import extract_batch
from .frontier_expander import ActiveFrontierExpander, QueryCompiler
from .graph_db import PropertyGraphEngine, VALID_ENTITY_TYPES, VALID_RELATIONSHIP_TYPES
from .issue_tree_generator import IssueTreeGenerator
from .propositionizer import (
    AtomicClaim,
    detect_contradictions,
    extract_propositions,
    normalize_entity,
    store_propositions,
)

logger = logging.getLogger("corpus_synthesis")


# ---------------------------------------------------------------------------
# Predicate to Relationship Mapping
# ---------------------------------------------------------------------------

PREDICATE_REL_MAP = {
    "accelerates": "accelerates",
    "accelerate": "accelerates",
    "accelerated": "accelerates",
    "boosts": "accelerates",
    "boost": "accelerates",
    "increases": "accelerates",
    "increase": "accelerates",
    "drives": "accelerates",
    "drive": "accelerates",
    "improves": "accelerates",
    "expands": "accelerates",
    "expand": "accelerates",
    "bottlenecks": "bottlenecks",
    "bottleneck": "bottlenecks",
    "delays": "bottlenecks",
    "stalls": "bottlenecks",
    "restricts": "bottlenecks",
    "impairs": "bottlenecks",
    "slows down": "bottlenecks",
    "disrupts": "disrupts",
    "disrupt": "disrupts",
    "destroys": "disrupts",
    "eliminates": "disrupts",
    "substitutes": "substitutes",
    "substitute": "substitutes",
    "replaces": "substitutes",
    "regulates": "regulates",
    "regulate": "regulates",
    "governs": "regulates",
    "mandates": "regulates",
    "manifests_in": "manifests_in",
    "sourced_from": "sourced_from",
    "located_in": "located_in",
    "located in": "located_in",
    "operates in": "located_in",
    "based in": "located_in",
    "distributed_through": "distributed_through",
    "distributed through": "distributed_through",
    "sold through": "distributed_through",
    "reaches via": "distributed_through",
    "serves": "serves",
    "serve": "serves",
    "targets segment": "serves",
    "caters to": "serves",
    "mitigates": "mitigates",
    "mitigate": "mitigates",
    "resolves": "mitigates",
    "addresses": "mitigates",
    "solves": "mitigates",
    "partners_with": "partners_with",
    "partners with": "partners_with",
    "collaborates with": "partners_with",
    "allies with": "partners_with",
    "targets": "targets",
    "target": "targets",
    "decomposes_into": "decomposes_into",
    "decomposes into": "decomposes_into",
    "broken down into": "decomposes_into",
    "consists of": "decomposes_into",
    "couples_with": "couples_with",
    "couples with": "couples_with",
    "depends on": "couples_with",
    "synchronizes with": "couples_with",
}


def cmd_stats(args: argparse.Namespace) -> int:
    """Displays corpus synthesis database statistics."""
    db_path = Path(args.db) if args.db else DEFAULT_DB_PATH
    if not db_path.exists():
        print(f"[!] Database not found at: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    print("=" * 60)
    print(f"CORPUS SYNTHESIS REPOSITORY METRICS ({db_path.name})")
    print("=" * 60)

    # 1. Document Registry
    try:
        total_docs = conn.execute("SELECT count(*) FROM document_registry").fetchone()[0]
        extracted = conn.execute("SELECT count(*) FROM document_registry WHERE extraction_status = 'text_extracted'").fetchone()[0]
        failed = conn.execute("SELECT count(*) FROM document_registry WHERE extraction_status = 'failed'").fetchone()[0]
        print(f"Documents Registered:  {total_docs:,}")
        print(f"  - Extracted to MD:   {extracted:,} ({extracted / max(1, total_docs) * 100:.1f}%)")
        print(f"  - Failed/Pending:    {failed:,}")
    except Exception as e:
        print(f"Document Registry:     [Not initialized: {e}]")

    # 2. Atomic Claims
    try:
        total_claims = conn.execute("SELECT count(*) FROM atomic_claims").fetchone()[0]
        sources = conn.execute("SELECT count(DISTINCT source_id) FROM atomic_claims").fetchone()[0]
        pos = conn.execute("SELECT count(*) FROM atomic_claims WHERE polarity = 'positive'").fetchone()[0]
        neg = conn.execute("SELECT count(*) FROM atomic_claims WHERE polarity = 'negative'").fetchone()[0]
        cond = conn.execute("SELECT count(*) FROM atomic_claims WHERE polarity = 'conditional'").fetchone()[0]
        print(f"\nAtomic Claims (Dense X Retrieval): {total_claims:,}")
        print(f"  - Contributing Sources:          {sources:,}")
        print(f"  - Polarities:                    +{pos:,} positive / -{neg:,} negative / ?{cond:,} conditional")
    except Exception as e:
        print(f"Atomic Claims:         [Not initialized: {e}]")

    # 3. Knowledge Graph
    try:
        total_nodes = conn.execute("SELECT count(*) FROM kg_nodes").fetchone()[0]
        total_edges = conn.execute("SELECT count(*) FROM kg_edges").fetchone()[0]
        print(f"\nEmbedded Property Graph:")
        print(f"  - Entity Nodes:                  {total_nodes:,}")
        print(f"  - Causal / Structural Edges:     {total_edges:,}")
    except Exception as e:
        print(f"Knowledge Graph:       [Not initialized: {e}]")

    conn.close()
    print("=" * 60)
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    """Executes multi-modal document extraction on registered exemplars."""
    print(f"[*] Starting extraction pipeline over document_registry...")
    results = extract_batch(limit=args.limit, db_path=args.db)
    success = sum(1 for r in results if r["status"] == "success")
    print(f"[+] Extraction completed: {success}/{len(results)} processed successfully.")
    return 0


def cmd_ingest_claims(args: argparse.Namespace) -> int:
    """Ingests extracted Markdown files into atomic_claims and populates knowledge graph."""
    db_path = Path(args.db) if args.db else DEFAULT_DB_PATH
    graph_engine = PropertyGraphEngine(db_path)
    extractions_dir = Path(args.extractions) if args.extractions else EXTRACTIONS_DIR

    md_files = sorted(extractions_dir.glob("*.md"))
    if not md_files:
        print(f"[!] No extracted Markdown files found in {extractions_dir}")
        return 1

    if args.limit:
        md_files = md_files[:args.limit]

    print(f"[*] Batch propositionizing and graph indexing {len(md_files)} documents...")

    total_claims = 0
    total_nodes = 0
    total_edges = 0

    for idx, md_file in enumerate(md_files, 1):
        source_id = md_file.stem
        try:
            text = md_file.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            continue

        # Extract claims from first 8,000 characters to prevent runaway token bills while capturing key narrative
        chunk = text[:8000]
        claims = extract_propositions(chunk, source_id=source_id)
        if claims:
            persisted = store_propositions(claims, db_path=graph_engine._get_connection())
            total_claims += persisted

            # Map into Property Graph
            for c in claims:
                # Add subject node
                s_id = f"node_{normalize_entity(c.subject).replace(' ', '_')}"
                if len(s_id) > 5 and len(c.subject) <= 50:
                    try:
                        graph_engine.add_node(
                            node_id=s_id,
                            canonical_name=c.subject,
                            entity_type="Company" if any(w in c.subject.lower() for w in ("carlsberg", "maersk", "ikea", "co", "corp", "inc", "group")) else "StrategicConcept",
                        )
                        total_nodes += 1
                    except Exception:
                        pass

                # Add object node
                o_id = f"node_{normalize_entity(c.object).replace(' ', '_')}"
                if len(o_id) > 5 and len(c.object) <= 50:
                    try:
                        graph_engine.add_node(
                            node_id=o_id,
                            canonical_name=c.object,
                            entity_type="Metric" if any(w in c.object.lower() for w in ("margin", "cost", "revenue", "loss", "capacity", "rate")) else "StrategicConcept",
                        )
                        total_nodes += 1
                    except Exception:
                        pass

                # Add edge if predicate matches known relationship
                p_norm = c.predicate.strip().lower()
                rel_type = PREDICATE_REL_MAP.get(p_norm, "accelerates" if c.polarity == "positive" else "bottlenecks")
                if len(s_id) > 5 and len(o_id) > 5 and s_id != o_id:
                    edge_id = f"edge_{s_id[:12]}_{rel_type[:4]}_{o_id[:12]}"
                    try:
                        graph_engine.add_edge(
                            edge_id=edge_id,
                            source_node=s_id,
                            target_node=o_id,
                            relationship_type=rel_type,
                            weight=c.confidence,
                            supporting_claim_id=c.claim_id,
                        )
                        total_edges += 1
                    except Exception:
                        pass

        if idx % 10 == 0 or idx == len(md_files):
            print(f"  [{idx}/{len(md_files)}] Processed: {total_claims:,} claims, {total_nodes:,} nodes, {total_edges:,} edges.")

    graph_engine.close()
    print(f"\n[+] Ingestion complete: {total_claims:,} atomic claims, {total_nodes:,} nodes, {total_edges:,} edges.")
    return 0


def cmd_explore(args: argparse.Namespace) -> int:
    """Explores query-centric subgraphs radiating from seeds."""
    explorer = QuerySubgraphExplorer(engine_or_path=args.db)
    seeds = [s.strip() for s in args.seeds.split(",")]
    print(f"[*] Exploring subgraph around seeds: {seeds} (max_hops={args.hops})...")
    res = explorer.extract_query_subgraph(seed_entities=seeds, max_hops=args.hops)
    print(f"[+] Reached {res['node_count']} nodes and {res['edge_count']} edges.")
    if res["nodes"]:
        print("\nTop Reachable Entities:")
        for n in res["nodes"][:10]:
            print(f"  - {n['canonical_name']} ({n['entity_type']})")
    return 0


def cmd_tree(args: argparse.Namespace) -> int:
    """Generates an automated MECE issue tree matching standing casing rules."""
    gen = IssueTreeGenerator()
    tree = gen.build_issue_tree(
        case_question=args.question,
        target_company=args.company,
    )
    print(gen.export_markdown(tree))
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    """Executes turnkey case cracking synthesis and exports deliverable."""
    synthesizer = StrategicCasingSynthesizer(db_path=args.db)
    print(f"[*] Synthesizing strategic case for: {args.company}...")
    print(f"    Root Question: {args.question}")
    print(f"    Industry:      {args.industry or 'Auto-detected'}")

    dossier = synthesizer.synthesize_case(
        target_company=args.company,
        root_question=args.question,
        industry=args.industry,
    )

    md = synthesizer.export_executive_summary_markdown(dossier)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"\n[+] Executive deliverable written to: {out_path.resolve()}")
    else:
        print("\n" + md)

    return 0


def cmd_research_task(args: argparse.Namespace) -> int:
    """Executes a single search query on a single channel and ingests claims into graph."""
    corpus_db = Path(args.corpus_db) if args.corpus_db else CORPUS_DB
    expander = ActiveFrontierExpander(
        corpus_db_path=corpus_db,
        graph_db_path=args.db,
    )
    print(f"[*] Running Single-Channel Research Task:")
    print(f"    Query:   {args.query}")
    print(f"    Channel: {args.channel}")
    print(f"    Domain:  {args.domain}")
    print(f"    Limit:   {args.limit}")

    result = expander.research_single_task(
        query=args.query,
        channel=args.channel,
        domain=args.domain,
        limit=args.limit,
        output_path=args.output,
    )
    print(f"[+] Task Complete:")
    print(f"    - New Docs Downloaded: {result['new_docs_count']}")
    print(f"    - Duplicates Skipped:  {result['duplicates_count']}")
    print(f"    - Claims Extracted:    {result['claims_extracted']}")
    if args.output:
        print(f"    - Report Saved:        {args.output}")
    return 0


def cmd_expand_frontier(args: argparse.Namespace) -> int:
    """Executes iterative active expansion loop until queries run out or max_iterations reached."""
    corpus_db = Path(args.corpus_db) if args.corpus_db else CORPUS_DB
    expander = ActiveFrontierExpander(
        corpus_db_path=corpus_db,
        graph_db_path=args.db,
        temperature=args.temperature,
    )
    print(f"[*] Starting Active Frontier Expansion across Business Casing & Software Development...")
    print(f"    Corpus DB:        {corpus_db}")
    print(f"    Graph DB:         {args.db}")
    print(f"    Max Iterations:   {args.iterations}")
    print(f"    Docs per Query:   {args.docs_per_query}")
    print(f"    Temperature:      {args.temperature:.2f}")
    print(f"    Parallel Workers: {args.parallel}")
    print(f"    Use Codex CLI:    {args.use_codex}")

    reports = expander.run_until_exhaustion(
        max_iterations=args.iterations,
        max_docs_per_query=args.docs_per_query,
        temperature=args.temperature,
        parallel_workers=args.parallel,
        use_codex=args.use_codex,
    )
    print(f"\n{'=' * 65}")
    print(f"[+] Active Frontier Expansion Finished: {len(reports)} cycles executed.")
    print(f"{'=' * 65}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="corpus_synthesis",
        description="Dynamic Kinetic Graph & Hierarchical Synthesis Engine for Strategic Casing.",
    )
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # stats
    subparsers.add_parser("stats", help="Display repository metrics and table counts.")

    # extract
    p_extract = subparsers.add_parser("extract", help="Run multi-modal document extraction pipeline.")
    p_extract.add_argument("--limit", type=int, default=None, help="Max documents to extract.")

    # ingest-claims
    p_ingest = subparsers.add_parser("ingest-claims", help="Propositionize extracted docs and populate graph.")
    p_ingest.add_argument("--extractions", type=str, default=str(EXTRACTIONS_DIR), help="Path to extractions folder.")
    p_ingest.add_argument("--limit", type=int, default=None, help="Limit number of documents to ingest.")

    # explore
    p_explore = subparsers.add_parser("explore", help="Explore dynamic subgraphs around seed entities.")
    p_explore.add_argument("--seeds", type=str, required=True, help="Comma-separated seed entity names/ids.")
    p_explore.add_argument("--hops", type=int, default=2, help="Maximum traversal hops.")

    # tree
    p_tree = subparsers.add_parser("tree", help="Generate MECE issue tree.")
    p_tree.add_argument("--company", type=str, required=True, help="Target firm name.")
    p_tree.add_argument("--question", type=str, required=True, help="Root strategic question.")

    # synthesize
    p_synth = subparsers.add_parser("synthesize", help="Run turnkey end-to-end case cracking pipeline.")
    p_synth.add_argument("--company", type=str, required=True, help="Target firm name.")
    p_synth.add_argument("--question", type=str, required=True, help="Root strategic question.")
    p_synth.add_argument("--industry", type=str, default=None, help="Operating industry.")
    p_synth.add_argument("--output", type=str, default=None, help="Path to save markdown deliverable.")

    # research-task
    p_task = subparsers.add_parser("research-task", help="Execute single search query on single channel.")
    p_task.add_argument("--query", type=str, required=True, help="Search query string.")
    p_task.add_argument("--channel", type=str, required=True, choices=["consensus", "ntu_library", "nus_library", "verified_web"], help="Research channel.")
    p_task.add_argument("--domain", type=str, default="business-cases", help="Domain: business-cases or software-engineering.")
    p_task.add_argument("--limit", type=int, default=2, help="Max documents to retrieve.")
    p_task.add_argument("--output", type=str, default=None, help="Path to output result JSON.")
    p_task.add_argument("--corpus-db", type=str, default=None, help="Path to central corpus.db.")

    # expand-frontier
    p_expand = subparsers.add_parser("expand-frontier", help="Run active retrieval loop from seed exemplars until queries run out.")
    p_expand.add_argument("--iterations", type=int, default=3, help="Maximum expansion cycles to execute.")
    p_expand.add_argument("--docs-per-query", type=int, default=2, help="Number of documents to fetch per query.")
    p_expand.add_argument("--corpus-db", type=str, default=None, help="Path to central corpus.db.")
    p_expand.add_argument("--temperature", type=float, default=0.4, help="Sampling temperature for query variations & interior node re-visitation.")
    p_expand.add_argument("--parallel", type=int, default=5, help="Number of parallel subagents (default 5).")
    p_expand.add_argument("--use-codex", action="store_true", help="Launch SoCLaaS Codex CLI subagents for research tasks.")

    args = parser.parse_args()

    commands = {
        "stats": cmd_stats,
        "extract": cmd_extract,
        "ingest-claims": cmd_ingest_claims,
        "explore": cmd_explore,
        "tree": cmd_tree,
        "synthesize": cmd_synthesize,
        "research-task": cmd_research_task,
        "expand-frontier": cmd_expand_frontier,
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn:
        sys.exit(cmd_fn(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
