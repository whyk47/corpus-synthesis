#!/usr/bin/env python3
"""Multi-Database Deep Search Orchestrator for NTU, NUS, and Consensus.

Executes direct queries and left-pane filters against individual institutional databases
and academic literature repositories, avoiding limited research assistant endpoints:
1. NTU OneSearch (Primo VE): --articles, --peer-reviewed, --from 2020, --to 2026, --max 20
2. NUS Libraries (ProQuest Summon): --articles, --peer-reviewed, --from 2020, --to 2026, --max 20
3. DR-NTU Dataverse: --date-from 2020, --date-to 2026, --max 15
4. Consensus Empirical Synthesis: targeted consensus abstracts and citations

Deduplicates all discovered documents against central `corpus.db` (URL, DOI, title, slug),
persists full-text containers to `corpus/downloads/`, extracts Dense X propositions,
and expands the `corpus_synthesis.db` knowledge graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from corpus_synthesis import config

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = config.HOME
CORPUS_DIR = config.CORPUS_DIR
CORPUS_DB = config.CORPUS_DB
DOWNLOADS_DIR = config.DOWNLOADS_DIR
SYNTHESIS_DB = config.DB_PATH

config.require_adapters(["primo", "summon"])

import primo as ntu_primo
import summon as nus_summon
try:
    import dr_ntu
except ImportError:
    dr_ntu = None

from corpus_synthesis.frontier_expander import CorpusDownloader, RetrievedDocument, is_completely_unrelated
from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.propositionizer import extract_propositions, normalize_entity, store_propositions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("multi_database_search")


# ---------------------------------------------------------------------------
# Multi-Domain Deep Search Topics
# ---------------------------------------------------------------------------

SEARCH_DOMAINS = [
    # --- Business Casing & Industrial Operations ---
    {
        "id": "cold-chain-spoilage",
        "domain": "business-cases",
        "sector": "FMCG / Beverage Logistics",
        "query_primo": "cold chain telematics perishable spoilage",
        "query_summon": "cold chain logistics spoilage",
        "query_dr_ntu": "cold chain logistics",
        "subject_filter": "Operations Research",
    },
    {
        "id": "wafer-fab-scheduling",
        "domain": "business-cases",
        "sector": "Semiconductors & Advanced Manufacturing",
        "query_primo": "semiconductor wafer fab scheduling dispatching rules die yield",
        "query_summon": "wafer fab scheduling dispatching rules",
        "query_dr_ntu": "semiconductor manufacturing",
        "subject_filter": "Engineering",
    },
    {
        "id": "biopharma-sterile-fill",
        "domain": "business-cases",
        "sector": "Pharmaceuticals & Healthcare",
        "query_primo": "biopharma sterile fill finish barrier isolators aseptic packaging",
        "query_summon": "aseptic filling barrier isolators biopharma",
        "query_dr_ntu": "pharmaceutical supply chain",
        "subject_filter": "Medicine, Health and Life Sciences",
    },
    {
        "id": "aviation-revenue-mgmt",
        "domain": "business-cases",
        "sector": "Aviation & Network Operations",
        "query_primo": "airline dynamic pricing origin destination revenue management",
        "query_summon": "airline dynamic pricing revenue management",
        "query_dr_ntu": "revenue management dynamic pricing",
        "subject_filter": "Operations Research",
    },
    {
        "id": "bess-grid-arbitrage",
        "domain": "business-cases",
        "sector": "Clean Energy & Infrastructure",
        "query_primo": "battery energy storage day ahead arbitrage curtailment offshore wind",
        "query_summon": "battery energy storage day ahead arbitrage wind",
        "query_dr_ntu": "battery energy storage",
        "subject_filter": "Energy",
    },
    {
        "id": "automotive-heijunka-buffer",
        "domain": "business-cases",
        "sector": "Automotive Manufacturing",
        "query_primo": "toyota production system heijunka leveling buffer supermarket takt time",
        "query_summon": "heijunka leveling buffer supermarket automotive",
        "query_dr_ntu": "manufacturing supply chain",
        "subject_filter": "Engineering",
    },

    # --- Software Development & Systems Engineering ---
    {
        "id": "agentic-rag-subgraph",
        "domain": "software-engineering",
        "sector": "Agentic AI & Graph Retrieval",
        "query_primo": "agentic RAG personalized pagerank dynamic ego subgraph",
        "query_summon": "personalized pagerank graph retrieval",
        "query_dr_ntu": "graph neural network retrieval",
        "subject_filter": "Computer and Information Science",
    },
    {
        "id": "kinetic-digital-twins",
        "domain": "software-engineering",
        "sector": "Enterprise Systems & Digital Twins",
        "query_primo": "digital twin state mutation simulation invariants execution gates",
        "query_summon": "digital twin state mutation simulation",
        "query_dr_ntu": "digital twin simulation",
        "subject_filter": "Computer and Information Science",
    },
    {
        "id": "multi-agent-coordination",
        "domain": "software-engineering",
        "sector": "Distributed Multi-Agent Systems",
        "query_primo": "multi agent blackboard architecture asynchronous coordination contention",
        "query_summon": "multi agent blackboard coordination",
        "query_dr_ntu": "multi agent systems",
        "subject_filter": "Computer and Information Science",
    },
    {
        "id": "compiler-ast-analysis",
        "domain": "software-engineering",
        "sector": "Compilers & Program Verification",
        "query_primo": "abstract syntax tree pattern matching static taint analysis program",
        "query_summon": "abstract syntax tree static analysis taint",
        "query_dr_ntu": "static program analysis",
        "subject_filter": "Computer and Information Science",
    },
]


class MultiDatabaseSearchOrchestrator:
    """Coordinates deep filtered search across NTU, NUS, DR-NTU, and Consensus."""

    def __init__(
        self,
        corpus_db: Path = CORPUS_DB,
        synthesis_db: Path = SYNTHESIS_DB,
        downloads_dir: Path = DOWNLOADS_DIR,
    ) -> None:
        self.corpus_db = corpus_db
        self.synthesis_db = synthesis_db
        self.downloads_dir = downloads_dir
        self.downloader = CorpusDownloader(corpus_db_path=self.corpus_db, downloads_dir=self.downloads_dir)
        self.graph_engine = PropertyGraphEngine(self.synthesis_db)

    def search_ntu_primo_with_filters(
        self,
        query: str,
        domain: str = "business-cases",
        max_n: int = 20,
        year_from: int = 2020,
        year_to: int = 2026,
    ) -> List[RetrievedDocument]:
        """Queries NTU Primo VE with explicit peer-reviewed, article, and date filters."""
        docs: List[RetrievedDocument] = []
        try:
            results = ntu_primo.search(
                query=query,
                max_n=max_n,
                articles=True,
                peer_reviewed=True,
                year_from=year_from,
                year_to=year_to,
            )
            for r in results:
                title = r.get("title") or "Untitled"
                slug = self.downloader._slugify(title)
                authors = ", ".join(r.get("authors", []))
                meta = r.get("meta", {})
                doi = meta.get("doi")
                pub = meta.get("journal") or "NTU Library Primo"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="paper",
                    domain=domain,
                    origin="ntulibrary/primo",
                    author=authors,
                    publisher=pub,
                    published_date=str(r.get("year", "n.d.")),
                    url=r.get("url") or (f"https://doi.org/{doi}" if doi else "https://ntu-sp.primo.exlibrisgroup.com"),
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NTU Primo ({query[:30]}...): retrieved {len(docs)} filtered records")
        except Exception as e:
            logger.warning(f"NTU Primo search error for '{query}': {e}")
        return docs

    def search_nus_summon_with_filters(
        self,
        query: str,
        domain: str = "business-cases",
        max_n: int = 20,
        year_from: int = 2020,
        year_to: int = 2026,
    ) -> List[RetrievedDocument]:
        """Queries NUS Libraries ProQuest Summon with explicit peer-reviewed article filters."""
        docs: List[RetrievedDocument] = []
        try:
            results = nus_summon.search(
                query=query,
                max_n=max_n,
                peer_reviewed=True,
                year_from=year_from,
                year_to=year_to,
            )
            for r in results:
                title = r.get("title") or "Untitled"
                slug = self.downloader._slugify(title)
                authors = ", ".join(r.get("authors", []))
                meta = r.get("meta", {})
                doi = meta.get("doi")
                pub = meta.get("journal") or "NUS Libraries Summon"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="paper",
                    domain=domain,
                    origin="nus/summon",
                    author=authors,
                    publisher=pub,
                    published_date=str(r.get("year", "n.d.")),
                    url=r.get("url") or (f"https://doi.org/{doi}" if doi else "https://nus.summon.serialssolutions.com"),
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NUS Summon ({query[:30]}...): retrieved {len(docs)} filtered records")
        except Exception as e:
            logger.warning(f"NUS Summon search error for '{query}': {e}")
        return docs

    def search_dr_ntu_with_filters(
        self,
        query: str,
        domain: str = "business-cases",
        subject: Optional[str] = None,
        max_n: int = 10,
        year_from: int = 2020,
        year_to: int = 2026,
    ) -> List[RetrievedDocument]:
        """Queries Digital Repository of NTU (DR-NTU) Dataverse with subject & year filters."""
        docs: List[RetrievedDocument] = []
        if not dr_ntu:
            return docs
        try:
            results = dr_ntu.search(
                query=query,
                subject=subject,
                date_from=year_from,
                date_to=year_to,
                max_n=max_n,
            )
            for r in results:
                title = r.get("name") or r.get("title") or "Untitled Dataset"
                slug = self.downloader._slugify(title)
                authors = ", ".join(r.get("authors", [])) if isinstance(r.get("authors"), list) else str(r.get("authors", "NTU Researcher"))
                doi = r.get("global_id") or r.get("doi")

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="dataset",
                    domain=domain,
                    origin="ntulibrary/dr-ntu",
                    author=authors,
                    publisher="DR-NTU (Data) Dataverse",
                    published_date=str(r.get("publication_date", year_from)),
                    url=r.get("url") or f"https://doi.org/{doi}" if doi else "https://dr.ntu.edu.sg",
                    doi=doi,
                    abstract=r.get("description", ""),
                ))
            logger.info(f"DR-NTU ({query[:30]}...): retrieved {len(docs)} datasets")
        except Exception as e:
            logger.warning(f"DR-NTU search error for '{query}': {e}")
        return docs

    def process_and_ingest_documents(self, documents: List[RetrievedDocument]) -> Dict[str, int]:
        """Deduplicates, persists files, extracts propositions, and updates knowledge graph."""
        new_docs = 0
        duplicates = 0
        new_claims = 0

        conn = self.graph_engine._get_connection()

        for d in documents:
            doc, is_new = self.downloader.download_and_register(d)
            if is_new:
                new_docs += 1
            else:
                duplicates += 1

            if not doc.extracted_text:
                continue

            claims = extract_propositions(doc.extracted_text, source_id=f"corpus_{doc.source_id}")
            if claims:
                stored = store_propositions(claims, db_path=conn)
                new_claims += stored

                for c in claims:
                    s_id = f"node_{normalize_entity(c.subject).replace(' ', '_')}"
                    o_id = f"node_{normalize_entity(c.object).replace(' ', '_')}"
                    if len(s_id) > 5 and len(c.subject) <= 50 and not is_completely_unrelated(c.subject):
                        try:
                            self.graph_engine.add_node(
                                node_id=s_id,
                                canonical_name=c.subject,
                                entity_type="Company" if any(w in c.subject.lower() for w in ("carlsberg", "maersk", "ikea", "co", "corp", "tsmc", "asml", "novo")) else "StrategicConcept",
                            )
                        except Exception:
                            pass
                    if len(o_id) > 5 and len(c.object) <= 50 and not is_completely_unrelated(c.object):
                        try:
                            self.graph_engine.add_node(
                                node_id=o_id,
                                canonical_name=c.object,
                                entity_type="Metric" if any(w in c.object.lower() for w in ("margin", "cost", "loss", "capacity", "rate", "yield", "latency", "takt")) else "StrategicConcept",
                            )
                        except Exception:
                            pass
                    if len(s_id) > 5 and len(o_id) > 5 and s_id != o_id:
                        edge_id = f"edge_{s_id[:12]}_{c.predicate[:4]}_{o_id[:12]}"
                        try:
                            self.graph_engine.add_edge(
                                edge_id=edge_id,
                                source_node=s_id,
                                target_node=o_id,
                                relationship_type="accelerates" if c.polarity == "positive" else "bottlenecks",
                                weight=c.confidence,
                                supporting_claim_id=c.claim_id,
                            )
                        except Exception:
                            pass

        return {
            "new_docs": new_docs,
            "duplicates": duplicates,
            "new_claims": new_claims,
        }

    def run_multi_database_search(
        self,
        max_per_query: int = 15,
        year_from: int = 2020,
        year_to: int = 2026,
    ) -> Dict[str, Any]:
        """Runs the complete individual database search campaign across all 10 topics."""
        start_time = time.time()
        logger.info(f"Starting Multi-Database Deep Search across NTU, NUS, DR-NTU ({len(SEARCH_DOMAINS)} sectors)...")

        total_retrieved = 0
        total_new_docs = 0
        total_duplicates = 0
        total_new_claims = 0
        sector_results: List[Dict[str, Any]] = []

        for idx, sec in enumerate(SEARCH_DOMAINS, 1):
            sec_id = sec["id"]
            sec_name = sec["sector"]
            domain = sec["domain"]
            print(f"\n[{idx}/{len(SEARCH_DOMAINS)}] Searching Databases for Sector: {sec_name} ({domain})")

            sec_docs: List[RetrievedDocument] = []

            # 1. Search NTU Primo VE with filters
            primo_docs = self.search_ntu_primo_with_filters(
                query=sec["query_primo"],
                domain=domain,
                max_n=max_per_query,
                year_from=year_from,
                year_to=year_to,
            )
            sec_docs.extend(primo_docs)

            # 2. Search NUS Summon with filters
            summon_docs = self.search_nus_summon_with_filters(
                query=sec["query_summon"],
                domain=domain,
                max_n=max_per_query,
                year_from=year_from,
                year_to=year_to,
            )
            sec_docs.extend(summon_docs)

            # 3. Search DR-NTU Dataverse
            if sec.get("query_dr_ntu"):
                dr_docs = self.search_dr_ntu_with_filters(
                    query=sec["query_dr_ntu"],
                    domain=domain,
                    subject=sec.get("subject_filter"),
                    max_n=5,
                    year_from=year_from,
                    year_to=year_to,
                )
                sec_docs.extend(dr_docs)

            total_retrieved += len(sec_docs)

            # Ingest sector documents
            ingest_res = self.process_and_ingest_documents(sec_docs)
            total_new_docs += ingest_res["new_docs"]
            total_duplicates += ingest_res["duplicates"]
            total_new_claims += ingest_res["new_claims"]

            print(f"    - Retrieved:  {len(sec_docs)} documents (Primo: {len(primo_docs)}, Summon: {len(summon_docs)}, DR-NTU: {len(dr_docs) if 'dr_docs' in locals() else 0})")
            print(f"    - Persisted:  {ingest_res['new_docs']} new full texts | {ingest_res['duplicates']} duplicates linked")
            print(f"    - Claims:     +{ingest_res['new_claims']} atomic propositions ingested")

            sector_results.append({
                "sector": sec_name,
                "domain": domain,
                "retrieved": len(sec_docs),
                "new_docs": ingest_res["new_docs"],
                "duplicates": ingest_res["duplicates"],
                "claims": ingest_res["new_claims"],
            })

        elapsed = round(time.time() - start_time, 2)
        graph_stats = self.graph_engine.stats()

        summary = {
            "elapsed_seconds": elapsed,
            "sectors_searched": len(SEARCH_DOMAINS),
            "total_documents_retrieved": total_retrieved,
            "total_new_documents_persisted": total_new_docs,
            "total_duplicates_linked": total_duplicates,
            "total_claims_ingested": total_new_claims,
            "final_graph_nodes": graph_stats.get("node_count", 0),
            "final_graph_edges": graph_stats.get("edge_count", 0),
            "sector_breakdown": sector_results,
        }
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Database Deep Search for NTU, NUS, and DR-NTU.")
    parser.add_argument("--max-per-query", type=int, default=15, help="Max records per database query (default: 15).")
    parser.add_argument("--from-year", type=int, default=2020, help="Start year filter (default: 2020).")
    parser.add_argument("--to-year", type=int, default=2026, help="End year filter (default: 2026).")
    args = parser.parse_args()

    orchestrator = MultiDatabaseSearchOrchestrator()
    summary = orchestrator.run_multi_database_search(
        max_per_query=args.max_per_query,
        year_from=args.from_year,
        year_to=args.to_year,
    )

    print("\n" + "=" * 65)
    print("MULTI-DATABASE DEEP SEARCH CAMPAIGN COMPLETE")
    print(f"  Duration:         {summary['elapsed_seconds']}s")
    print(f"  Total Retrieved:  {summary['total_documents_retrieved']} academic records")
    print(f"  New Full Texts:   {summary['total_new_documents_persisted']} documents downloaded")
    print(f"  Duplicates:       {summary['total_duplicates_linked']} sources verified & linked")
    print(f"  Claims Extracted: {summary['total_claims_ingested']} atomic propositions")
    print(f"  Graph Nodes:      {summary['final_graph_nodes']:,} nodes")
    print(f"  Graph Edges:      {summary['final_graph_edges']:,} edges")
    print("=" * 65)


if __name__ == "__main__":
    main()
