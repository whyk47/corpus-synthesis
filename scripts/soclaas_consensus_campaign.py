#!/usr/bin/env python3
"""Autonomous Consensus Empirical Literature Harvester.

Queries the Consensus MCP API (400M+ peer-reviewed papers via Semantic Scholar,
OpenAlex, and PubMed) across all 136 targets in `casing_master_queries.json`.
Reads the API key from the CONSENSUS_API_KEY environment variable.
Deduplicates against `corpus/corpus.db`, stores markdown containers in `corpus/downloads/`,
extracts atomic propositions (Dense X Retrieval), and populates `corpus_synthesis.db`.
"""

import json
import logging
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from corpus_synthesis import config

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = config.HOME

from corpus_synthesis.frontier_expander import CorpusDownloader, is_completely_unrelated
from corpus_synthesis.propositionizer import extract_propositions, store_propositions, normalize_entity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / "consensus_campaign.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("consensus_campaign")

CORPUS_DB = config.CORPUS_DB
SYNTHESIS_DB = config.DB_PATH
DOWNLOADS_DIR = config.DOWNLOADS_DIR
MANIFEST_FILE = HERE / "casing_master_queries.json"


class ConsensusHarvester:
    """Orchestrates Consensus empirical study harvesting across targets."""

    def __init__(self):
        self.downloader = CorpusDownloader(corpus_db_path=CORPUS_DB, downloads_dir=DOWNLOADS_DIR)

    def run_target(self, target: Dict[str, Any], limit: int = 2) -> Dict[str, int]:
        company = target.get("company", "")
        industry = target.get("industry", "")
        q_raw = target.get("summon_query") or target.get("primo_query") or f"{company} {industry}"
        clean_q = " ".join([w for w in q_raw.split() if len(w) > 2][:4])

        results_stats = {"new_docs": 0, "claims": 0, "nodes": 0, "edges": 0}

        # 1. Query Consensus via MCP API
        docs = self.downloader.search_consensus(clean_q, domain=target.get("domain", "business-cases"), limit=limit)
        time.sleep(1.0)  # Rate pacing

        if not docs:
            return results_stats

        # 2. Persist & deduplicate against corpus.db
        persisted_docs = []
        for d in docs:
            doc, is_new = self.downloader.download_and_register(d)
            if is_new:
                results_stats["new_docs"] += 1
            persisted_docs.append(doc)

        # 3. Extract atomic claims & populate knowledge graph
        conn = sqlite3.connect(str(SYNTHESIS_DB), timeout=30.0)
        cur = conn.cursor()

        for d in persisted_docs:
            if not d.extracted_text:
                continue

            claims = extract_propositions(d.extracted_text, source_id=f"corpus_{d.source_id}")
            if not claims:
                continue

            stored = store_propositions(claims, db_path=conn)
            results_stats["claims"] += stored

            now_iso = datetime.now(timezone.utc).isoformat()
            for c in claims:
                subj = normalize_entity(c.subject)
                obj = normalize_entity(c.object)

                if len(subj) >= 3 and len(subj) <= 60 and not is_completely_unrelated(subj):
                    s_id = f"node_{subj.replace(' ', '_')}"
                    cur.execute("""
                    INSERT OR IGNORE INTO kg_nodes (node_id, canonical_name, entity_type, description, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """, (s_id, c.subject, "StrategicConcept", "", "{}", now_iso))
                    results_stats["nodes"] += 1

                if len(obj) >= 3 and len(obj) <= 60 and not is_completely_unrelated(obj):
                    o_id = f"node_{obj.replace(' ', '_')}"
                    cur.execute("""
                    INSERT OR IGNORE INTO kg_nodes (node_id, canonical_name, entity_type, description, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """, (o_id, c.object, "StrategicConcept", "", "{}", now_iso))
                    results_stats["nodes"] += 1

                if len(subj) >= 3 and len(obj) >= 3 and not is_completely_unrelated(subj) and not is_completely_unrelated(obj):
                    s_id = f"node_{subj.replace(' ', '_')}"
                    o_id = f"node_{obj.replace(' ', '_')}"
                    edge_id = f"edge_{s_id}_{c.predicate.lower().replace(' ', '_')}_{o_id}"[:100]
                    cur.execute("""
                    INSERT OR IGNORE INTO kg_edges (edge_id, source_node, target_node, relationship_type, weight, supporting_claim_id, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, 1.0, ?, '{}', ?);
                    """, (edge_id, s_id, o_id, c.predicate.upper(), c.claim_id, now_iso))
                    results_stats["edges"] += 1

        conn.commit()
        conn.close()

        return results_stats


def main():
    if not MANIFEST_FILE.exists():
        logger.error(f"Manifest file not found: {MANIFEST_FILE}")
        return

    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        targets = json.load(f)

    logger.info(f"Loaded {len(targets)} targets for Consensus empirical harvest.")
    harvester = ConsensusHarvester()

    total_new = 0
    total_claims = 0

    for idx, target in enumerate(targets, 1):
        target_name = target.get("case_id") or target.get("company") or f"target_{idx}"
        try:
            stats = harvester.run_target(target, limit=2)
            total_new += stats["new_docs"]
            total_claims += stats["claims"]
            logger.info(
                f"[{idx}/{len(targets)}] {target_name}: +{stats['new_docs']} consensus docs, "
                f"+{stats['claims']} claims, +{stats['nodes']} nodes, +{stats['edges']} edges"
            )
        except Exception as e:
            logger.error(f"Error on target {idx} ({target_name}): {e}")

    logger.info("=" * 60)
    logger.info("CONSENSUS EMPIRICAL RESEARCH SWEEP COMPLETED")
    logger.info(f"Total New Consensus Documents: {total_new}")
    logger.info(f"Total Claims Extracted:        {total_claims}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
