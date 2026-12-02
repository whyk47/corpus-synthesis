#!/usr/bin/env python3
"""SoCLaaS Parallel Empirical Campaign for Consensus & Verified Web.

Dispatches non-browser queries (Consensus, arXiv, OpenAlex) in parallel across
SoCLaaS workers/subagents without interfering with active Chrome CDP instances.
Deduplicates against `corpus/corpus.db`, extracts atomic propositions,
and updates `corpus_synthesis.db`.
"""

import json
import logging
from pathlib import Path
import sys

from corpus_synthesis import config

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = config.HOME

from corpus_synthesis.frontier_expander import ActiveFrontierExpander, SearchQuery
from corpus_synthesis.soclaas_researcher import dispatch_parallel_soclaas_research

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("soclaas_campaign")

def main():
    manifest_path = HERE / "casing_master_queries.json"
    if not manifest_path.exists():
        print("Manifest not found")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    # Build queries for Consensus and Verified Web across case competition and industry targets
    queries = []
    for c in cases[:30]:  # Top 30 strategic sectors
        company = c.get("company", "")
        industry = c.get("industry", "")
        q_text = c.get("summon_query") or c.get("primo_query") or f"{company} {industry}"
        clean_q = " ".join(q_text.split()[:4])

        # Channel 1: Consensus empirical studies
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="consensus",
            domain=c.get("domain", "business-cases"),
            rationale=f"Empirical effect sizes and meta-analyses for {company}",
            target_entity=company,
            iteration=1,
        ))

        # Channel 2: Verified Web (arXiv / OpenAlex)
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="verified_web",
            domain=c.get("domain", "business-cases"),
            rationale=f"Peer-reviewed preprints and technical architectures for {company}",
            target_entity=company,
            iteration=1,
        ))

    logger.info(f"Generated {len(queries)} SoCLaaS empirical research tasks.")
    expander = ActiveFrontierExpander()
    tasks, summary = dispatch_parallel_soclaas_research(queries, expander=expander, max_workers=4)

    print("\n" + "=" * 60)
    print("SOCLAAS EMPIRICAL RESEARCH COMPLETED")
    print(f"  Tasks Dispatched:   {summary['tasks_dispatched']}")
    print(f"  Tasks Completed:    {summary['tasks_completed']}")
    print(f"  New Documents:      {summary['total_new_docs']}")
    print(f"  Duplicates Skipped: {summary['total_duplicates_skipped']}")
    print(f"  Claims Extracted:   {summary['total_claims_extracted']}")
    print("=" * 60)

if __name__ == "__main__":
    main()
