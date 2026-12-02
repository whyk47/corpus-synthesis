#!/usr/bin/env python3
"""SoCLaaS Parallel Empirical Campaign for Corporate Functional Taxonomy.

Dispatches non-browser empirical literature queries (Consensus, arXiv, OpenAlex)
across the 10 core corporate functional disciplines:
1. Sales & Commercial Operations
2. Marketing, Brand & Growth
3. Human Resources & Talent Management
4. Corporate Strategy & M&A
5. Finance, FP&A & Treasury
6. Supply Chain & Procurement
7. Enterprise IT & Cybersecurity
8. R&D & Product Management
9. Customer Success & Customer Experience (CX)
10. Legal, Governance, Risk & Compliance (GRC)

Runs concurrently via SoCLaaS parallel subagents.
Deduplicates against `corpus/corpus.db`, extracts atomic claims, and updates `corpus_synthesis.db`.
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
logger = logging.getLogger("soclaas_functional")

def main():
    manifest_path = HERE / "casing_master_queries.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Filter strictly for Corporate Functional Taxonomy
    functional_cases = [d for d in data if d.get("competition") == "Corporate Functional Taxonomy"]
    print(f"Loaded {len(functional_cases)} corporate functional sectors.")

    queries = []
    for c in functional_cases:
        company = c.get("company", "")
        clean_q = c.get("summon_query") or company

        # Channel 1: NTU Primo VE
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="ntu_library",
            domain="methods",
            rationale=f"NTU OneSearch licensed journal literature for {company}",
            target_entity=company,
            iteration=1,
        ))

        # Channel 2: NUS Libraries Summon
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="nus_library",
            domain="methods",
            rationale=f"NUS Summon licensed journal literature for {company}",
            target_entity=company,
            iteration=1,
        ))

        # Channel 3: Consensus
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="consensus",
            domain="methods",
            rationale=f"Empirical effect sizes and functional management literature for {company}",
            target_entity=company,
            iteration=1,
        ))

        # Channel 4: Verified Web
        queries.append(SearchQuery(
            query_text=clean_q,
            channel="verified_web",
            domain="methods",
            rationale=f"Empirical benchmarks and peer-reviewed studies for {company}",
            target_entity=company,
            iteration=1,
        ))

    logger.info(f"Dispatching {len(queries)} SoCLaaS functional research tasks...")
    expander = ActiveFrontierExpander()
    tasks, summary = dispatch_parallel_soclaas_research(queries, expander=expander, max_workers=4)

    print("\n" + "=" * 60)
    print("SOCLAAS FUNCTIONAL EMPIRICAL HARVEST COMPLETED")
    print(f"  Tasks Dispatched:   {summary['tasks_dispatched']}")
    print(f"  Tasks Completed:    {summary['tasks_completed']}")
    print(f"  New Documents:      {summary['total_new_docs']}")
    print(f"  Duplicates Skipped: {summary['total_duplicates_skipped']}")
    print(f"  Claims Extracted:   {summary['total_claims_extracted']}")
    print("=" * 60)

if __name__ == "__main__":
    main()
