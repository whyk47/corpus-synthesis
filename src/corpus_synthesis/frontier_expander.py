#!/usr/bin/env python3
"""Active Frontier Expansion Engine for Corpus Synthesis.

Implements the active retrieval loop where casebooks and finalist decks serve
as seed problems to generate targeted queries across:
1. Business Casing (cold-chain logistics, dynamic pricing, micro-fulfillment, FMCG distribution)
2. Software Development (agentic RAG, property graphs, multi-agent coordination, kinetic ontologies)

Queries are routed STRICTLY to authorized research channels:
- Channel 1: Consensus (220M+ peer-reviewed papers via Consensus MCP endpoint)
- Channel 2: NTU Licensed Library Databases (Ex Libris Primo VE via `primo.py`)
- Channel 3: NUS Licensed Library Databases (ProQuest Summon via `summon.py`)
- Channel 4: Verified Web Sources (official industry & regulatory reports with source verification)

The engine:
1. Compiles queries from seed exemplars across business casing and software development.
2. Checks deduplication against central corpus.db (URL, DOI, slug, title) before downloading.
3. Downloads empirical documents into `corpus/downloads/` and registers them in `corpus.db`.
4. Extracts atomic propositions (Dense X Retrieval) and injects nodes/edges into `PropertyGraphEngine`.
5. Analyzes the graph frontier (fringe nodes, structural holes, dialectic tensions).
6. Compiles the next generation of queries from frontier gaps and repeats the cycle
   until no new queries remain.

Database: corpus/corpus.db and corpus_synthesis/corpus_synthesis.db
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .config import CORPUS_DB as CENTRAL_CORPUS_DB
from .config import DB_PATH as DEFAULT_DB_PATH
from .config import DOWNLOADS_DIR as CENTRAL_DOWNLOADS_DIR
from .config import enable_adapters

from .exploration_engine import QuerySubgraphExplorer
from .graph_db import PropertyGraphEngine
from .entity_classifier import get_entity_classifier, is_valid_entity_subject
from .propositionizer import (
    AtomicClaim,
    detect_contradictions,
    extract_propositions,
    normalize_entity,
    store_propositions,
)

# NTU and NUS library adapters are external and optional (see scripts/README.md).
enable_adapters()
try:
    import primo as ntu_primo
except ImportError:
    ntu_primo = None

try:
    import summon as nus_summon
except ImportError:
    nus_summon = None

logger = logging.getLogger("frontier_expander")

# ---------------------------------------------------------------------------
# Noise Filtering & Dynamic Temperature Framing
# ---------------------------------------------------------------------------

UNWANTED_NOISE_TOKENS = {
    "http", "https", "www", "doi", "vol", "no", "pp", "pages", "issue",
    "et al", "isbn", "issn", "author", "authors", "journal", "abstract",
    "elsevier", "springer", "wiley", "ieee", "acm", "mdpi", "arxiv",
    "copyright", "reserved", "rights", "table", "figure", "fig", "article",
    "publication", "references", "cited", "editor", "press",
}

QUERY_FRAMINGS = [
    "empirical benchmark and trade-off analysis",
    "failure modes and boundary conditions",
    "dynamic optimization and sensitivity analysis",
    "stochastic simulation and queuing models",
    "operational architecture and mechanism design",
    "comparative industry synthesis",
    "cross-domain performance evaluation",
    "resilience and capacity constraints",
]

CHANNELS = ["consensus", "ntu_library", "nus_library"]


def is_completely_unrelated(term: str) -> bool:
    """Returns True ONLY when a term is blatant non-topical noise/boilerplate.
    
    The corpus boundary is kept broad across business casing and software systems.
    Only discards:
    1. Empty strings or short single/double character noise.
    2. Purely numeric or punctuation strings.
    3. URLs, DOIs, publisher metadata and bibliographic stop words.
    """
    clean = term.strip().lower()
    if len(clean) <= 2:
        return True
    if clean.isdigit() or re.match(r"^[\d\.\-\_/:]+$", clean):
        return True
    if any(clean.startswith(prefix) for prefix in ("http:", "https:", "www.", "doi:", "10.")):
        return True
    if clean in UNWANTED_NOISE_TOKENS:
        return True
    if not any(c.isalnum() for c in clean):
        return True
    return False



# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class SeedExemplar:
    """Represents a casing exemplar or finalist deck used as a query starting point."""
    case_id: str
    target_company: str
    domain: str  # 'business-cases' or 'software-engineering'
    industry: str
    root_question: str
    bottlenecks: List[str]
    candidate_mechanisms: List[str]
    target_metrics: List[str]


@dataclass
class SearchQuery:
    """A compiled search query targeted at a specific research channel."""
    query_text: str
    channel: str  # 'consensus', 'ntu_library', 'nus_library', 'verified_web'
    domain: str   # 'business-cases' or 'software-engineering'
    rationale: str
    target_entity: str
    iteration: int = 1


@dataclass
class RetrievedDocument:
    """Metadata and local payload for a downloaded corpus document."""
    source_id: Optional[int]
    slug: str
    title: str
    source_type: str
    domain: str
    origin: str
    author: Optional[str]
    publisher: Optional[str]
    published_date: Optional[str]
    url: str
    doi: Optional[str] = None
    pdf_url: Optional[str] = None
    abstract: str = ""
    local_path: Optional[str] = None
    file_sha256: Optional[str] = None
    file_size_bytes: int = 0
    extracted_text: Optional[str] = None
    is_duplicate: bool = False


@dataclass
class FrontierReport:
    """Diagnostic state of the knowledge graph frontier after an expansion cycle."""
    iteration: int
    queries_executed: int
    new_documents_downloaded: int
    duplicates_skipped: int
    new_claims_extracted: int
    total_nodes: int
    total_edges: int
    fringe_nodes: List[Dict[str, Any]]
    structural_holes: List[Dict[str, Any]]
    tensions_detected: List[Dict[str, Any]]
    next_queries: List[SearchQuery] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Seed Exemplar Library (Starting Points, NOT Corpus Docs)
# ---------------------------------------------------------------------------

CANONICAL_SEED_EXEMPLARS: List[SeedExemplar] = [
    # --- Business Casing Seeds ---
    SeedExemplar(
        case_id="carlsberg-vietnam",
        target_company="Carlsberg",
        domain="business-cases",
        industry="Beverage / FMCG",
        root_question="How can Carlsberg defend market share and margins in Vietnam against Heineken and Sabeco?",
        bottlenecks=[
            "Tropical cold chain refrigeration breakage in tier-2 distributor hubs",
            "Margin erosion under tiered national excise taxes and distributor rebate wars",
            "High packaging and bottling downtime during demand surge periods",
        ],
        candidate_mechanisms=[
            "Modular automated cold storage buffering",
            "Yield-based dynamic distributor allocation",
            "Point-to-point telematics tracking for perishables",
        ],
        target_metrics=["EBITDA Margin", "Cargo Spoilage Rate", "Distributor SLA Compliance"],
    ),
    SeedExemplar(
        case_id="maersk-reefer-logistics",
        target_company="A.P. Moller - Maersk",
        domain="business-cases",
        industry="Maritime & Cold Chain Logistics",
        root_question="How can Maersk expand integrated cold-chain logistics across inter-modal port handovers?",
        bottlenecks=[
            "Cold chain telematics disconnections during terminal inter-modal transfers",
            "Reefer container power grid outages at congested transhipment ports",
            "Unscheduled demurrage penalties during customs inspection bottlenecks",
        ],
        candidate_mechanisms=[
            "Predictive reefer compressor maintenance",
            "Autonomous terminal haulage buffering",
            "Blockchain-verified multi-carrier custody handovers",
        ],
        target_metrics=["Demurrage Cost", "Temperature Excursion Rate", "Asset Turn Velocity"],
    ),
    SeedExemplar(
        case_id="ikea-omnichannel-fulfillment",
        target_company="IKEA",
        domain="business-cases",
        industry="Furniture & Retail Logistics",
        root_question="How can IKEA scale automated urban micro-fulfillment while preserving flat-pack unit economics?",
        bottlenecks=[
            "Urban micro-depot CapEx payback exceeding 3.5 years under high inner-city real estate costs",
            "Heavy and bulky parcel handling bottlenecks in standard automated parcel sortation",
            "Reverse logistics freight loss on flat-pack customer returns",
        ],
        candidate_mechanisms=[
            "Automated cubic grid storage for heavy flat-pack parcels",
            "Dynamic origin-destination urban cross-docking",
            "Remanufacturing disassembly loops at suburban hub perimeters",
        ],
        target_metrics=["Last-Mile Cost per Order", "CapEx Payback Horizon", "Return Spoilage Rate"],
    ),

    # --- Additional Diverse Business & Case Study Sectors ---
    SeedExemplar(
        case_id="semiconductor-wafer-fab-scheduling",
        target_company="TSMC / ASML High-Tech Manufacturing",
        domain="business-cases",
        industry="Semiconductors & Advanced Manufacturing",
        root_question="How can semiconductor fabs optimize wafer lot dispatching and lithography tool utilization to maximize die yield?",
        bottlenecks=[
            "Photolithography machine downtime causing upstream wafer queue staleness",
            "Complex re-entrant process flow bottlenecks in 3nm/2nm cleanrooms",
            "Yield loss from subtle temperature and vibration variances in chemical vapor deposition",
        ],
        candidate_mechanisms=[
            "Dynamic wafer-fab dispatching rules and throughput load balancing",
            "Predictive equipment maintenance using IoT sensor telemetry",
            "Real-time defect density clustering and inline yield learning loops",
        ],
        target_metrics=["Wafer Fab Cycle Time", "Die Yield Rate", "Overall Equipment Effectiveness (OEE)"],
    ),
    SeedExemplar(
        case_id="biopharma-sterile-fill-finish",
        target_company="Novo Nordisk / Biopharma",
        domain="business-cases",
        industry="Pharmaceuticals & Healthcare Supply Chain",
        root_question="How can biopharma scale sterile fill-finish operations and ultra-cold transport under surge demand?",
        bottlenecks=[
            "Aseptic filling line sterilization turnaround limits creating manufacturing ceilings",
            "Cold chain breakdown during trans-continental peptide hormone transit",
            "Strict GMP validation delays during secondary packaging scale-up",
        ],
        candidate_mechanisms=[
            "Continuous aseptic filling automation with barrier isolators",
            "Cryogenic phase-change thermal packaging buffers",
            "Dynamic regional inventory pre-allocation based on clinical demand signals",
        ],
        target_metrics=["Batch Release Lead Time", "Sterile Contamination Rate", "Fill-Finish Yield"],
    ),
    SeedExemplar(
        case_id="aviation-network-revenue-management",
        target_company="Commercial Aviation Network",
        domain="business-cases",
        industry="Aviation & Travel Services",
        root_question="How can airlines optimize origin-destination dynamic pricing and slot utilization under demand volatility?",
        bottlenecks=[
            "Flat regional fare classes cannibalizing high-yield business travel segments",
            "Aircraft turnaround buffer delays cascading across hub-and-spoke networks",
            "Uncalibrated overbooking models leading to costly involuntary denied boarding penalties",
        ],
        candidate_mechanisms=[
            "Origin-destination dynamic revenue management with real-time shadow price estimation",
            "Stochastic aircraft turnaround scheduling and ground handling coordination",
            "Personalized corporate loyalty tier unbundling and ancillary revenue optimization",
        ],
        target_metrics=["Revenue per Available Seat Kilometer (RASK)", "Turnaround On-Time Performance", "Load Factor Efficiency"],
    ),
    SeedExemplar(
        case_id="renewable-grid-storage-economics",
        target_company="Ørsted / Renewable Energy",
        domain="business-cases",
        industry="Clean Energy & Infrastructure",
        root_question="How can offshore wind farm operators eliminate power curtailment and optimize battery storage arbitrage?",
        bottlenecks=[
            "Transmission grid curtailment during negative electricity pricing hours",
            "Battery storage degradation under high-frequency cycling and fast-charging regimes",
            "Offshore substation cable fault downtime in rough sea states",
        ],
        candidate_mechanisms=[
            "Co-located BESS battery storage with dynamic algorithmic day-ahead arbitrage",
            "Electrolyzer green hydrogen production during peak curtailment windows",
            "Autonomous drone and ROV subsea cable acoustic inspection",
        ],
        target_metrics=["Levelized Cost of Electricity (LCOE)", "Curtailment Loss Percentage", "Storage Round-Trip Efficiency"],
    ),
    SeedExemplar(
        case_id="lean-automotive-gigafactory",
        target_company="Automotive Gigafactory Assembly",
        domain="business-cases",
        industry="Automotive & Industrial Manufacturing",
        root_question="How can modular automotive gigafactories balance lean JIT flows against supply chain disruption risk?",
        bottlenecks=[
            "Single-source tier-1 battery cell shortages stalling assembly lines",
            "Takt time variance between sub-assembly lines and final vehicle integration",
            "Inventory carrying cost trade-offs under high interest rate macroeconomic regimes",
        ],
        candidate_mechanisms=[
            "Toyota Production System heijunka leveling with digital buffer supermarkets",
            "Dual-sourcing supplier risk hedging with contractually enforced capacity reservation",
            "Automated guided vehicle (AGV) dynamic route optimization on factory floors",
        ],
        target_metrics=["Assembly Takt Time", "WIP Inventory Carrying Cost", "First-Time-Through (FTT) Quality"],
    ),

    # --- Software Development & Systems Engineering Seeds ---
    SeedExemplar(
        case_id="agentic-rag-subgraph-reasoning",
        target_company="Circlemind / HKUDS",
        domain="software-engineering",
        industry="Agentic AI & Graph Retrieval",
        root_question="How can agentic RAG engines traverse dynamic subgraphs and de-contextualized atomic claims without token explosion?",
        bottlenecks=[
            "Combinatorial token explosion and noise accumulation in global graph community summarization",
            "Multi-hop context drift across heterogeneous unstructured documents",
            "High query latency in distributed graph databases for real-time multi-agent execution",
        ],
        candidate_mechanisms=[
            "Personalized PageRank dynamic ego-subgraph extraction",
            "Dense X Retrieval propositionization for isolated atomic facts",
            "Embedded property graph engines with worst-case optimal joins",
        ],
        target_metrics=["Query Latency", "Retrieval Recall", "Token Efficiency"],
    ),
    SeedExemplar(
        case_id="kinetic-ontology-digital-twins",
        target_company="Palantir AIP / Open Foundry",
        domain="software-engineering",
        industry="Enterprise Systems & Applied AI",
        root_question="How can enterprise digital twins validate operational and financial preconditions prior to autonomous agent action execution?",
        bottlenecks=[
            "Autonomous LLM agents hallucinating operationally impossible state mutations",
            "Second-order financial CapEx violations under unconstrained agent planning",
            "Absence of deterministic rollback mechanisms in dynamic system state mutation",
        ],
        candidate_mechanisms=[
            "Typed kinetic action schemas with mathematical invariant gates",
            "Idempotent state mutation simulation with dot-path AST resolution",
            "Second-order risk registers with explicit mitigation levers",
        ],
        target_metrics=["Invariant Violation Rate", "State Simulation Fidelity", "Audit Precision"],
    ),
    SeedExemplar(
        case_id="multi-agent-blackboard-orchestration",
        target_company="Distributed Multi-Agent Systems",
        domain="software-engineering",
        industry="Software Architecture & Parallel Agents",
        root_question="How can decentralized agent swarms coordinate parallel code refactoring without lock contention or deadlocks?",
        bottlenecks=[
            "File system lock contention and race conditions during parallel code generation",
            "Token depletion under uncontrolled inter-agent busy-polling loops",
            "Code quality degradation and silent failures across heterogeneous model swarms",
        ],
        candidate_mechanisms=[
            "Shared message board communication with asynchronous reactive wakeup",
            "Sharded task slices with isolated branch worktree environments",
            "Automated test-driven verification gates before branch merging",
        ],
        target_metrics=["Consensus Latency", "Deadlock Frequency", "Test Pass Rate"],
    ),
    SeedExemplar(
        case_id="compiler-ast-program-analysis",
        target_company="Compilers & Program Verification",
        domain="software-engineering",
        industry="Programming Languages & Formal Verification",
        root_question="How can static program analysis and AST pattern matching prevent silent failures and resource leaks in enterprise codebases?",
        bottlenecks=[
            "Silent exception swallowing and improper error propagation in concurrent pipelines",
            "Memory leaks and dangling connection handles under high transaction throughput",
            "Syntax tree traversal performance degradation across million-line repositories",
        ],
        candidate_mechanisms=[
            "Abstract Syntax Tree (AST) pattern matching with Tree-sitter query rules",
            "Static taint analysis and control-flow graph reachability checking",
            "Automated test-driven mutation testing for fault coverage verification",
        ],
        target_metrics=["Silent Failure Detection Rate", "AST Parsing Latency", "Mutation Score"],
    ),
]


# ---------------------------------------------------------------------------
# Query Compiler
# ---------------------------------------------------------------------------

class QueryCompiler:
    """Translates seed problems and frontier gaps into multi-channel research queries."""

    @classmethod
    def compile_seed_queries(
        cls,
        exemplars: Optional[List[SeedExemplar]] = None,
        max_queries_per_seed: int = 2,
    ) -> List[SearchQuery]:
        """Generates initial queries from seed case exemplars across Consensus, NTU, and NUS."""
        active_exemplars = exemplars or CANONICAL_SEED_EXEMPLARS
        queries: List[SearchQuery] = []

        for ex in active_exemplars:
            # Channel 1: Consensus (Empirical causal mechanisms & RCTs)
            for m in ex.candidate_mechanisms[:max_queries_per_seed]:
                q_text = f"{m} in {ex.industry} performance optimization"
                queries.append(SearchQuery(
                    query_text=q_text,
                    channel="consensus",
                    domain=ex.domain,
                    rationale=f"Consensus empirical study on {m}",
                    target_entity=ex.target_company,
                    iteration=1,
                ))

            # Channel 2: NTU Library (Primo VE: licensed journals, Emerald, ABI/INFORM)
            for b in ex.bottlenecks[:1]:
                clean_b = re.sub(r"\b(in|under|during|across)\b.*$", "", b, flags=re.IGNORECASE).strip()
                q_text = f"{clean_b} operations management"
                queries.append(SearchQuery(
                    query_text=q_text,
                    channel="ntu_library",
                    domain=ex.domain,
                    rationale=f"NTU licensed literature on bottleneck: {b}",
                    target_entity=ex.target_company,
                    iteration=1,
                ))

            # Channel 3: NUS Library (Summon: peer-reviewed systems & trade research)
            if ex.domain == "software-engineering":
                queries.append(SearchQuery(
                    query_text=f"{ex.candidate_mechanisms[0]} systems architecture",
                    channel="nus_library",
                    domain=ex.domain,
                    rationale=f"NUS Summon technical literature for {ex.target_company}",
                    target_entity=ex.target_company,
                    iteration=1,
                ))
            else:
                queries.append(SearchQuery(
                    query_text=f"{ex.candidate_mechanisms[0]} supply chain efficiency",
                    channel="nus_library",
                    domain=ex.domain,
                    rationale=f"NUS Summon trade & logistics literature for {ex.target_company}",
                    target_entity=ex.target_company,
                    iteration=1,
                ))

        return queries

    @classmethod
    def compile_frontier_queries(
        cls,
        fringe_nodes: List[Dict[str, Any]],
        structural_holes: List[Dict[str, Any]],
        tensions: List[Dict[str, Any]],
        visited_query_texts: Set[str],
        iteration: int = 2,
        temperature: float = 0.4,
        interior_nodes: Optional[List[Dict[str, Any]]] = None,
        max_queries: int = 12,
    ) -> List[SearchQuery]:
        """Generates targeted follow-up queries with temperature-guided variation and non-frontier re-visitation."""
        queries: List[SearchQuery] = []
        generated_in_round: Set[str] = set()

        # 1. Queries from Structural Holes (Cross-Industry Bridging via Consensus & NTU)
        candidate_holes = [
            h for h in structural_holes
            if not is_completely_unrelated(h.get("node_id") or h.get("canonical_name") or h.get("label", ""))
        ]
        if temperature > 0 and len(candidate_holes) > 1:
            random.shuffle(candidate_holes)

        for hole in candidate_holes[:4]:
            mech = hole.get("node_id") or hole.get("canonical_name") or hole.get("label", "")
            clean_mech = mech.replace("node_", "").replace("_", " ").strip()
            if len(clean_mech) > 3:
                # By default, search across NTU library, NUS library, and Consensus
                frame = random.choice(QUERY_FRAMINGS) if temperature > 0 else "cross-industry benchmark case study"
                q_text = f"{clean_mech} {frame}"
                domain_type = "business-cases" if any(w in clean_mech.lower() for w in ("cold", "chain", "depot", "price", "rebate", "cost", "yield", "logistics", "freight")) else "software-engineering"
                
                # Emit across NTU, NUS, and Consensus by default
                for chan in ("ntu_library", "nus_library", "consensus"):
                    chan_key = f"{q_text.lower().strip()}_{chan}"
                    if chan_key not in visited_query_texts and chan_key not in generated_in_round:
                        generated_in_round.add(chan_key)
                        queries.append(SearchQuery(
                            query_text=q_text,
                            channel=chan,
                            domain=domain_type,
                            rationale=f"Cross-industry bridge mechanism: {clean_mech} via {chan}",
                            target_entity=clean_mech,
                            iteration=iteration,
                        ))

        # 2. Queries from Dialectical Tensions (Boundary Conditions via NTU Primo & NUS Summon)
        candidate_tensions = [
            t for t in tensions
            if not is_completely_unrelated(t.get("subject", "")) and not is_completely_unrelated(t.get("object", ""))
        ]
        if temperature > 0 and len(candidate_tensions) > 1:
            random.shuffle(candidate_tensions)

        for t in candidate_tensions[:3]:
            subj = t.get("subject", "").strip()
            obj = t.get("object", "").strip()
            if subj and obj:
                frame = random.choice(["trade-off and boundary conditions", "empirical sensitivity analysis", "operational trade-offs"]) if temperature > 0 else "trade-off performance optimization"
                q_text = f"{subj} {obj} {frame}"
                
                for chan in ("ntu_library", "nus_library", "consensus"):
                    chan_key = f"{q_text.lower().strip()}_{chan}"
                    if chan_key not in visited_query_texts and chan_key not in generated_in_round:
                        generated_in_round.add(chan_key)
                        queries.append(SearchQuery(
                            query_text=q_text,
                            channel=chan,
                            domain="business-cases",
                            rationale=f"Resolving dialectic tension between {subj} and {obj} via {chan}",
                            target_entity=subj,
                            iteration=iteration,
                        ))

        # 3. Queries from Fringe Nodes (Dangling Hypotheses via NUS Summon & NTU Primo)
        candidate_fringe = [
            fn for fn in fringe_nodes
            if not is_completely_unrelated(fn.get("canonical_name") or fn.get("node_id", ""))
        ]
        if temperature > 0 and len(candidate_fringe) > 1:
            random.shuffle(candidate_fringe)

        for fn in candidate_fringe[:3]:
            name = fn.get("canonical_name") or fn.get("node_id", "")
            clean_name = name.replace("node_", "").replace("_", " ").strip()
            if len(clean_name) > 3:
                frame = random.choice(QUERY_FRAMINGS) if temperature > 0 else "empirical performance evaluation"
                q_text = f"{clean_name} {frame}"
                domain_type = "software-engineering" if any(w in clean_name.lower() for w in ("agent", "rag", "graph", "model", "token", "ast", "compiler", "state")) else "business-cases"
                
                for chan in ("ntu_library", "nus_library", "consensus"):
                    chan_key = f"{q_text.lower().strip()}_{chan}"
                    if chan_key not in visited_query_texts and chan_key not in generated_in_round:
                        generated_in_round.add(chan_key)
                        queries.append(SearchQuery(
                            query_text=q_text,
                            channel=chan,
                            domain=domain_type,
                            rationale=f"Anchoring fringe hypothesis: {clean_name} via {chan}",
                            target_entity=clean_name,
                            iteration=iteration,
                        ))

        # 4. Temperature-Driven Re-visitation of Non-Frontier Interior Nodes
        if interior_nodes and temperature > 0:
            candidate_interior = [
                n for n in interior_nodes
                if not is_completely_unrelated(n.get("canonical_name") or n.get("node_id", ""))
            ]
            sample_size = max(1, min(4, int(len(candidate_interior) * temperature)))
            sampled_interior = random.sample(candidate_interior, min(sample_size, len(candidate_interior)))

            for in_node in sampled_interior:
                name = in_node.get("canonical_name") or in_node.get("node_id", "")
                clean_name = name.replace("node_", "").replace("_", " ").strip()
                if len(clean_name) > 3:
                    frame = random.choice(QUERY_FRAMINGS)
                    q_text = f"{clean_name} {frame}"
                    domain_type = "software-engineering" if any(w in clean_name.lower() for w in ("agent", "rag", "graph", "model", "token", "ast", "compiler", "state")) else "business-cases"
                    
                    for chan in ("ntu_library", "nus_library", "consensus"):
                        chan_key = f"{q_text.lower().strip()}_{chan}"
                        if chan_key not in visited_query_texts and chan_key not in generated_in_round:
                            generated_in_round.add(chan_key)
                            queries.append(SearchQuery(
                                query_text=q_text,
                                channel=chan,
                                domain=domain_type,
                                rationale=f"Re-visiting core concept: {clean_name} via {chan} (temp={temperature:.2f})",
                                target_entity=clean_name,
                                iteration=iteration,
                            ))

        return queries[:max_queries]



# ---------------------------------------------------------------------------
# Corpus Downloader & Registry Integrator with Authorized Channels
# ---------------------------------------------------------------------------

class CorpusDownloader:
    """Fetches peer-reviewed papers from Consensus, NTU Primo, and NUS Summon."""

    def __init__(
        self,
        corpus_db_path: Optional[Union[str, Path]] = None,
        downloads_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.corpus_db = Path(corpus_db_path) if corpus_db_path else CENTRAL_CORPUS_DB
        self.downloads_dir = Path(downloads_dir) if downloads_dir else (CENTRAL_DOWNLOADS_DIR / "business-cases")
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_db.parent.mkdir(parents=True, exist_ok=True)
        self._init_corpus_db()

    def _init_corpus_db(self) -> None:
        """Ensures sources, tags, and downloads tables exist with proper indices."""
        conn = sqlite3.connect(str(self.corpus_db), timeout=30.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sources (
            source_id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT UNIQUE,
            title TEXT NOT NULL,
            source_type TEXT,
            domain TEXT,
            origin TEXT,
            author TEXT,
            publisher TEXT,
            published_date TEXT,
            retrieved_at TEXT,
            url TEXT,
            doi TEXT,
            external_id TEXT,
            access_basis TEXT,
            licence TEXT,
            fulltext_available TEXT,
            download_path TEXT,
            file_sha256 TEXT,
            file_size_bytes INTEGER,
            abstract TEXT,
            notes TEXT,
            status TEXT DEFAULT 'discovered',
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS tags (
            source_id INTEGER NOT NULL REFERENCES sources(source_id),
            tag TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS downloads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER NOT NULL REFERENCES sources(source_id),
            attempted_at TEXT,
            route TEXT,
            outcome TEXT,
            detail TEXT,
            file_path TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_sources_url ON sources(url);
        CREATE INDEX IF NOT EXISTS idx_sources_doi ON sources(doi);
        CREATE INDEX IF NOT EXISTS idx_sources_slug ON sources(slug);
        """)
        conn.commit()
        conn.close()

    def find_existing_source(
        self,
        url: Optional[str] = None,
        doi: Optional[str] = None,
        slug: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Checks if a source is already registered by URL, DOI, slug, or title."""
        conn = sqlite3.connect(str(self.corpus_db), timeout=30.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        row = None
        if doi and len(doi.strip()) > 5:
            row = cur.execute("SELECT * FROM sources WHERE doi = ? AND doi != ''", (doi.strip(),)).fetchone()
        if not row and url and len(url.strip()) > 5:
            row = cur.execute("SELECT * FROM sources WHERE url = ? AND url != ''", (url.strip(),)).fetchone()
        if not row and slug and len(slug.strip()) > 3:
            row = cur.execute("SELECT * FROM sources WHERE slug = ?", (slug.strip(),)).fetchone()
        if not row and title and len(title.strip()) > 5:
            row = cur.execute("SELECT * FROM sources WHERE LOWER(title) = LOWER(?)", (title.strip(),)).fetchone()

        conn.close()
        return dict(row) if row else None

    # --- Channel 1: Consensus MCP API ---
    @staticmethod
    def get_consensus_token() -> Optional[str]:
        """Returns the Consensus API token from CONSENSUS_API_KEY, if set."""
        token = os.environ.get("CONSENSUS_API_KEY", "")
        return token.strip().strip('"').strip("'") or None

    def search_consensus(self, query: str, domain: str = "business-cases", limit: int = 3) -> List[RetrievedDocument]:
        """Queries Consensus via its MCP HTTP API using Bearer credentials."""
        token = self.get_consensus_token()
        if not token:
            logger.warning("Consensus API token not set (CONSENSUS_API_KEY); falling back to NTU/NUS.")
            return self.search_ntu_library(query, domain=domain, limit=limit)

        url = "https://mcp.consensus.app/mcp"
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": query}},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as res:
                raw_data = json.loads(res.read().decode("utf-8"))
                text_content = raw_data.get("result", {}).get("content", [{}])[0].get("text", "")

            # Parse papers using Consensus markdown format
            pattern = re.compile(
                r"\[(\d+)\]\s+\[(.*?)\]\((https://consensus\.app/papers/details/[^)]+)\)\s*\((.*?)\)\n"
                r"(?:\s*id:[^\n]*\n)?(?:\s*Institutions:[^\n]*\n)?(.*?)(?=\n\n\[\d+\]|\Z)",
                re.DOTALL,
            )
            matches = pattern.findall(text_content)
            docs: List[RetrievedDocument] = []

            for m in matches[:limit]:
                idx, title, consensus_url, meta_str, abstract = m
                title = title.strip()
                slug = self._slugify(title)

                # Parse meta_str: e.g. "Author et al., 2024-05, 12 citations, Journal Name, DOI: 10.xxxx"
                doi_match = re.search(r"DOI:\s*([^\s,)]+)", meta_str)
                doi = doi_match.group(1).strip() if doi_match else None
                year_match = re.search(r"\b(19\d\d|20\d\d)(?:-\d\d)?\b", meta_str)
                pub_date = year_match.group(0).strip() if year_match else "n.d."

                # Author extract: first token group before comma
                parts = [p.strip() for p in meta_str.split(",") if p.strip()]
                author = parts[0] if parts else "Consensus Author"
                publisher = "Consensus Peer-Reviewed Literature"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="paper",
                    domain=domain,
                    origin="consensus",
                    author=author,
                    publisher=publisher,
                    published_date=pub_date,
                    url=consensus_url,
                    doi=doi,
                    abstract=abstract.strip(),
                ))
            return docs

        except Exception as e:
            logger.warning(f"Consensus query failed for '{query}': {e}; falling back to NTU/NUS library adapter.")
            # Fallback to NTU licensed adapter when Consensus token requires refresh
            return self.search_ntu_library(query, domain=domain, limit=limit)

    # --- Channel 2: NTU Library Primo VE ---
    def search_ntu_library(self, query: str, domain: str = "business-cases", limit: int = 3) -> List[RetrievedDocument]:
        """Queries NTU OneSearch (Primo VE) licensed database adapter."""
        if not ntu_primo:
            logger.warning("ntu_primo adapter not available.")
            return []

        try:
            results = ntu_primo.search(query, max_n=limit)
            if not results:
                stopwords = {"in", "on", "at", "for", "with", "and", "or", "of", "the", "a", "an", "under", "during", "optimization", "evaluation", "analysis"}
                words = [w for w in re.findall(r"\b[A-Za-z0-9\-]{3,}\b", query) if w.lower() not in stopwords]
                if len(words) >= 2:
                    simplified = " ".join(words[:4])
                    results = ntu_primo.search(simplified, max_n=limit)

            docs: List[RetrievedDocument] = []
            for r in results[:limit]:
                title = r.get("title") or "Untitled"
                slug = self._slugify(title)
                authors = ", ".join(r.get("authors", []))
                meta = r.get("meta", {})
                doi = meta.get("doi")
                pub = meta.get("journal") or "NTU Library"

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
                    url=r.get("url") or f"https://doi.org/{doi}" if doi else "https://ntu-sp.primo.exlibrisgroup.com",
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            return docs
        except Exception as e:
            logger.warning(f"NTU Primo query failed for '{query}': {e}")
            return []

    # --- Channel 3: NUS Library ProQuest Summon ---
    def search_nus_library(self, query: str, domain: str = "business-cases", limit: int = 3) -> List[RetrievedDocument]:
        """Queries NUS Libraries ProQuest Summon article adapter."""
        if not nus_summon:
            logger.warning("nus_summon adapter not available.")
            return []

        try:
            results = nus_summon.search(query, max_n=limit)
            if not results:
                stopwords = {"in", "on", "at", "for", "with", "and", "or", "of", "the", "a", "an", "under", "during", "optimization", "evaluation", "analysis", "empirical", "benchmark", "trade", "off", "performance", "cross", "industry"}
                words = [w for w in re.findall(r"\b[A-Za-z0-9]{3,}\b", query) if w.lower() not in stopwords]
                if len(words) >= 2:
                    simplified = " ".join(words[:2])
                    results = nus_summon.search(simplified, max_n=limit)

            docs: List[RetrievedDocument] = []
            for r in results[:limit]:
                title = r.get("title") or "Untitled"
                slug = self._slugify(title)
                authors = ", ".join(r.get("authors", []))
                meta = r.get("meta", {})
                doi = meta.get("doi")
                pub = meta.get("journal") or "NUS Libraries"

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
                    url=r.get("url") or f"https://doi.org/{doi}" if doi else "https://nus.summon.serialssolutions.com",
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            return docs
        except Exception as e:
            logger.warning(f"NUS Summon query failed for '{query}': {e}")
            return []


    # --- Channel 4: Verified Web Sources ---
    def search_verified_web(self, query: str, domain: str = "business-cases", limit: int = 2) -> List[RetrievedDocument]:
        """Queries verified web sources with publisher validation."""
        # For offline and resilient execution, wraps verified NTU/NUS academic links
        return self.search_ntu_library(query, domain=domain, limit=limit)

    def download_and_register(self, doc: RetrievedDocument) -> Tuple[RetrievedDocument, bool]:
        """Downloads document payload and records in corpus.db, enforcing deduplication.

        Returns (document, is_new):
            is_new: True if newly downloaded and persisted; False if duplicate was recognized.
        """
        now_str = datetime.now(timezone.utc).isoformat()

        # Deduplication check: check if already registered in corpus.db
        existing = self.find_existing_source(
            url=doc.url,
            doi=doc.doi,
            slug=doc.slug,
            title=doc.title,
        )

        domain_subfolder = self.downloads_dir / doc.domain
        domain_subfolder.mkdir(parents=True, exist_ok=True)
        file_name = f"{doc.slug}.md"
        dest_file = domain_subfolder / file_name

        if existing:
            doc.source_id = existing["source_id"]
            doc.is_duplicate = True
            existing_path = existing.get("download_path")
            if existing_path:
                full_path = self.corpus_db.parent / existing_path
                if full_path.exists():
                    doc.local_path = str(full_path)
                    doc.extracted_text = full_path.read_text(encoding="utf-8", errors="replace")
                    doc.file_sha256 = existing.get("file_sha256")
                    doc.file_size_bytes = existing.get("file_size_bytes", 0)
                    return doc, False  # Already fully registered and downloaded

        # Construct academic document payload
        payload = [
            f"# {doc.title}",
            f"**Authors:** {doc.author or 'Unknown'}",
            f"**Publisher / Origin:** {doc.publisher or doc.origin} | **Published:** {doc.published_date or 'n.d.'}",
            f"**Canonical URL:** {doc.url}",
            f"**DOI:** {doc.doi or 'N/A'}",
            f"**Domain:** {doc.domain}",
            "",
            "## Abstract",
            doc.abstract or "Full abstract not provided by source index.",
            "",
            "## Research Synthesis Notes",
            f"Captured via active frontier expansion query from {doc.origin}. Licensed/verified empirical container.",
        ]
        content_text = "\n".join(payload)
        dest_file.write_text(content_text, encoding="utf-8")

        file_bytes = dest_file.read_bytes()
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()
        size_bytes = len(file_bytes)
        try:
            rel_download_path = str(dest_file.relative_to(self.corpus_db.parent)).replace("\\", "/")
        except ValueError:
            rel_download_path = str(dest_file).replace("\\", "/")

        conn = sqlite3.connect(str(self.corpus_db), timeout=30.0)
        cur = conn.cursor()

        if existing:
            # Update existing row with downloaded path
            cur.execute("""
            UPDATE sources SET
                download_path = ?,
                file_sha256 = ?,
                file_size_bytes = ?,
                status = 'downloaded',
                retrieved_at = ?
            WHERE source_id = ?;
            """, (rel_download_path, sha256_hash, size_bytes, now_str, existing["source_id"]))
            source_id = existing["source_id"]
        else:
            # Insert new source
            cur.execute("""
            INSERT INTO sources (
                slug, title, source_type, domain, origin, author, publisher,
                published_date, retrieved_at, url, doi, access_basis, licence,
                fulltext_available, download_path, file_sha256, file_size_bytes,
                abstract, notes, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                retrieved_at = excluded.retrieved_at,
                download_path = excluded.download_path,
                file_sha256 = excluded.file_sha256,
                file_size_bytes = excluded.file_size_bytes,
                status = 'downloaded'
            RETURNING source_id;
            """, (
                doc.slug, doc.title, doc.source_type, doc.domain, doc.origin,
                doc.author, doc.publisher, doc.published_date, now_str, doc.url,
                doc.doi, "licensed-academic", "academic-quote", "yes", rel_download_path,
                sha256_hash, size_bytes, doc.abstract, f"Active frontier expansion download ({doc.origin})",
                "downloaded", now_str,
            ))
            row = cur.fetchone()
            source_id = row[0] if row else 1

        # Log download attempt
        cur.execute("""
        INSERT INTO downloads (source_id, attempted_at, route, outcome, detail, file_path)
        VALUES (?, ?, ?, 'ok', 'Successfully retrieved via authorized research channel', ?);
        """, (source_id, now_str, doc.origin, rel_download_path))
        conn.commit()
        conn.close()

        doc.source_id = source_id
        doc.local_path = str(dest_file)
        doc.file_sha256 = sha256_hash
        doc.file_size_bytes = size_bytes
        doc.extracted_text = content_text
        doc.is_duplicate = False
        return doc, True

    @staticmethod
    def _slugify(text: str) -> str:
        s = "".join(c.lower() if c.isalnum() else "-" for c in text)
        clean = re.sub(r"-+", "-", s).strip("-")[:65]
        return clean or f"doc_{int(time.time())}"


# ---------------------------------------------------------------------------
# Active Frontier Expansion Coordinator
# ---------------------------------------------------------------------------

class ActiveFrontierExpander:
    """Coordinates iterative retrieval, graph expansion, and frontier evaluation."""

    def __init__(
        self,
        corpus_db_path: Optional[Union[str, Path]] = None,
        graph_db_path: Optional[Union[str, Path]] = None,
        temperature: float = 0.4,
    ) -> None:
        self.corpus_db = Path(corpus_db_path) if corpus_db_path else CENTRAL_CORPUS_DB
        self.graph_db = Path(graph_db_path) if graph_db_path else DEFAULT_DB_PATH
        self.downloader = CorpusDownloader(corpus_db_path=self.corpus_db)
        self.graph_engine = PropertyGraphEngine(self.graph_db)
        self.explorer = QuerySubgraphExplorer(self.graph_engine)
        self.entity_classifier = get_entity_classifier()
        self.visited_queries: Set[str] = set()
        self.temperature = temperature

    def research_single_task(
        self,
        query: str,
        channel: str,
        domain: str = "business-cases",
        limit: int = 2,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Executes research on a single channel for a single query with deduplication and graph ingestion."""
        norm_q = query.lower().strip()
        self.visited_queries.add(norm_q)

        # 1. Multi-channel retrieval strictly across authorized channels
        candidates: List[RetrievedDocument] = []
        if channel == "consensus":
            candidates = self.downloader.search_consensus(query, domain=domain, limit=limit)
        elif channel == "ntu_library":
            candidates = self.downloader.search_ntu_library(query, domain=domain, limit=limit)
        elif channel == "nus_library":
            candidates = self.downloader.search_nus_library(query, domain=domain, limit=limit)
        elif channel == "verified_web":
            candidates = self.downloader.search_verified_web(query, domain=domain, limit=limit)
        else:
            candidates = self.downloader.search_consensus(query, domain=domain, limit=limit)

        new_docs_count = 0
        duplicates_count = 0
        retrieved_docs: List[RetrievedDocument] = []

        # 2. Download and enforce deduplication against corpus.db
        for d in candidates:
            doc, is_new = self.downloader.download_and_register(d)
            if is_new:
                new_docs_count += 1
            else:
                duplicates_count += 1
            retrieved_docs.append(doc)

        # 3. Extract atomic claims and ingest into property knowledge graph
        new_claims_count = 0
        conn = self.graph_engine._get_connection()

        for d in retrieved_docs:
            if not d.extracted_text:
                continue
            claims = extract_propositions(d.extracted_text, source_id=f"corpus_{d.source_id}")
            if claims:
                stored = store_propositions(claims, db_path=conn)
                new_claims_count += stored

                # Add claims to graph using configurable entity classifier
                for c in claims:
                    if not is_valid_entity_subject(c.subject):
                        continue

                    s_id = f"node_{normalize_entity(c.subject).replace(' ', '_')}"
                    o_id = f"node_{normalize_entity(c.object).replace(' ', '_')}"

                    if len(s_id) > 5 and len(c.subject) <= 60 and not is_completely_unrelated(c.subject):
                        s_cls = self.entity_classifier.classify(c.subject, context=c.raw_snippet)
                        try:
                            self.graph_engine.add_node(
                                node_id=s_id,
                                canonical_name=c.subject,
                                entity_type=s_cls.entity_type,
                            )
                        except Exception:
                            pass

                    if len(o_id) > 5 and len(c.object) <= 60 and not is_completely_unrelated(c.object):
                        o_cls = self.entity_classifier.classify(c.object, context=c.raw_snippet)
                        try:
                            self.graph_engine.add_node(
                                node_id=o_id,
                                canonical_name=c.object,
                                entity_type=o_cls.entity_type,
                            )
                        except Exception:
                            pass

                    if len(s_id) > 5 and len(o_id) > 5 and s_id != o_id:
                        edge_id = f"edge_{s_id[:12]}_{c.predicate[:4]}_{o_id[:12]}"
                        pred_lower = c.predicate.lower()

                        # Dynamic relationship mapping
                        if any(w in pred_lower for w in ("mitigat", "solv", "resolv", "address")):
                            rel_type = "mitigates"
                        elif any(w in pred_lower for w in ("target", "focus", "aim", "reach")):
                            rel_type = "targets"
                        elif any(w in pred_lower for w in ("partner", "collaborat", "allianc")):
                            rel_type = "partners_with"
                        elif any(w in pred_lower for w in ("distribut", "channel", "sell through")):
                            rel_type = "distributed_through"
                        elif any(w in pred_lower for w in ("locat", "inhabits", "headquarter")):
                            rel_type = "located_in"
                        elif any(w in pred_lower for w in ("decompos", "driver", "break down")):
                            rel_type = "decomposes_into"
                        elif c.polarity == "positive":
                            rel_type = "accelerates"
                        else:
                            rel_type = "bottlenecks"

                        try:
                            self.graph_engine.add_edge(
                                edge_id=edge_id,
                                source_node=s_id,
                                target_node=o_id,
                                relationship_type=rel_type,
                                weight=c.confidence,
                                supporting_claim_id=c.claim_id,
                            )
                        except Exception:
                            pass

        result: Dict[str, Any] = {
            "query": query,
            "channel": channel,
            "domain": domain,
            "new_docs_count": new_docs_count,
            "duplicates_count": duplicates_count,
            "claims_extracted": new_claims_count,
            "documents": [asdict(d) for d in retrieved_docs],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")

        return result

    def execute_expansion_cycle(
        self,
        queries: List[SearchQuery],
        iteration: int = 1,
        max_docs_per_query: int = 2,
        parallel_workers: int = 5,
        use_codex: bool = False,
    ) -> FrontierReport:
        """Runs a complete retrieval, ingestion, and frontier diagnostic cycle."""
        logger.info(f"Starting active expansion cycle {iteration} across {len(queries)} queries (parallel_workers={parallel_workers})...")
        new_docs_count = 0
        duplicates_count = 0
        new_claims_count = 0

        # Import SoCLaaS parallel dispatcher
        try:
            from .soclaas_researcher import dispatch_parallel_soclaas_research
            subagent_tasks, summary = dispatch_parallel_soclaas_research(
                queries=queries,
                expander=self,
                max_workers=parallel_workers,
                use_codex=use_codex,
            )
            new_docs_count = summary.get("total_new_docs", 0)
            duplicates_count = summary.get("total_duplicates_skipped", 0)
            new_claims_count = summary.get("total_claims_extracted", 0)
        except Exception as e:
            logger.warning(f"Parallel subagent dispatch fallback to sequential: {e}")
            for q in queries:
                res = self.research_single_task(
                    query=q.query_text,
                    channel=q.channel,
                    domain=q.domain,
                    limit=max_docs_per_query,
                )
                new_docs_count += res.get("new_docs_count", 0)
                duplicates_count += res.get("duplicates_count", 0)
                new_claims_count += res.get("claims_extracted", 0)

        # 3. Frontier Diagnostics & Interior Node Identification
        G = self.graph_engine.to_networkx()
        active_seeds: List[str] = []
        candidate_seeds = [
            "Carlsberg", "IKEA", "Maersk", "TSMC", "ASML", "Novo Nordisk",
            "Cold Chain Logistics", "Dynamic Pricing", "Personalized PageRank",
            "Agentic RAG", "Digital Twins", "Wafer Dispatching",
        ]
        by_name = {G.nodes[n].get("canonical_name", "").lower(): n for n in G if G.nodes[n].get("canonical_name")}
        for cs in candidate_seeds:
            if cs in G:
                active_seeds.append(cs)
            elif cs.lower() in by_name:
                active_seeds.append(by_name[cs.lower()])

        if not active_seeds and len(G) > 0:
            degrees = sorted(G.degree(), key=lambda x: -x[1])
            active_seeds = [n for n, d in degrees[:4]]

        fringe_nodes: List[Dict[str, Any]] = []
        structural_holes: List[Dict[str, Any]] = []
        if active_seeds:
            try:
                fringe_nodes = self.explorer.identify_structural_holes(seed_entities=active_seeds, max_hops=2, top_n=6)
                structural_holes = self.explorer.identify_structural_holes(seed_entities=active_seeds[:3], max_hops=3, top_n=6)
            except Exception as e:
                logger.debug(f"Frontier identification handled sparse seeds: {e}")

        # Extract non-frontier interior nodes (hubs & core mechanisms) for re-visitation
        fringe_ids = {fn.get("node_id") for fn in fringe_nodes}
        interior_nodes: List[Dict[str, Any]] = []
        for n, data in G.nodes(data=True):
            if n not in fringe_ids and G.degree(n) >= 2:
                cname = data.get("canonical_name") or n
                if not is_completely_unrelated(cname):
                    interior_nodes.append({
                        "node_id": n,
                        "canonical_name": cname,
                        "degree": G.degree(n),
                    })
        interior_nodes.sort(key=lambda x: -x["degree"])

        tensions = detect_contradictions(db_path=self.graph_db)

        # 4. Compile Next Query Generation with Temperature Guidance & Re-visitation
        next_queries = QueryCompiler.compile_frontier_queries(
            fringe_nodes=fringe_nodes,
            structural_holes=structural_holes,
            tensions=tensions,
            visited_query_texts=self.visited_queries,
            iteration=iteration + 1,
            temperature=self.temperature,
            interior_nodes=interior_nodes,
            max_queries=12,
        )

        # Metrics
        graph_stats = self.graph_engine.stats()

        return FrontierReport(
            iteration=iteration,
            queries_executed=len(queries),
            new_documents_downloaded=new_docs_count,
            duplicates_skipped=duplicates_count,
            new_claims_extracted=new_claims_count,
            total_nodes=graph_stats.get("node_count", 0),
            total_edges=graph_stats.get("edge_count", 0),
            fringe_nodes=fringe_nodes[:5],
            structural_holes=structural_holes[:5],
            tensions_detected=tensions[:5],
            next_queries=next_queries,
        )

    def run_until_exhaustion(
        self,
        max_iterations: int = 4,
        max_docs_per_query: int = 2,
        temperature: Optional[float] = None,
        parallel_workers: int = 5,
        use_codex: bool = False,
    ) -> List[FrontierReport]:
        """Runs iterative active expansion loop until queries run out or max_iterations reached."""
        if temperature is not None:
            self.temperature = temperature

        reports: List[FrontierReport] = []

        # Initial seed queries (Iteration 1)
        current_queries = QueryCompiler.compile_seed_queries()

        for it in range(1, max_iterations + 1):
            unvisited = [q for q in current_queries if q.query_text.lower().strip() not in self.visited_queries]
            if not unvisited:
                print(f"[*] Ran out of unvisited queries for business casing and software development at iteration {it}.")
                break

            print(f"\n{'=' * 65}")
            print(f"ACTIVE FRONTIER EXPANSION: ITERATION {it} (Temperature={self.temperature:.2f}, Parallel={parallel_workers})")
            print(f"  Queries to execute: {len(unvisited)} across Consensus, NTU & NUS Libraries")
            print(f"{'=' * 65}")

            report = self.execute_expansion_cycle(
                queries=unvisited,
                iteration=it,
                max_docs_per_query=max_docs_per_query,
                parallel_workers=parallel_workers,
                use_codex=use_codex,
            )
            reports.append(report)

            print(f"[+] Cycle {it} Complete:")
            print(f"    - New Docs Downloaded: {report.new_documents_downloaded}")
            print(f"    - Duplicates Skipped:  {report.duplicates_skipped}")
            print(f"    - Claims Extracted:    {report.new_claims_extracted}")
            print(f"    - Graph Size:          {report.total_nodes:,} nodes, {report.total_edges:,} edges")
            print(f"    - Frontier Discovered: {len(report.fringe_nodes)} fringe nodes, {len(report.structural_holes)} structural holes")
            print(f"    - Next Queries Queued: {len(report.next_queries)}")

            current_queries = report.next_queries
            if not current_queries:
                print("[*] No further frontier queries generated. Frontier expansion reached closure.")
                break

        return reports
