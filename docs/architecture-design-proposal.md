# Frontier NLP & Agentic AI Architectures for Non-Obvious Corpus Synthesis in Strategic Casing

> **Design proposal, kept for history. It is not a description of the code.**
> The code does not use Kuzu, LightRAG, Fast GraphRAG, Microsoft GraphRAG, RAPTOR, Graphiti, LinkML or text embeddings. It stores the graph in SQLite and analyses it with NetworkX. It has no link with Palantir. It does not query Capital IQ or Orbis. Statements below such as "integrates", "verified" and "100% Complete", and all performance claims, describe intentions or have not been verified. File paths below use an old layout. For the current behaviour and its limits, see the [README](../README.md#limitations).

## Executive Summary

Standard Retrieval-Augmented Generation (RAG)—chunking unstructured text into fixed token windows, embedding them into a dense vector space, and performing top-$k$ cosine similarity lookups—is inherently incapable of generating **non-obvious, non-trivial strategic insights**. Naive RAG is designed for factual quotation and paragraph-level fact retrieval. In management consulting, equity research, and case competitions, high-value insights do not reside within single paragraphs; they emerge from **cross-document contradictions, multi-hop causal chains, structural holes between disparate domains, and latent dialectical tensions**.

To unlock non-obvious synthesis over a large, heterogeneous corpus (academic literature, market reports, company financial filings, regulatory records, and strategic textbooks) without unconstrained full-corpus batch dumps, we specify a **Dynamic Kinetic Graph & Hierarchical Synthesis Engine**.

This architecture integrates battle-tested open-source libraries:
1. **Palantir Foundry / AIP Kinetic Ontology** (Semantic Object/Link Types coupled with deterministic, validation-gated Action Types).
2. **Kùzu (`kuzudb`)**: High-performance, in-process embedded property graph database with native Cypher query execution and worst-case optimal multi-hop joins.
3. **LightRAG & Fast GraphRAG**: Token-efficient dual-level retrieval and PageRank-guided exploration, mitigating the prohibitive batch cost of Microsoft GraphRAG.
4. **RAPTOR**: Recursive abstractive summarization trees for multi-tier thematic roll-ups.
5. **Dense X Retrieval / Propositionizer**: Atomic, de-contextualized claim extraction enabling automated contradiction detection and consensus mapping.
6. **Graphiti (`getzep/graphiti`)**: Temporally-aware dynamic graph ingestion for evolving facts and market dynamics.

---

## 1. Paradigm Evaluation Matrix

| Dimension | Naive Vector RAG | Microsoft GraphRAG | LightRAG (`HKUDS`) | Fast GraphRAG (`circlemind`) | RAPTOR (`parthsarthi03`) | Proposition Indexing (`factoid-wiki`) | Palantir AIP Kinetic Ontology |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Open-Source Repo** | LangChain / LlamaIndex | `microsoft/graphrag` | `HKUDS/LightRAG` | `circlemind-ai/fast-graphrag` | `parthsarthi03/raptor` | `chentong0/factoid-wiki` | `syzygyhack/open-foundry` / LinkML |
| **Atomic Unit** | Fixed text chunk (e.g. 512 tokens) | Entity-Relation Triplet | Dual-level Graph Nodes & Vectors | Typed Graph Nodes & Relations | Recursive cluster summaries (Leaf $\to$ Root) | Standalone de-contextualized proposition | Typed Object with Properties & Executable Action Types |
| **Knowledge Representation** | Unstructured vector points in high-D space | Global property graph partitioned by Leiden communities | Low-level & High-level dual bipartite graph | Domain-adapted property graph with PageRank weights | Directed acyclic tree of multi-tier abstractions | Disentangled claim registry with condition metadata | Dual-layer: Semantic (Digital Twin) + Kinetic (State-change logic) |
| **Retrieval Mechanism** | Top-$k$ ANN vector similarity | Graph community summary search + local neighborhood | Dual-level retrieval (local entity + global thematic) | Personalized PageRank + Graph traversal | Multi-layer parallel traversal across tree tiers | Relational filter over condition & polarity | Typed traversal over relationship links + action validation |
| **Synthesis Capability** | Quotation / factual extraction | Global thematic consensus & macro trends | Low-cost macro thematic & entity synthesis | Dynamic multi-hop discovery & domain adaptation | Multi-granularity thematic roll-up | Contradiction detection & dialectic matrix | Deterministic business decision execution & feasibility |
| **Token & Compute Cost** | Very Low | Prohibitive (Massive LLM prompts for batch summaries) | Low (Optimized prompt volume & token caching) | Low to Moderate (Targeted extraction & PageRank) | Moderate (Recursive clustering & summarization) | Low to Moderate (One-pass atomic extraction) | Deterministic (Schema compilation + LLM validation) |
| **Dynamic Updates** | Instant insertion | Severe bottleneck (Requires full graph re-clustering) | Native incremental updates | Native incremental updates | Costly re-clustering of affected tree tiers | Instant row-level insertion | Instant object write-back via Actions |
| **Primary Failure Mode** | Hallucinated links; misses cross-chunk reasoning | Prohibitive indexing cost; stale batch graphs | May miss deep 4-hop structural holes | PageRank dampening on disconnected components | Information loss during recursive summarization | Fragmented context without relational topology | Requires strict domain schema engineering |

---

## 2. Selected Open-Source Frameworks & Libraries

To implement this architecture without writing low-level graph storage or ad-hoc graph traversal algorithms from scratch, we select and combine the following open-source frameworks:

### 2.1. In-Process Graph Database: Kùzu (`kuzudb`)
* **Role**: Primary graph engine for local embedded knowledge graph storage and multi-hop Cypher queries.
* **Why Kùzu**:
  * **Embedded & Serverless**: Runs in-process via C++ Python bindings like SQLite or DuckDB. No separate Neo4j server or JVM required.
  * **Worst-Case Optimal Joins (WCOJ)**: Implements cutting-edge join algorithms that prevent combinatorial explosion on multi-hop path searches ($k = 3$ to $5$ hops).
  * **Zero-Copy Arrow / Polars / Pandas**: Seamlessly streams tables into graph tables without serialisation overhead.
  * **Built-in Vector & FTS Indexing**: Supports hybrid semantic vector search and BM25 full-text search directly inside Cypher queries.

### 2.2. Dual-Level Graph Retrieval: LightRAG (`HKUDS/LightRAG`)
* **Role**: Efficient dual-level semantic and structural extraction over retrieved documents.
* **Why LightRAG**:
  * Solves the catastrophic token cost of Microsoft GraphRAG while retaining global synthesis capability.
  * Distinguishes **low-level retrieval** (specific metrics, company initiatives, technical bottlenecks) from **high-level retrieval** (macro trends, systemic industry patterns), combining both seamlessly into the synthesis context.
  * Supports incremental document additions without full graph rebuilds.

### 2.3. PageRank-Based Exploration: Fast GraphRAG (`circlemind-ai/fast-graphrag`)
* **Role**: Domain-adaptive query graph exploration and entity relevance propagation.
* **Why Fast GraphRAG**:
  * Uses PageRank-based exploration rather than unconstrained BFS or brute-force Leiden clustering.
  * Dynamically adapts the graph exploration path to the specific case query domain, prioritizing high-centrality bridge nodes across disparate clusters.

### 2.4. Recursive Thematic Abstraction: RAPTOR (`parthsarthi03/raptor`)
* **Role**: Hierarchical tree-organized summarization for executive case answers.
* **Why RAPTOR**:
  * Clusters text segments using Gaussian Mixture Models (GMM) with soft clustering (chunks participate in multiple thematic branches).
  * Generates multi-tier abstraction trees (Leaf chunks $\to$ Tier-1 Operational themes $\to$ Tier-2 Strategic pillars $\to$ Tier-3 Executive governing answer). Directly matches the Pyramid Principle required for management consulting presentations.

### 2.5. Atomic Proposition Extraction: Dense X Retrieval (`chentong0/factoid-wiki`)
* **Role**: De-contextualizing prose into standalone, verifiable atomic propositions.
* **Why Dense X Retrieval**:
  * Standard sentences contain multiple entangled facts and unresolved pronouns.
  * The Propositionizer model isolates atomic propositions with condition tags:
    $$\text{Claim} = \langle \text{Subject}, \text{Predicate}, \text{Object}, \text{Condition/Context}, \text{Polarity}, \text{Confidence} \rangle$$
  * Enables programmatic dialectic extraction: identifying where two authoritative sources disagree under identical conditions.

### 2.6. Palantir AIP Ontology Implementation: Open Foundry & LinkML
* **Role**: Framing the casing domain as a semantic digital twin with kinetic action verification.
* **Reference Implementation**: `syzygyhack/open-foundry` and `LinkML`.
* **Mechanics**:
  * **Semantic Layer**: Object Types (`Company`, `Asset`, `Competitor`, `MarketSegment`, `RegulatoryConstraint`) connected by Link Types (`operates_in`, `competes_with`, `constrained_by`).
  * **Kinetic Layer**: Action Types (`ExpandCapacity`, `DivestAsset`, `ProcureAutomatedDepot`, `AdjustPricingTier`). Every strategic recommendation emitted by the synthesis engine must validate against the Action Type schema:
    1. **Preconditions**: Verified operational and financial prerequisites (e.g. Current CapEx budget $\ge \$15\text{M}$, Regulatory clearance $= \text{true}$).
    2. **State Changes**: Explicit parameter updates on the target objects.
    3. **Side Effects**: Downstream second-order impacts (e.g. employee attrition risk, vendor renegotiation).

---

## 3. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Active Discovery & Proposition Ingestion"]
        CorpusDB[("Corpus Registry<br/>(corpus.db / SQLite)")]
        DocStream["Unstructured Documents<br/>(Papers, Reports, 10-Ks, Textbooks)"] --> CorpusDB
        DocStream --> PropExtractor["Propositionizer Engine<br/>(Dense X Retrieval)"]
        PropExtractor --> ClaimStore[("Atomic Claim Registry<br/>(Conditions & Polarity)")]
    end

    subgraph DualGraph ["2. Dual-Layer Graph Structuring (Kùzu & LightRAG)"]
        DocStream --> LightExtractor["Dual-Level Entity/Relation Extractor"]
        LightExtractor --> KuzuDB[("Embedded Kùzu Graph Engine<br/>(Entities, Links, Weights, Cypher)")]
        ClaimStore --> ContradictionEngine["Dialectic & Tension Engine<br/>(Contradiction Matrix)"]
    end

    subgraph DynamicExploration ["3. Query Decomposition & Fast Frontier Exploration"]
        CaseQ["Case Competition Brief / Strategic Query"] --> QDecomp["Query Entity & Goal Decomposition"]
        QDecomp --> PageRank["Fast GraphRAG PageRank & Frontier Probe"]
        PageRank --> KuzuTraversal["Kùzu Multi-Hop Cypher Traversal (k = 2 to 3)"]
        KuzuTraversal --> BridgeNodes["Structural Hole & Bridge Discovery"]
    end

    subgraph KineticSynthesis ["4. Kinetic Ontology & Casing Synthesis"]
        BridgeNodes --> ActionValidator["Kinetic Action Type Validator<br/>(Palantir AIP Action Rules)"]
        ContradictionEngine --> SynthesisPrompt["Multi-Hop Relational Context & Tensions"]
        ActionValidator --> SynthesisPrompt
        SynthesisPrompt --> Reasoner["Strategic Synthesis Reasoner<br/>(MECE Issue-Tree & SCR Formulation)"]
        Reasoner --> Deliverables["Strategic Casing Deliverables:<br/>• Root Cause Issue Tree<br/>• Non-Obvious Counter-Intuitive Insights<br/>• Actionable Operational Roadmap"]
    end
```

---

## 4. Concrete Schemas & Implementation Blueprint

### 4.1. Kùzu Property Graph Schema (`schema.cypher`)

```cypher
// 1. Node Tables
CREATE NODE TABLE Entity(
    id STRING,
    name STRING,
    entity_type STRING, // 'Company', 'Industry', 'Technology', 'Metric', 'RegulatoryRule', 'Geography'
    description STRING,
    PRIMARY KEY (id)
);

CREATE NODE TABLE StrategicConcept(
    id STRING,
    name STRING,
    framework_tier STRING, // 'MacroPillar', 'RootCause', 'Mechanism', 'SubLever'
    PRIMARY KEY (id)
);

CREATE NODE TABLE SourceDocument(
    id STRING,
    title STRING,
    source_type STRING,
    publication_year INT64,
    doi_or_url STRING,
    PRIMARY KEY (id)
);

// 2. Relationship Tables with Properties
CREATE REL TABLE RELATES_TO(
    FROM Entity TO Entity,
    predicate STRING, // 'accelerates', 'bottlenecks', 'disrupts', 'substitutes', 'regulates'
    confidence DOUBLE,
    supporting_claim_id STRING,
    source_id STRING
);

CREATE REL TABLE MANIFESTS_IN(
    FROM StrategicConcept TO Entity,
    evidence_weight DOUBLE
);

CREATE REL TABLE SOURCED_FROM(
    FROM Entity TO SourceDocument,
    extracted_at STRING
);
```

### 4.2. Atomic Claim & Proposition Registry (`corpus.db` SQLite Extension)

```sql
CREATE TABLE IF NOT EXISTS atomic_claims (
    claim_id TEXT PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(source_id),
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    context_condition TEXT, -- e.g. "when interest rates exceed 5%", "for Tier-3 logistics providers"
    polarity TEXT CHECK(polarity IN ('positive', 'negative', 'conditional')),
    confidence REAL DEFAULT 1.0,
    raw_snippet TEXT NOT NULL,
    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_claim_entities ON atomic_claims(subject, object);
CREATE INDEX IF NOT EXISTS idx_claim_predicate ON atomic_claims(predicate);
```

### 4.3. Kinetic Action Type Definition (Python / Pydantic)

```python
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ActionPrecondition(BaseModel):
    metric_name: str
    operator: str # '>=', '<=', '==', 'contains'
    threshold_value: Any
    rationale: str

class KineticActionType(BaseModel):
    action_name: str
    target_entity_type: str
    description: str
    required_parameters: Dict[str, str] # e.g. {'capex_allocation_usd': 'float', 'target_depot_id': 'str'}
    preconditions: List[ActionPrecondition]
    state_mutations: List[str] # e.g. ["target.capacity_utilization += 0.25", "company.unencumbered_cash -= capex"]
    second_order_risks: List[str]
    audit_event_type: str

    def validate_action(self, target_state: Dict[str, Any], params: Dict[str, Any]) -> tuple[bool, List[str]]:
        failures = []
        for cond in self.preconditions:
            val = target_state.get(cond.metric_name)
            if val is None:
                failures.append(f"Missing state metric: {cond.metric_name}")
                continue
            if cond.operator == '>=' and not (val >= cond.threshold_value):
                failures.append(f"Precondition failed: {cond.metric_name} ({val}) < required {cond.threshold_value}")
            elif cond.operator == '<=' and not (val <= cond.threshold_value):
                failures.append(f"Precondition failed: {cond.metric_name} ({val}) > required {cond.threshold_value}")
        return len(failures) == 0, failures
```

### 4.4. Multi-Hop Path Extraction via Kùzu & NetworkX

```python
import kuzu
import networkx as nx

def find_counter_intuitive_bridges(db_path: str, start_entity_id: str, max_hops: int = 3):
    """
    Traverses graph from a target entity to surface multi-hop causal paths 
    connecting disparate entity communities.
    """
    # NetworkX in-process traversal over embedded SQLite kg_edges
    ...
```

### 4.5. S&P Capital IQ Granular Enterprise Architecture (Products, Customers, Suppliers, Peers - Version 3.0)

Standard knowledge graphs treat companies as monolithic atomic nodes (e.g. `node_nike` or `node_chagee`), missing the critical micro-mechanisms governing corporate operations. Guided by non-CBS winning casing exemplars (Qiang SBCC, Team Tea-ramisu, TUBC Stecon, TCC Ferrari, Marshall Warren James & InvestCloud), we specify the Version 3.0 Enterprise Architecture:

1. **Product Lines & Features (`CIQProduct`, `ProductFeature`, `ValueProposition`):**
   * Sourced directly from 10-K Item 1 Business, Capital IQ product profiles, and laboratory assays.
   * Attributes: `product_id`, `name`, `brand`, `category`, `description`, `technical_features` (e.g. supercritical foamed EVA, 9-bar teapresso extraction, 2:1 L-theanine/caffeine ratio, Nutri-Grade A), `value_propositions` (e.g. 4-hour cognitive focus without crash).
   * Triples:
     * `Company --[produces / sells]--> Product` (Strict rule: companies produce/sell products; `decomposes_into` is strictly reserved for Driver Tree mathematical formulas).
     * `Product --[features]--> ProductFeature`
     * `Product --[delivers_value_proposition]--> ValueProposition`
2. **Customer Demand & Micro-Occasions (`CIQCustomerRelationship`, `CustomerNeed_JTBD`, `CustomerFriction`, `ConsumptionOccasion`):**
   * Grounded in the 24-Hour Need-State Clock and Jobs-to-Be-Done (JTBD).
   * Triples:
     * `Company / Product --[targets / serves]--> CustomerSegment`
     * `CustomerSegment --[experiences_need]--> CustomerNeed_JTBD` (e.g. 2–5 PM post-lunch cognitive reset)
     * `CustomerSegment --[faces_friction]--> CustomerFriction` (e.g. afternoon caffeine jitters, lottery trap taste inconsistency, 15-min queue delay)
     * `CustomerSegment --[active_during]--> ConsumptionOccasion` (e.g. 2–5 PM Post-Lunch Slump, 12–2 PM Lunch Pre-order Window)
     * `ValueProposition --[satisfies_job]--> CustomerNeed_JTBD`
     * `ValueProposition --[resolves_friction]--> CustomerFriction`
3. **Suppliers & Value Chain (`CIQSupplierRelationship`):**
   * Upstream inputs: `raw_material`, `hardware_equipment`, `packaging`, `cloud_infrastructure`, `logistics`.
   * Criticality flag: `is_single_source` (captures vulnerability to supply bottlenecks).
   * Triples: `Product --[sourced_from]--> Supplier`.
4. **Competitor Peer Sets (`CIQCompetitorPeer` / `Competitors.aspx`):**
   * Peer types: `direct_primary` (direct rivalry), `secondary_substitute` (cross-category substitute), `cross_industry_analogue` (structural analogue).
   * Overlap tracking: `product_overlap` and `customer_overlap`.
   * Triples: `Company --[disrupts]--> PrimaryCompetitor` or `Company --[couples_with]--> AnaloguePeer`.
5. **Multi-Source Retraceable Provenance (`SourceProvenance`):**
   * Every node and edge carries structured provenance metadata (`claim_id`, `source_id`, `source_type`, `document_title`, `document_path`, `locator`, `raw_snippet`, `epistemic_tier`). Eliminates the single-brief echo-chamber by requiring primary grounding (statutory filings, trade databases, pharmacological assays, regulatory standards).

### 4.6. Bureau van Dijk Orbis Private Company & Group Tree Architecture

While Capital IQ and SEC EDGAR focus predominantly on public listed filers, real-world case competition scenarios frequently revolve around private challengers, unlisted state enterprises, and venture-backed disruptors (e.g. CHAGEE, HeyTea, LEGO, Mars, ByteDance). We integrate the Bureau van Dijk Orbis Architecture (`nus-orbis`):

1. **Corporate Group Trees & Ultimate Beneficial Ownership (UBO):**
   * Resolves complex multi-jurisdictional holding structures via standardized `bvd_id`.
   * Hierarchy: `Global Ultimate Owner (GUO)` $\to$ `Domestic Ultimate Owner (DUO)` $\to$ `Immediate Parent` $\to$ `Operating Subsidiary`.
   * Triples: `Subsidiary --[couples_with {relationship: 'owned_by', ownership_pct: float}]--> ParentCompany`.
2. **Unlisted Private Financial Disclosures:**
   * Ingests private statutory financial filings (e.g. Singapore ACRA registry, UK Companies House, European commercial registers).
   * Provides verified private revenue, operating profit, and leverage ratios, preventing hallucinated scale estimates.

### 4.7. Entity Canonicalization & Alias Deduplication Architecture

Bottom-up OpenIE proposition extraction fragments corporate identities into dozens of natural language phrases (e.g. 55 distinct aliases for IKEA, 26 for Carlsberg, 17 for Maersk). The Canonicalization Layer resolves this through a two-tier model:

1. **Canonical Enterprise Hub:** A single normalized anchor entity representing the corporation (`org_ikea`, `org_carlsberg`, `org_novo_nordisk`, `org_chagee`).
2. **Alias Mapping:** All sentence-level proposition nodes map to the canonical hub via `canonical_entity_id` foreign keys and `couples_with` edges with metadata `{"role": "alias_of"}`.
3. **Graph Algorithms:** Graph centrality (PPR) and multi-hop traversals route through the canonical hub, collapsing multi-edge redundancy and restoring topological density.

---

## 5. Strategic Casing Workflow Integration

To produce competition-grade deliverables, the synthesis engine coordinates with Alfred's specialized casing skills:

1. **Step 1: Brief Ingestion & Trivial Baseline Filtering (`orientation` skill)**
   * Input: Case brief, exhibits, prompt.
   * Action: Run initial search; generate the "trivial consensus baseline" (what every competing team will propose). Register these trivial concepts as blacklisted nodes to force search into fringe paths.
2. **Step 2: Dynamic Corpus Querying (`research` skill & `corpus.db`)**
   * Action: Query authoritative disclosures (NTU library, Factiva, Passport, arXiv, Consensus, 10-K filings, Orbis `nus_orbis.py`, Capital IQ). Stream documents into `corpus/downloads/`.
3. **Step 3: Proposition & Graph Construction**
   * Action: Deconstruct documents into `atomic_claims` via Propositionizer. Ingest entities and links into embedded property graph.
4. **Step 4: CIQ & Orbis Deep Enterprise Enrichment (Parallel SoCLaaS Agents)**
   * Action: Fan out multi-agent SoCLaaS workers (`qwen3.8:27b` at `xhigh`) partitioned across industry clusters to populate granular Products, Customers, Suppliers, and Competitors.
5. **Step 5: Dialectic Contradiction Extraction**
   * Action: Query claims where $P(A) \iff \neg P(B)$. Extract tensions (e.g. "Consensus asserts regionalization cuts lead times; empirical trade data shows port congestion adds 4.2 days net delay").
6. **Step 6: Multi-Hop BFS & Structural Hole Traversal**
   * Action: Radiate outward from case problem nodes. Identify non-obvious cross-industry bridges (e.g. applying airline revenue management yield algorithms to maritime refrigerated container slots).
7. **Step 7: Kinetic Action Feasibility Validation**
   * Action: Test candidate strategic recommendations against `KineticActionType` preconditions. Eliminate financially impossible or operationally non-viable proposals.
8. **Step 8: Issue Tree Structuring (`issue-tree` skill)**
   * Action: Assemble the validated paths into a MECE issue tree. Format stage titles strictly as `[question answered] ([brief answer])`.
9. **Step 9: Glance-Test & Deliverable Delivery (`glance-test`, `outline`, `deck` skills)**
   * Action: Verify horizontal and vertical logic. Draft topic sentences cut by half (SCR narrative). Render slides and models.

---

## 6. Implementation Roadmap

| Phase | Milestone | Deliverable | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1: Storage & Schemas** | Embedded SQLite property graph (`kg_nodes`, `kg_edges`) + Cypher/NetworkX | `corpus_synthesis/src/graph_db.py` | 100% Complete |
| **Phase 2: Propositionizer Pipeline** | Dense X Retrieval proposition extractor with condition metadata and polarity tags | `corpus_synthesis/src/propositionizer.py` | 100% Complete |
| **Phase 3: Exploration & Noise Control** | Adaptive subgraph extraction, hub-penalty formula, and trivial baseline pruning | `corpus_synthesis/src/exploration_engine.py` | 100% Complete |
| **Phase 4: Kinetic Action Engine** | Palantir AIP-style Action Type definitions, scoping equation, and validation suite | `corpus_synthesis/src/kinetic_ontology.py` | 100% Complete |
| **Phase 5: S&P CIQ & Orbis Ontology** | Deep product lines, enterprise customers, upstream suppliers, and private ownership | `corpus_synthesis/src/ciq_ontology.py` | 100% Complete |
| **Phase 6: Multi-Agent Enrichment** | Parallel SoCLaaS subagents populating full corporate graph relationships | `corpus_synthesis/src/orbis_ciq_enricher.py` | In Progress |
