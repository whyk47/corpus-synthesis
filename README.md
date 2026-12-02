# Corpus Synthesis

A research prototype that turns case-study text into a small knowledge graph, then explores it to draft strategy case material.

![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)
![Python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)

> **Read [Limitations](#limitations) before you use any output.** Much of the synthesis step is rules and templates. Some report text is fixed and does not come from your data.

## Why

Strategy case work needs facts from many documents, links between those facts, and a clear view of where sources disagree. A folder of notes does not show those links. This project tests whether a local graph can help: it stores claims and relationships in SQLite, loads them into NetworkX, and queries them from a command line.

## Features

- **Atomic claims.** A regex parser splits text into subject, predicate and object records, with a condition and a polarity. You can supply your own LLM client through the Python API.
- **Contradiction checks.** Rules over synonym and antonym predicates flag claim pairs that disagree.
- **Property graph.** SQLite tables with a fixed set of entity and relationship types, loaded into NetworkX for path search and PageRank.
- **Query-centred exploration.** Ego-network subgraphs, Personalized PageRank from seed entities, and a search for structural holes.
- **Entity classification.** A name list, a TF-IDF similarity classifier, and an optional external LLM backend.
- **Action rules.** Pydantic schemas for business actions, with precondition checks and a multi-year state simulation.
- **Drafting.** A three-stage issue-tree template and a Markdown dossier builder.
- **Document extraction.** Text from PDF, PowerPoint and HTML files that a local registry lists.

## Architecture

Arrows mean "imports or calls".

```mermaid
flowchart LR
    CLI[cli] --> EXT[extractor]
    CLI --> PROP[propositionizer]
    CLI --> GDB[graph_db]
    CLI --> EXP[exploration_engine]
    CLI --> TREE[issue_tree_generator]
    CLI --> SYN[casing_synthesizer]
    CLI --> FRO[frontier_expander]

    SYN --> PROP
    SYN --> GDB
    SYN --> EXP
    SYN --> TREE
    SYN --> ANA[analogy_mapper]
    SYN --> SIM[action_simulator]
    SYN --> KIN[kinetic_ontology]
    SIM --> KIN

    PROP --> CLS[entity_classifier]
    CLS -. entity types .-> GDB

    FRO --> EXP
    FRO --> GDB
    FRO --> CLS
    FRO --> PROP
    FRO -. imported when used .-> RES[soclaas_researcher]

    ENR[orbis_ciq_enricher] --> GDB

    GDB --> DB[(SQLite file)]
    PROP --> DB
```

Not shown: `config` (paths from environment variables), `document_registry` (the table that `extractor` reads), and `ciq_ontology` (a standalone HTML-to-triples parser that no other module imports). No other module imports `orbis_ciq_enricher`.

## Install

You need Python 3.10 or later and Git.

```bash
git clone https://github.com/whyk47/corpus-synthesis.git
cd corpus-synthesis
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

For the optional `pdfplumber` PDF backend, install `".[dev,pdf]"`.

## Quickstart

The demo uses invented data about a fictional company. It writes to a temporary database. It needs no network, no API key and no private data.

```bash
python examples/synthetic_demo.py
```

It runs six steps:

1. Parse two invented sources into atomic claims.
2. Check the claims for contradictions.
3. Build a small graph by hand and take a two-hop subgraph.
4. Rank the nodes with Personalized PageRank.
5. Run two actions through the rule-based simulator.
6. Print the stage titles from the issue-tree template.

The demo builds its graph by hand. It does not show automatic graph construction from text. Step 6 shows a fixed template (see [Limitations](#limitations)). The demo does not call the dossier synthesiser, because that step adds fixed text.

See the source in [examples/synthetic_demo.py](examples/synthetic_demo.py).

### Retrieved subgraphs

`QuerySubgraphExplorer` returns the neighbourhood of a seed entity. The pictures below come from the invented Northwind Chill graph. Greyed nodes fall outside the retrieved subgraph. The seed has the thick outline.

![Subgraph around Northwind Chill at one hop and two hops](docs/images/subgraph-hops.png)

Personalized PageRank from the same seed ranks the nearby nodes. Node size and the number inside show the score.

![Personalized PageRank scores from Northwind Chill](docs/images/subgraph-pagerank.png)

Regenerate both with `pip install -e ".[viz]"` and `python examples/render_subgraphs.py`.

## CLI reference

Run `corpus-synthesis <command>` or `python -m corpus_synthesis <command>`. The global `--db PATH` option goes **before** the command. Use `--help` on any command for its options.

| Command | Purpose | Options |
|---|---|---|
| `stats` | Show table counts. Fails if the database does not exist. | none |
| `extract` | Extract text from registered documents to Markdown. | `--limit` |
| `ingest-claims` | Parse claims from extracted Markdown into the database and graph. Reads only the first 8,000 characters of each file. | `--extractions`, `--limit` |
| `explore` | Explore the graph around seed entities. | `--seeds` (required, comma-separated), `--hops` (default 2) |
| `tree` | Print an issue tree from the template. | `--company`, `--question` (both required) |
| `synthesize` | Build a Markdown case dossier. | `--company`, `--question` (required), `--industry`, `--output` |
| `research-task` | Run one external search task. | `--query`, `--channel` (required: `consensus`, `ntu_library`, `nus_library`, `verified_web`), `--domain`, `--limit`, `--output`, `--corpus-db` |
| `expand-frontier` | Pick weakly connected graph areas and run searches on them. | `--iterations`, `--docs-per-query`, `--corpus-db`, `--temperature`, `--parallel`, `--use-codex` |

`research-task` and `expand-frontier` use the network. Some channels need services, accounts or adapters that this repository does not include.

Some modules also have their own command line, for example `python -m corpus_synthesis.document_registry --help` (`init`, `seed`, `stats`, `list`).

## Configuration

All settings are environment variables. The package does **not** load `.env` files. [.env.example](.env.example) lists the names; export them with your shell or your own tool.

| Variable | Default | Purpose |
|---|---|---|
| `CORPUS_SYNTHESIS_HOME` | current directory | Workspace folder for all the paths below |
| `CORPUS_SYNTHESIS_DB` | `<home>/corpus_synthesis.db` | Graph and claims database |
| `CORPUS_SYNTHESIS_EXTRACTIONS_DIR` | `<home>/extractions` | Extracted Markdown |
| `CORPUS_SYNTHESIS_CORPUS_DIR` | `<home>/corpus` | Downloaded corpus and its index |
| `CORPUS_SYNTHESIS_ADAPTERS_DIR` | unset | Folder with external database adapters. Python imports code from it, so use only a folder that you trust. |
| `CONSENSUS_API_KEY` | unset | Consensus search |
| `SOCLAAS_TOKEN` | unset | Token for the LLM endpoint that `orbis_ciq_enricher` calls (a National University of Singapore service) |
| `SOCLAAS_INSECURE_TLS` | unset | Set to `1` to turn off TLS certificate checks for that endpoint. Not recommended. |

## Project structure

```text
src/corpus_synthesis/   the installable package
tests/                  pytest suite
examples/               offline demo on invented data
scripts/                one-off research campaigns (see scripts/README.md)
deliverables/           case dossiers and briefs from the author's own work (not verified)
docs/                   original design proposal
.github/workflows/      CI definition
```

[scripts/README.md](scripts/README.md) explains which scripts need private adapters. Read it before you run one.

## Testing

```bash
python -m pytest
```

A test that depends on a private local file skips when the file is absent. This README does not report a test result. Check the CI run or run the suite yourself. Tests do not cover `scripts/`.

## Limitations

This is a prototype. Do not treat its output as research or advice.

**Fixed text in reports**

- The issue tree is a template with three fixed stages. Its answers and mechanisms describe a cold-chain logistics case, whatever question you ask. It sets `is_mece` to `True` without checking whether the branches are mutually exclusive or collectively exhaustive.
- When the data gives no result, the dossier synthesiser inserts fixed content. This includes a "Capacity Expansion" tension, two cross-industry analogies with fixed scores (semiconductors and commercial aviation), generic situation, complication and resolution sentences, a cold-chain headline, and an "Operating margins expand by 350 basis points" statement. The analogies and figures are not findings.
- The synthesiser also uses default inputs when you give none: the industry "Consumer Goods", a baseline financial state and two default actions. The dossier heading "Verified Institutional Provenance" does not mean that anything was verified. It can show a placeholder such as "Official Disclosure".

**Known defects**

- `casing_synthesizer` calls `identify_structural_holes(seed_entity_ids=...)`, but the parameter is `seed_entities`. A broad exception handler hides the error, so structural-hole results never reach analogy discovery.
- `analogy_mapper` tries to import `GraphMatcher` from `scipy.sparse.csgraph`. SciPy does not appear to provide it, so the VF2 matching path is probably never used. This is not confirmed.

**Heuristics and simulation**

- The default claim parser uses regular expressions and a fixed verb list. It gives every claim a confidence of 1.0. That number does not measure accuracy.
- Contradiction checks compare predicate lists and read at most 5,000 claims.
- `ingest-claims` maps unknown predicates to `accelerates` or `bottlenecks` by polarity, and guesses entity types from substrings.
- The "digital twin" is a Python dictionary that rules change. It is not calibrated against any real company.
- The action schemas and docstrings use "Palantir AIP-style" to mean *inspired by*. This project has no link with Palantir and uses none of its software.

**Data provenance**

- `orbis_ciq_enricher` asks a language model to **generate** relationship triples and labels them with the source "S&P Capital IQ / Orbis". It does not query either database. Treat these edges as unverified model output.
- `ciq_ontology` parses HTML files that you supply. It does not connect to Capital IQ.
- The frontier expander's `verified_web` channel calls the same search as the NTU library channel, and the Consensus channel falls back to it. Its "download" step writes a metadata and abstract stub, not the source document. The label "Licensed/verified empirical container" in that stub is not a check. "Parallel subagents" means a thread pool by default, and a dispatcher failure falls back to sequential runs without a clear error.
- Files in `deliverables/` are drafts from the author's own work. Do not rely on their facts or figures.

**Security and legal**

- `soclaas_researcher` places search queries in the brief of an external coding agent that runs with automatic approval and network access. Text that you do not control could steer that agent. The `soclaas` entity-classifier backend also sends document text to an external agent. The default `hybrid` and `local` backends do not.
- Licensed databases have terms of use. Many do not permit automated access or text and data mining. Get permission before you automate one.

## Design notes and references

- [docs/architecture-design-proposal.md](docs/architecture-design-proposal.md) is the original design proposal. It describes tools that this code does not use.
- The claim format is inspired by *Dense X Retrieval: What Retrieval Granularity Should We Use?* (Chen et al., 2023, [arXiv:2312.06648](https://arxiv.org/abs/2312.06648)). That paper uses a trained model to produce propositions and evaluates them for retrieval. This project uses a regex parser by default, does no dense retrieval, and has not reproduced the paper's results.
- The explorer applies Personalized PageRank to a query-centred subgraph through [NetworkX](https://networkx.org/). The code does not use the `fast-graphrag` library, Microsoft GraphRAG, LightRAG, RAPTOR, Graphiti, Kuzu, LinkML or text embeddings.
- Other libraries: [scikit-learn](https://scikit-learn.org/) (TF-IDF and cosine similarity), [Pydantic](https://docs.pydantic.dev/) (schemas), [pypdf](https://pypdf.readthedocs.io/), [python-pptx](https://python-pptx.readthedocs.io/) and [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/) (extraction).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[MIT](LICENSE). Copyright (c) 2026 Yen Kit Chow. The licence covers the code in this repository. It does not grant any right to third-party names, data or case material that the repository mentions.
