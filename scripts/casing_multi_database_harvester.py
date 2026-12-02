#!/usr/bin/env python3
"""Casing & Consulting Multi-Database Harvester.

Drives visible browser sessions over CDP (port 9226) across:
1. Euromonitor Passport (Market sizes, brand shares, country briefings)
2. EMIS Intelligence (Emerging market sector reports, country forecasts)
3. Dow Jones Factiva (Corporate strategy, trade press, executive disclosures)
4. Statista (Statistical dossiers, TAM forecasts)
5. NTU Library Primo VE (Peer-reviewed journals, ScienceDirect, IEEE, Wiley)
6. NUS Libraries Summon (ProQuest Summon, Springer Nature, ACM)
7. DR-NTU Dataverse (Institutional datasets, empirical replications)

Queries are constructed directly from canonical consulting deck archetypes
and casing skills (casing/catalog/, orientation, issue-tree, financials, recommendation).
Deduplicates against `corpus/corpus.db`, stores markdown in `corpus/downloads/`,
extracts atomic propositions (Dense X Retrieval), and populates `corpus_synthesis.db`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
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

config.require_adapters(["ntu_cdp", "primo", "statista", "summon", "passport", "emis", "factiva"])

import ntu_cdp as N
import primo as ntu_primo
import statista
import summon as nus_summon
import passport as euromonitor_passport
import emis as emis_db
import factiva as factiva_db
try:
    import dr_ntu
except ImportError:
    dr_ntu = None

try:
    import nus_ebsco
except ImportError:
    nus_ebsco = None

try:
    import nus_proquest
except ImportError:
    nus_proquest = None

from corpus_synthesis.frontier_expander import CorpusDownloader, RetrievedDocument, is_completely_unrelated
from corpus_synthesis.graph_db import PropertyGraphEngine
from corpus_synthesis.propositionizer import extract_propositions, normalize_entity, store_propositions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("casing_harvester")


# ---------------------------------------------------------------------------
# Casing Domains Derived from Consulting Decks & Slide Archetypes
# ---------------------------------------------------------------------------

MANIFEST_FILE = HERE / "casing_master_queries.json"

def load_casing_targets(manifest_path: Path = MANIFEST_FILE, filter_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Loads strategic casing targets from the master queries manifest."""
    if not manifest_path.exists():
        logger.warning(f"Manifest not found at {manifest_path}, fallback to defaults")
        return []
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if filter_ids:
        filter_set = set(filter_ids)
        data = [d for d in data if d.get("id") in filter_set or any(fid.lower() in d.get("id", "").lower() for fid in filter_ids)]
    # Ensure domain and sector are present
    for d in data:
        if "domain" not in d:
            d["domain"] = "business-cases"
        if "sector" not in d:
            d["sector"] = f"{d.get('company', 'Casing Company')} ({d.get('competition', 'Case Comp')})"
    return data

CASING_TARGETS = load_casing_targets()


class CasingMultiDatabaseHarvester:
    """Orchestrates comprehensive multi-database harvesting over visible Chrome."""

    def __init__(
        self,
        corpus_db: Path = CORPUS_DB,
        synthesis_db: Path = SYNTHESIS_DB,
        downloads_dir: Path = DOWNLOADS_DIR,
        cdp_port: int = 9226,
    ) -> None:
        self.corpus_db = corpus_db
        self.synthesis_db = synthesis_db
        self.downloads_dir = downloads_dir
        self.cdp_port = cdp_port
        self.downloader = CorpusDownloader(corpus_db_path=self.corpus_db, downloads_dir=self.downloads_dir)
        self.graph_engine = PropertyGraphEngine(self.synthesis_db)
        self.cdp = None
        self._init_cdp()

    def _init_cdp(self) -> None:
        try:
            if N.is_up(self.cdp_port):
                self.cdp = N.connect(self.cdp_port)
                logger.info(f"CDP connected on port {self.cdp_port} (Visible Chrome Active).")
        except Exception as e:
            logger.warning(f"Could not connect to CDP on port {self.cdp_port}: {e}")

    # --- 1. Euromonitor Passport ---
    def harvest_passport(self, query: str, domain: str = "business-cases", limit: int = 25) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not self.cdp:
            return docs
        try:
            class DummyArgs:
                def __init__(self, q: str):
                    self.query = q
                    self.pages = 1
                    self.page_size = limit
                    self.geo = None
                    self.report_class = None
                    self.category = None
                    self.date_from = None
                    self.date_to = None

            euromonitor_passport.on_portal(self.cdp)
            res = euromonitor_passport.search(self.cdp, DummyArgs(query), cats=["analysis"])
            records = (res.get("analysis") or {}).get("records") or []

            for r in records[:limit]:
                title = r.get("title") or "Euromonitor Passport Report"
                slug = self.downloader._slugify(f"passport-{title}")
                abstract = r.get("abstract") or f"Passport market intelligence covering {query}."
                pub_date = str(r.get("datePublished") or "2024")[:10]
                item_id = r.get("analysisId") or ""
                url = f"https://www.portal.euromonitor.com/analysis/tab/{item_id}" if item_id else "https://www.portal.euromonitor.com"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="passport_report",
                    domain=domain,
                    origin="euromonitor/passport",
                    author="Euromonitor International",
                    publisher="Passport Industry Intelligence",
                    published_date=pub_date,
                    url=url,
                    doi=None,
                    abstract=abstract,
                ))
            logger.info(f"Passport ('{query}'): harvested {len(docs)} market intelligence reports")
        except (Exception, SystemExit) as e:
            logger.warning(f"Passport harvesting error for '{query}': {e}; attempting to re-prime...")
            try:
                N.navigate(self.cdp, "https://libguides.ntu.edu.sg/passport", wait=15)
            except Exception:
                pass
        return docs

    # --- 2. EMIS Intelligence ---
    def harvest_emis(self, code: str, domain: str = "business-cases", rpp: int = 25) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not self.cdp:
            return docs
        try:
            emis_db.on_emis(self.cdp)
            res = emis_db.fetch_reports(self.cdp, code=code, rpp=rpp)
            records = res.get("search_results") or []

            for r in records[:rpp]:
                f = r.get("fields") or {}
                title = f.get("titl_en") or r.get("titlField") or "EMIS Sector Report"
                slug = self.downloader._slugify(f"emis-{title}")
                pub_info = f.get("pub") or {}
                pub_name = pub_info.get("name") or "EMIS Emerging Markets"
                pub_date = str(f.get("date") or "2024")[:10]
                doc_id = f.get("dcid") or r.get("_id") or ""
                url = f"https://www.emis.com/v2/app/embed-doc?dcid={doc_id}" if doc_id else "https://www.emis.com"
                abstract = f"EMIS industry report on sector {code} ({title}) published by {pub_name}."

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="emis_report",
                    domain=domain,
                    origin="emis/intelligence",
                    author=pub_name,
                    publisher="EMIS Intelligence",
                    published_date=pub_date,
                    url=url,
                    doi=None,
                    abstract=abstract,
                ))
            logger.info(f"EMIS (code '{code}'): harvested {len(docs)} sector research dossiers")
        except (Exception, SystemExit) as e:
            logger.warning(f"EMIS harvesting error for code '{code}': {e}")
        return docs

    # --- 3. Dow Jones Factiva ---
    def harvest_factiva(self, query: str, domain: str = "business-cases", limit: int = 25) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not self.cdp:
            return docs
        try:
            res = factiva_db.run_search(self.cdp, q=query, date="Last2Years", sort="relevance")
            rows = res.get("rows") or []

            for r in rows[:limit]:
                title = r.get("title") or "Factiva News Item"
                slug = self.downloader._slugify(f"factiva-{title}")
                source = r.get("source") or "Dow Jones Factiva"
                date_str = r.get("date") or "2024"
                acc = r.get("accession") or ""
                snippet = r.get("snippet") or f"Corporate news reporting on {query}."
                url = f"https://global.factiva.com/article?acc={acc}" if acc else "https://global.factiva.com"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="factiva_article",
                    domain=domain,
                    origin="dowjones/factiva",
                    author=source,
                    publisher="Dow Jones Factiva",
                    published_date=date_str,
                    url=url,
                    doi=None,
                    abstract=snippet,
                ))
            logger.info(f"Factiva ('{query}'): harvested {len(docs)} trade & corporate articles")
        except Exception as e:
            logger.warning(f"Factiva harvesting error for '{query}': {e}")
        return docs

    # --- 4. Statista ---
    def harvest_statista(self, query: str, domain: str = "business-cases", max_pages: int = 2) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not self.cdp:
            return docs
        try:
            for page in range(1, max_pages + 1):
                res = statista.fetch_serp(self.cdp, q=query, page=page)
                results = res.get("results") or []
                if not results:
                    break
                for r in results:
                    title = r.get("title") or "Statista Report"
                    slug = self.downloader._slugify(f"statista-{title}")
                    content_type = r.get("contentType") or "statistic"
                    date_val = r.get("released") or r.get("updated") or "2024"
                    desc = r.get("description") or f"Statista {content_type} covering {query}."
                    url_path = r.get("urlPath") or ""
                    canonical_url = f"https://www.statista.com{url_path}" if url_path.startswith("/") else (url_path or f"https://www.statista.com/search/?q={query}")

                    docs.append(RetrievedDocument(
                        source_id=None,
                        slug=slug,
                        title=title,
                        source_type="statista_report" if content_type == "report" else "statistic",
                        domain=domain,
                        origin="statista",
                        author="Statista Research Department",
                        publisher="Statista Industry Intelligence",
                        published_date=str(date_val)[:10],
                        url=canonical_url,
                        doi=None,
                        abstract=desc,
                    ))
                time.sleep(1)
            logger.info(f"Statista ('{query}'): harvested {len(docs)} statistical dossiers")
        except Exception as e:
            logger.warning(f"Statista harvesting error for '{query}': {e}")
        return docs

    # --- 5. NTU Primo VE ---
    def harvest_ntu_primo(self, query: str, domain: str = "business-cases", max_n: int = 30) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        try:
            results = ntu_primo.search(
                query=query,
                max_n=max_n,
                articles=True,
                peer_reviewed=True,
                year_from=2020,
                year_to=2026,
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
                    published_date=str(r.get("year", "2024")),
                    url=r.get("url") or (f"https://doi.org/{doi}" if doi else "https://ntu-sp.primo.exlibrisgroup.com"),
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NTU Primo ('{query}'): harvested {len(docs)} peer-reviewed papers")
        except Exception as e:
            logger.warning(f"NTU Primo harvesting error for '{query}': {e}")
        return docs

    # --- 6. NUS Summon ---
    def harvest_nus_summon(self, query: str, domain: str = "business-cases", max_n: int = 30) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        try:
            results = nus_summon.search(
                query=query,
                max_n=max_n,
                peer_reviewed=True,
                year_from=2020,
                year_to=2026,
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
                    published_date=str(r.get("year", "2024")),
                    url=r.get("url") or (f"https://doi.org/{doi}" if doi else "https://nus.summon.serialssolutions.com"),
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NUS Summon ('{query}'): harvested {len(docs)} peer-reviewed papers")
        except Exception as e:
            logger.warning(f"NUS Summon harvesting error for '{query}': {e}")
        return docs

    # --- 7. DR-NTU Dataverse ---
    def harvest_dr_ntu(self, query: str, domain: str = "business-cases", max_n: int = 15) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not dr_ntu:
            return docs
        try:
            results = dr_ntu.search_datasets(
                query=query,
                date_from=2020,
                date_to=2026,
                max_results=max_n,
            )
            raw_items = results.get("results", []) if isinstance(results, dict) else results
            for r in raw_items:
                if not isinstance(r, dict):
                    continue
                title = r.get("title") or r.get("name") or "Untitled Research Dataset"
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
                    published_date=str(r.get("year") or r.get("publication_date", "2024")),
                    url=r.get("url") or (f"https://doi.org/{doi}" if doi else "https://dr.ntu.edu.sg"),
                    doi=doi,
                    abstract=r.get("abstract") or r.get("description", ""),
                ))
            logger.info(f"DR-NTU ('{query}'): harvested {len(docs)} datasets")
        except Exception as e:
            logger.warning(f"DR-NTU harvesting error for '{query}': {e}")
        return docs

    # --- 8. NUS EBSCO Business Source Ultimate ---
    def harvest_nus_ebsco(self, query: str, domain: str = "business-cases", max_n: int = 15) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not nus_ebsco or not N.is_up(9227):
            return docs
        try:
            # Keep query clean and concise
            clean_q = " ".join(query.split()[:4])
            results = nus_ebsco.search(clean_q, max_n=max_n)
            for r in results:
                title = r.get("title") or "Untitled Business Report"
                slug = self.downloader._slugify(f"ebsco-{title}")
                authors = ", ".join(r.get("authors", [])) if isinstance(r.get("authors"), list) else str(r.get("authors", ""))
                meta = r.get("meta", {})
                doi = meta.get("doi")
                pub = meta.get("journal") or "EBSCO Business Source Ultimate (NUS)"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="academic_journal",
                    domain=domain,
                    origin="nus/ebsco",
                    author=authors,
                    publisher=pub,
                    published_date=str(r.get("year", "2024")),
                    url=r.get("url") or "https://research-ebsco-com.libproxy1.nus.edu.sg",
                    doi=doi,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NUS EBSCO ('{clean_q}'): harvested {len(docs)} academic & business papers")
        except Exception as e:
            logger.warning(f"NUS EBSCO harvesting error for '{query}': {e}")
        return docs

    # --- 9. NUS ProQuest One Business ---
    def harvest_nus_proquest(self, query: str, domain: str = "business-cases", max_n: int = 15) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []
        if not nus_proquest or not N.is_up(9227):
            return docs
        try:
            clean_q = " ".join(query.split()[:4])
            results = nus_proquest.search(clean_q, max_n=max_n)
            for r in results:
                title = r.get("title") or "Untitled ProQuest Document"
                slug = self.downloader._slugify(f"proquest-{title}")
                authors = ", ".join(r.get("authors", [])) if isinstance(r.get("authors"), list) else str(r.get("authors", ""))
                meta = r.get("meta", {})
                pub = meta.get("publication") or "ProQuest One Business (NUS)"

                docs.append(RetrievedDocument(
                    source_id=None,
                    slug=slug,
                    title=title,
                    source_type="proquest_report",
                    domain=domain,
                    origin="nus/proquest",
                    author=authors,
                    publisher=pub,
                    published_date=str(r.get("year", "2024")),
                    url=r.get("url") or "https://www-proquest-com.libproxy1.nus.edu.sg",
                    doi=None,
                    abstract=r.get("abstract", ""),
                ))
            logger.info(f"NUS ProQuest ('{clean_q}'): harvested {len(docs)} industry & trade reports")
        except Exception as e:
            logger.warning(f"NUS ProQuest harvesting error for '{query}': {e}")
        return docs

    # --- Ingestion Pipeline ---
    def ingest_documents(self, documents: List[RetrievedDocument]) -> Dict[str, int]:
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
                                entity_type="Company" if any(w in c.subject.lower() for w in ("carlsberg", "maersk", "ikea", "tsmc", "asml", "novo", "tesla", "toyota", "accenture", "palantir")) else "StrategicConcept",
                            )
                        except Exception:
                            pass
                    if len(o_id) > 5 and len(c.object) <= 50 and not is_completely_unrelated(c.object):
                        try:
                            self.graph_engine.add_node(
                                node_id=o_id,
                                canonical_name=c.object,
                                entity_type="Metric" if any(w in c.object.lower() for w in ("margin", "cost", "loss", "capacity", "rate", "yield", "latency", "takt", "revenue", "volume")) else "StrategicConcept",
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

    def run_harvest(self, targets: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        targets = targets or CASING_TARGETS
        start_t = time.time()
        print("\n" + "=" * 75)
        print("LAUNCHING CASING & CONSULTING MULTI-DATABASE RESEARCH HARVEST")
        print("Active Databases: Passport, EMIS, Factiva, Statista, Primo VE, Summon, DR-NTU, NUS EBSCO, NUS ProQuest")
        print(f"Casing Sectors:   {len(targets)} Strategic Domains")
        print("=" * 75)

        total_retrieved = 0
        total_new_docs = 0
        total_duplicates = 0
        total_new_claims = 0

        for idx, sec in enumerate(targets, 1):
            s_name = sec.get("sector") or f"{sec.get('company', 'Company')} ({sec.get('competition', 'Case')})"
            domain = sec.get("domain", "business-cases")
            print(f"\n[{idx:02d}/{len(targets)}] Harvesting Strategic Sector: {s_name}")

            sector_docs: List[RetrievedDocument] = []

            # 1. Euromonitor Passport
            if sec.get("passport_query"):
                p_docs = self.harvest_passport(sec["passport_query"], domain=domain, limit=20)
                sector_docs.extend(p_docs)

            # 2. EMIS Intelligence
            if sec.get("emis_code"):
                e_docs = self.harvest_emis(sec["emis_code"], domain=domain, rpp=20)
                sector_docs.extend(e_docs)

            # 3. Dow Jones Factiva
            if sec.get("factiva_query"):
                f_docs = self.harvest_factiva(sec["factiva_query"], domain=domain, limit=20)
                sector_docs.extend(f_docs)

            # 4. Statista
            if sec.get("statista_query"):
                s_docs = self.harvest_statista(sec["statista_query"], domain=domain, max_pages=2)
                sector_docs.extend(s_docs)

            # 5. NTU Primo VE
            if sec.get("primo_query"):
                primo_docs = self.harvest_ntu_primo(sec["primo_query"], domain=domain, max_n=30)
                sector_docs.extend(primo_docs)

            # 6. NUS Summon
            if sec.get("summon_query"):
                sum_docs = self.harvest_nus_summon(sec["summon_query"], domain=domain, max_n=30)
                sector_docs.extend(sum_docs)

            # 7. DR-NTU Dataverse
            if sec.get("dr_ntu_query"):
                dr_docs = self.harvest_dr_ntu(sec["dr_ntu_query"], domain=domain, max_n=15)
                sector_docs.extend(dr_docs)

            # 8. NUS EBSCO Business Source Ultimate
            ebsco_q = sec.get("summon_query") or sec.get("primo_query") or sec.get("company")
            if ebsco_q:
                eb_docs = self.harvest_nus_ebsco(ebsco_q, domain=domain, max_n=15)
                sector_docs.extend(eb_docs)

            # 9. NUS ProQuest One Business
            pq_q = sec.get("factiva_query") or sec.get("summon_query") or sec.get("company")
            if pq_q:
                pq_docs = self.harvest_nus_proquest(pq_q, domain=domain, max_n=15)
                sector_docs.extend(pq_docs)

            total_retrieved += len(sector_docs)
            res = self.ingest_documents(sector_docs)
            total_new_docs += res["new_docs"]
            total_duplicates += res["duplicates"]
            total_new_claims += res["new_claims"]

            print(f"    -> Retrieved:  {len(sector_docs)} sources (Passport: {len(p_docs) if 'p_docs' in locals() else 0}, EMIS: {len(e_docs) if 'e_docs' in locals() else 0}, Statista: {len(s_docs) if 's_docs' in locals() else 0}, Primo: {len(primo_docs) if 'primo_docs' in locals() else 0}, Summon: {len(sum_docs) if 'sum_docs' in locals() else 0}, EBSCO: {len(eb_docs) if 'eb_docs' in locals() else 0}, ProQuest: {len(pq_docs) if 'pq_docs' in locals() else 0})")
            print(f"    -> Persisted:  +{res['new_docs']} new containers | {res['duplicates']} duplicates linked")
            print(f"    -> Claims:     +{res['new_claims']} atomic propositions ingested into graph")

        elapsed = round(time.time() - start_t, 2)
        graph_stats = self.graph_engine.stats()

        summary = {
            "elapsed_seconds": elapsed,
            "sectors_harvested": len(targets),
            "total_documents_retrieved": total_retrieved,
            "total_new_documents_persisted": total_new_docs,
            "total_duplicates_linked": total_duplicates,
            "total_claims_ingested": total_new_claims,
            "final_graph_nodes": graph_stats.get("node_count", 0),
            "final_graph_edges": graph_stats.get("edge_count", 0),
        }
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest institutional research databases for casing targets.")
    parser.add_argument("--targets", nargs="*", help="Filter targets by ID or company substring (e.g. betagro agoda huhtamaki duolingo)")
    parser.add_argument("--manifest", type=str, default=str(MANIFEST_FILE), help="Path to master queries JSON manifest")
    args = parser.parse_args()

    targets = load_casing_targets(Path(args.manifest), filter_ids=args.targets)
    if not targets:
        print(f"No matching targets found in manifest {args.manifest} (filter={args.targets})")
        return

    harvester = CasingMultiDatabaseHarvester()
    summary = harvester.run_harvest(targets=targets)

    print("\n" + "=" * 75)
    print("CASING & CONSULTING MULTI-DATABASE HARVEST COMPLETED")
    print(f"  Duration:          {summary['elapsed_seconds']}s")
    print(f"  Sources Retrieved: {summary['total_documents_retrieved']} individual documents")
    print(f"  New Persisted:     {summary['total_new_documents_persisted']} full text containers")
    print(f"  Duplicates Linked: {summary['total_duplicates_linked']} sources verified")
    print(f"  Claims Extracted:  {summary['total_claims_ingested']} atomic propositions")
    print(f"  Graph Nodes:       {summary['final_graph_nodes']:,} nodes")
    print(f"  Graph Edges:       {summary['final_graph_edges']:,} edges")
    print("=" * 75)


if __name__ == "__main__":
    main()
