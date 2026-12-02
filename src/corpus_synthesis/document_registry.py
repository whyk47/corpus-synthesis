#!/usr/bin/env python3
"""Document Registry Engine for Corpus Synthesis & Strategic Casing.

Manages the catalog of source documents (case booklets, exemplar finalist decks,
strategic casing skills, market studies, and company filings).

Database: corpus_synthesis/corpus_synthesis.db (SQLite)
"""

import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DB_PATH, HOME

SCHEMA = """
CREATE TABLE IF NOT EXISTS document_registry (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    doc_type TEXT NOT NULL CHECK(doc_type IN (
        'case_booklet', 'casing_skill', 'exemplar_deck', 'academic_paper',
        'market_report', 'financial_filing', 'standard'
    )),
    domain TEXT NOT NULL,
    origin_path TEXT NOT NULL,
    competition TEXT,
    company_subject TEXT,
    year INTEGER,
    file_format TEXT NOT NULL,
    file_sha256 TEXT,
    file_size_bytes INTEGER,
    extraction_status TEXT DEFAULT 'registered' CHECK(extraction_status IN (
        'registered', 'text_extracted', 'propositions_extracted', 'indexed', 'failed'
    )),
    metadata_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_doc_type ON document_registry(doc_type);
CREATE INDEX IF NOT EXISTS idx_doc_domain ON document_registry(domain);
CREATE INDEX IF NOT EXISTS idx_doc_company ON document_registry(company_subject);
CREATE INDEX IF NOT EXISTS idx_doc_status ON document_registry(extraction_status);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target_db = db_path or DB_PATH
    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def register_document(
    doc_id: str,
    title: str,
    doc_type: str,
    domain: str,
    origin_path: str,
    competition: Optional[str] = None,
    company_subject: Optional[str] = None,
    year: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> bool:
    init_db(db_path)
    file_path = Path(origin_path)
    if not file_path.is_absolute():
        file_path = HOME / file_path

    file_format = file_path.suffix.lstrip(".").lower() or "unknown"
    sha256_hash = None
    file_size = None

    if file_path.exists() and file_path.is_file():
        try:
            sha256_hash = compute_sha256(file_path)
            file_size = file_path.stat().st_size
        except Exception as e:
            sys.stderr.write(f"Warning: Failed hashing {file_path}: {e}\n")

    meta_str = json.dumps(metadata or {}, ensure_ascii=False)
    rel_path = str(file_path.relative_to(HOME)) if file_path.is_relative_to(HOME) else str(file_path)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO document_registry (
                doc_id, title, doc_type, domain, origin_path,
                competition, company_subject, year, file_format,
                file_sha256, file_size_bytes, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                title = excluded.title,
                doc_type = excluded.doc_type,
                domain = excluded.domain,
                origin_path = excluded.origin_path,
                competition = excluded.competition,
                company_subject = excluded.company_subject,
                year = excluded.year,
                file_format = excluded.file_format,
                file_sha256 = excluded.file_sha256,
                file_size_bytes = excluded.file_size_bytes,
                metadata_json = excluded.metadata_json
            """,
            (
                doc_id,
                title,
                doc_type,
                domain,
                rel_path,
                competition,
                company_subject,
                year,
                file_format,
                sha256_hash,
                file_size,
                meta_str,
            ),
        )
    return True


def seed_casing_skills(db_path: Optional[Path] = None) -> int:
    """Seeds Alfred's casing and analytical method skills into document_registry."""
    skills_dir = HOME / ".agents" / "skills"
    casing_skills = [
        ("orientation", "Working Brief & Trivial Baseline Filtering", "Strategic Problem Definition"),
        ("issue-tree", "MECE Issue-Tree Structuring & Causal Analysis", "Problem Structuring"),
        ("case-process", "Staged Case Competition 8-Gate Process", "Process Governance"),
        ("recommendation", "Targeted Strategic Recommendations & Implementation Funnels", "Solution Architecture"),
        ("financials", "Case Competition Financial Modelling & Driver Trees", "Quantitative Modeling"),
        ("deck", "Slide Construction & Native Presentation Architecture", "Visual Deliverable"),
        ("outline", "Topic Sentence SCR Formulation & Argument Synthesis", "Logic Structuring"),
        ("glance-test", "Vertical & Horizontal Understandability Verification", "Quality Assurance"),
        ("doctrine", "Alfred Analytical Operating Doctrine & Empirical Guardrails", "Epistemic Governance"),
        ("scripting", "Spoken Rehearsal & High-Impact Presentation Lines", "Verbal Delivery"),
        ("backlog-costing", "Scope-Driven Backlog Decomposition & Costing", "Execution Planning"),
        ("thinkcell", "Headless think-cell Chart Automation", "Visual Deliverable"),
        ("analysis", "Econometric, Regression & Driver Ranking Analysis", "Quantitative Modeling"),
        ("research", "Multi-Source Evidentiary Research & Paper Discovery", "Evidence Gathering"),
    ]

    count = 0
    for skill_name, title, category in casing_skills:
        skill_file = skills_dir / skill_name / "SKILL.md"
        if skill_file.exists():
            doc_id = f"skill-{skill_name}"
            register_document(
                doc_id=doc_id,
                title=f"Casing Skill: {skill_name} ({title})",
                doc_type="casing_skill",
                domain="strategic-methods",
                origin_path=str(skill_file),
                competition="Alfred Core Knowledge",
                company_subject="Methodology",
                year=2026,
                metadata={"category": category, "framework_level": "Operating Skill"},
                db_path=db_path,
            )
            count += 1
    return count


def seed_casing_exemplars(db_path: Optional[Path] = None) -> int:
    """Seeds exemplar competition case booklets and winning finalist decks."""
    exemplars_root = HOME / "casing" / "exemplars"
    count = 0

    # Scan CBS Global and Invitational cases
    cbs_root = exemplars_root / "cbs"
    if cbs_root.exists():
        for comp_type in ["GLOBAL", "Invitational"]:
            type_dir = cbs_root / comp_type
            if not type_dir.exists():
                continue
            for case_dir in type_dir.iterdir():
                if not case_dir.is_dir():
                    continue

                # Directory name pattern: e.g. "2021 - IKEA" or "2020 - Novo Nordisk"
                folder_name = case_dir.name
                year = None
                company = folder_name
                if " - " in folder_name:
                    parts = folder_name.split(" - ", 1)
                    if parts[0].isdigit():
                        year = int(parts[0])
                        company = parts[1].strip()

                # Case booklet
                case_pdf = case_dir / "Case.pdf"
                case_pptx = case_dir / "Case.pptx"
                booklet_file = case_pdf if case_pdf.exists() else (case_pptx if case_pptx.exists() else None)

                if booklet_file:
                    doc_id = f"casebook-cbs-{comp_type.lower()}-{year or 'x'}-{company.lower().replace(' ', '-')}"
                    register_document(
                        doc_id=doc_id,
                        title=f"CBS {comp_type} {year or ''} Case Brief: {company}",
                        doc_type="case_booklet",
                        domain="business-cases",
                        origin_path=str(booklet_file),
                        competition=f"CBS {comp_type}",
                        company_subject=company,
                        year=year,
                        metadata={"edition": comp_type, "track": "Official Case Booklet"},
                        db_path=db_path,
                    )
                    count += 1

                # Finalist winning decks (1st.pptx, 2nd.pptx, 3rd.pptx)
                for rank in ["1st", "2nd", "3rd"]:
                    deck_file = case_dir / f"{rank}.pptx"
                    if not deck_file.exists():
                        deck_file = case_dir / f"{rank}.pdf"

                    if deck_file.exists():
                        doc_id = f"deck-cbs-{comp_type.lower()}-{year or 'x'}-{company.lower().replace(' ', '-')}-{rank}"
                        register_document(
                            doc_id=doc_id,
                            title=f"CBS {comp_type} {year or ''} {rank} Place Deck: {company}",
                            doc_type="exemplar_deck",
                            domain="business-cases",
                            origin_path=str(deck_file),
                            competition=f"CBS {comp_type}",
                            company_subject=company,
                            year=year,
                            metadata={"rank": rank, "track": "Competition Finalist Presentation"},
                            db_path=db_path,
                        )
                        count += 1

    return count


def stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT count(*) FROM document_registry").fetchone()[0]
        by_type = dict(conn.execute("SELECT doc_type, count(*) FROM document_registry GROUP BY doc_type").fetchall())
        by_domain = dict(conn.execute("SELECT domain, count(*) FROM document_registry GROUP BY domain").fetchall())
        by_status = dict(conn.execute("SELECT extraction_status, count(*) FROM document_registry GROUP BY extraction_status").fetchall())
        total_bytes = conn.execute("SELECT sum(file_size_bytes) FROM document_registry WHERE file_size_bytes IS NOT NULL").fetchone()[0] or 0
    return {
        "total_documents": total,
        "by_type": by_type,
        "by_domain": by_domain,
        "by_status": by_status,
        "total_bytes": total_bytes,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Document Registry CLI for Corpus Synthesis")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("init", help="Initialize the database schema")
    subparsers.add_parser("seed", help="Seed casing skills and exemplar booklets")
    subparsers.add_parser("stats", help="Display document registry statistics")

    list_p = subparsers.add_parser("list", help="List registered documents")
    list_p.add_argument("--type", dest="doc_type", help="Filter by doc_type")
    list_p.add_argument("--limit", type=int, default=20, help="Max rows to return")

    args = parser.parse_args()

    if args.command == "init":
        init_db()
        print(f"Database schema initialized at {DB_PATH}")
    elif args.command == "seed":
        init_db()
        n_skills = seed_casing_skills()
        n_exemplars = seed_casing_exemplars()
        print(f"Seeded {n_skills} casing skills and {n_exemplars} competition exemplars/booklets.")
        print(json.dumps(stats(), indent=2))
    elif args.command == "stats":
        print(json.dumps(stats(), indent=2))
    elif args.command == "list":
        init_db()
        query = "SELECT doc_id, doc_type, company_subject, year, title, file_format, file_size_bytes FROM document_registry"
        params = []
        if args.doc_type:
            query += " WHERE doc_type = ?"
            params.append(args.doc_type)
        query += " ORDER BY year DESC, doc_id ASC LIMIT ?"
        params.append(args.limit)

        with get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            for r in rows:
                size_kb = (r["file_size_bytes"] or 0) / 1024
                print(f"[{r['doc_type']}] {r['doc_id']} | {r['company_subject'] or 'N/A'} ({r['year'] or 'N/A'}) - {r['title']} ({size_kb:.1f} KB)")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
