#!/usr/bin/env python3
"""Multi-Modal Document Text Extraction Pipeline (CS02).

Reads registered documents from the ``document_registry`` table in
``corpus_synthesis/corpus_synthesis.db`` where ``extraction_status = 'registered'``,
converts each source (PDF, PPTX, Markdown, plain text) to clean Markdown,
writes the result to ``corpus_synthesis/extractions/<doc_id>.md`` and updates
the registry row to ``text_extracted`` (or ``failed`` on error).

CLI:
    python -m corpus_synthesis.extractor extract --doc-id <doc_id>
    python -m corpus_synthesis.extractor batch --limit 10
    python -m corpus_synthesis.extractor stats
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import DB_PATH, EXTRACTIONS_DIR, HOME

#: suffix (lowercase, no dot) -> extractor name
SUPPORTED_FORMATS = ("pdf", "pptx", "md", "txt")

# pypdf logs warnings such as "EOF marker not found" to stderr on odd files.
logging.getLogger("pypdf").setLevel(logging.ERROR)

# A PDF that yields less total text than this is treated as a scan/image and
# flagged failed so downstream propositionisation does not ingest noise.
MIN_PDF_CHARS = 40


class ExtractionError(Exception):
    """Raised when a document cannot be converted to Markdown."""


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def resolve_source_path(origin_path: str) -> Path:
    """Resolve a registry origin_path (absolute, or relative to the workspace)."""
    p = Path(str(origin_path).replace("\\", "/"))
    if p.is_absolute():
        return p
    return HOME / p


def set_status(conn: sqlite3.Connection, doc_id: str, status: str) -> None:
    conn.execute(
        "UPDATE document_registry SET extraction_status = ? WHERE doc_id = ?",
        (status, doc_id),
    )
    conn.commit()


def registered_doc_ids(limit: int, db_path: Optional[Path] = None) -> List[str]:
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT doc_id FROM document_registry "
            "WHERE extraction_status = 'registered' ORDER BY doc_id LIMIT ?",
            (limit,),
        ).fetchall()
    return [r["doc_id"] for r in rows]


def get_stats(db_path: Optional[Path] = None) -> Dict[str, object]:
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT extraction_status, COUNT(*) AS n FROM document_registry "
            "GROUP BY extraction_status"
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM document_registry").fetchone()[0]
    by_status = {r["extraction_status"]: r["n"] for r in rows}
    return {
        "total_documents": total,
        "by_status": by_status,
        "pending_registered": by_status.get("registered", 0),
        "extractions_dir": str(EXTRACTIONS_DIR),
    }


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Trim trailing whitespace per line and collapse 3+ blank lines."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _esc_cell(cell: str) -> str:
    return cell.replace("\n", " ").replace("|", "\\|").strip()


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _extract_pdf_with_pypdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        pages.append(f"## Page {i}\n\n{text if text else '_(no text extracted)_'}")
    body = "\n\n".join(pages)
    if len(body.replace("_(no text extracted)_", "")) < MIN_PDF_CHARS:
        raise ExtractionError("no extractable text (scanned or image-only PDF?)")
    return body


def _extract_pdf_with_pdfplumber(path: Path) -> str:
    import pdfplumber  # optional dependency

    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = (page.extract_text() or "").strip()
            pages.append(f"## Page {i}\n\n{text if text else '_(no text extracted)_'}")
    return "\n\n".join(pages)


def extract_pdf(path: Path) -> str:
    """Extract PDF text structured by page.

    Chain: pypdf -> pdfplumber (if installed) -> fallback read. The fallback
    read only applies to non-PDF files that merely carry a .pdf extension;
    a genuine %PDF container that no parser can read is a scanned/image-only
    document and is flagged failed rather than dumped as binary noise.
    """
    raw = path.read_bytes()
    is_pdf_container = raw[:4] == b"%PDF"
    errors: List[str] = []
    for extractor in (_extract_pdf_with_pypdf, _extract_pdf_with_pdfplumber):
        try:
            return extractor(path)
        except Exception as exc:  # noqa: BLE001 - fallback chain by design
            errors.append(f"{extractor.__name__}: {exc}")
    if is_pdf_container:
        raise ExtractionError(
            "no extractable text (scanned, image-only or unparseable PDF): "
            + "; ".join(errors)
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


# ---------------------------------------------------------------------------
# PPTX extraction
# ---------------------------------------------------------------------------

def _text_frame_text(tf) -> str:
    paragraphs = []
    for para in tf.paragraphs:
        line = "".join(run.text for run in para.runs)
        if not line.strip() and not paragraphs:
            continue
        paragraphs.append(line)
    # drop trailing blank lines
    while paragraphs and not paragraphs[-1].strip():
        paragraphs.pop()
    return "\n".join(p for p in paragraphs).strip()


def _render_table(table) -> str:
    rows = []
    for row in table.rows:
        rows.append([_esc_cell(c.text) for c in row.cells])
    if not rows or all(not any(r) for r in rows):
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |",
           "| " + " | ".join("---" for _ in rows[0]) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _iter_shapes(shapes):
    """Yield shapes, recursing into groups."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        yield shape
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)


def _slide_to_markdown(slide, index: int) -> str:
    title = ""
    title_id = None
    if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
        title = _text_frame_text(slide.shapes.title.text_frame)
        title_id = slide.shapes.title.shape_id
    if not title:
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame:
                title = _text_frame_text(shape.text_frame)
                if title:
                    break

    parts = [f"## Slide {index}: {title or 'Untitled'}"]
    for shape in _iter_shapes(slide.shapes):
        if shape.shape_id == title_id:
            continue
        if getattr(shape, "has_table", False) and shape.has_table:
            table_md = _render_table(shape.table)
            if table_md:
                parts.append(table_md)
        elif shape.has_text_frame:
            text = _text_frame_text(shape.text_frame)
            if text:
                parts.append(text)
    if slide.has_notes_slide:
        notes = _text_frame_text(slide.notes_slide.notes_text_frame)
        if notes:
            parts.append("**Notes:**\n" + notes)
    return "\n\n".join(parts)


def _extract_pptx_with_pptxlib(path: Path) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    if not prs.slides:
        raise ExtractionError("presentation has no slides")
    return "\n\n".join(
        _slide_to_markdown(slide, i) for i, slide in enumerate(prs.slides, 1)
    )


def _extract_pptx_fallback(path: Path) -> str:
    """Zip/XML fallback when python-pptx is unavailable: pulls <a:t> runs per
    slide in slide-number order."""
    import zipfile

    with zipfile.ZipFile(str(path)) as z:
        slides = [n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
        slides.sort(key=lambda n: int(re.search(r"slide(\d+)\.xml", n).group(1)))
        if not slides:
            raise ExtractionError("no slides found in PPTX archive")
        blocks = []
        for i, name in enumerate(slides, 1):
            xml = z.read(name).decode("utf-8", errors="replace")
            texts = re.findall(r"<a:t>(.*?)</a:t>", xml, re.S)
            text = "\n".join(t.strip() for t in texts if t.strip())
            blocks.append(f"## Slide {i}: Untitled\n\n{text or '_(no text extracted)_'}")
        return "\n\n".join(blocks)


def extract_pptx(path: Path) -> str:
    """Extract PPTX slides (title, body shapes, tables, notes) as Markdown."""
    last_err: Optional[Exception] = None
    for extractor in (_extract_pptx_with_pptxlib, _extract_pptx_fallback):
        try:
            return extractor(path)
        except Exception as exc:  # noqa: BLE001 - fallback chain by design
            last_err = exc
    raise ExtractionError(f"could not extract PPTX: {last_err}") from last_err


# ---------------------------------------------------------------------------
# Plain text formats
# ---------------------------------------------------------------------------

def extract_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


EXTRACTORS = {
    "pdf": extract_pdf,
    "pptx": extract_pptx,
    "md": extract_text_file,
    "txt": extract_text_file,
}


def detect_format(path: Path) -> Optional[str]:
    suffix = path.suffix.lstrip(".").lower()
    return suffix if suffix in SUPPORTED_FORMATS else None


# ---------------------------------------------------------------------------
# Document-level pipeline
# ---------------------------------------------------------------------------

def build_document_markdown(row: sqlite3.Row, fmt: str, content: str) -> str:
    header = [
        f"# {row['title']}",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| doc_id | {row['doc_id']} |",
        f"| doc_type | {row['doc_type']} |",
        f"| format | {fmt} |",
        f"| source | {row['origin_path']} |",
        "",
        "---",
        "",
    ]
    return "\n".join(header) + _clean_text(content) + "\n"


def extract_document(
    doc_id: str,
    db_path: Optional[Path] = None,
    extractions_dir: Optional[Path] = None,
) -> Path:
    """Extract one registered document; write Markdown; update registry status.

    Returns the output path. Raises KeyError for unknown doc_id and
    ExtractionError (after marking the row 'failed') for unreadable sources.
    """
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM document_registry WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"doc_id not found in registry: {doc_id}")

        source = resolve_source_path(row["origin_path"])
        fmt = detect_format(source) or (row["file_format"] or "").lower()
        extractor = EXTRACTORS.get(fmt)

        try:
            if not source.exists():
                raise ExtractionError(f"source file missing: {source}")
            if extractor is None:
                raise ExtractionError(f"unsupported file format: {fmt!r}")
            content = extractor(source)
        except Exception as exc:
            set_status(conn, doc_id, "failed")
            raise ExtractionError(f"{doc_id}: {exc}") from exc

        out_dir = Path(extractions_dir) if extractions_dir else EXTRACTIONS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{doc_id}.md"
        out_path.write_text(
            build_document_markdown(row, fmt, content), encoding="utf-8"
        )
        set_status(conn, doc_id, "text_extracted")
    finally:
        conn.close()
    return out_path


def extract_batch(
    limit: int = 10,
    db_path: Optional[Path] = None,
    extractions_dir: Optional[Path] = None,
) -> Dict[str, List[Tuple[str, str]]]:
    """Process up to ``limit`` registered documents; per-doc failures do not
    abort the batch (the row is marked 'failed' and processing continues)."""
    results: Dict[str, List[Tuple[str, str]]] = {"ok": [], "failed": []}
    for doc_id in registered_doc_ids(limit, db_path):
        try:
            out = extract_document(doc_id, db_path, extractions_dir)
            results["ok"].append((doc_id, str(out)))
            print(f"[ok]     {doc_id} -> {out.name}")
        except Exception as exc:  # noqa: BLE001 - batch must keep going
            results["failed"].append((doc_id, str(exc)))
            print(f"[failed] {doc_id}: {exc}", file=sys.stderr)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Multi-modal document text extraction pipeline (CS02)"
    )
    parser.add_argument("--db", type=Path, default=None,
                        help=f"SQLite path (default: {DB_PATH})")
    sub = parser.add_subparsers(dest="command")

    p_extract = sub.add_parser("extract", help="Extract one registered document")
    p_extract.add_argument("--doc-id", required=True, help="doc_id in document_registry")
    p_extract.add_argument("--outdir", type=Path, default=None,
                           help=f"Output directory (default: {EXTRACTIONS_DIR})")

    p_batch = sub.add_parser("batch", help="Extract a batch of registered documents")
    p_batch.add_argument("--limit", type=int, default=10,
                         help="Max documents to process (default: 10)")
    p_batch.add_argument("--outdir", type=Path, default=None,
                         help=f"Output directory (default: {EXTRACTIONS_DIR})")

    sub.add_parser("stats", help="Show registry extraction statistics")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "stats":
        print(json.dumps(get_stats(args.db), indent=2))
        return 0
    if args.command == "extract":
        try:
            out = extract_document(args.doc_id, args.db, args.outdir)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        except ExtractionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"[ok] {args.doc_id} -> {out}")
        return 0
    if args.command == "batch":
        results = extract_batch(args.limit, args.db, args.outdir)
        print(f"batch done: {len(results['ok'])} ok, {len(results['failed'])} failed")
        return 0 if not results["failed"] else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
