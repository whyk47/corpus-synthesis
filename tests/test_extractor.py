#!/usr/bin/env python3
"""Unit tests for the multi-modal document text extraction pipeline (CS02).

Covers:
1. Format detection and text normalisation helpers.
2. PDF extraction (reportlab-generated 2-page fixture, page structure,
   corrupt-PDF failure path, plain-text-in-.pdf fallback read).
3. PPTX extraction (python-pptx fixture with title, body, table and notes,
   plus the zip/XML fallback).
4. Markdown / plain-text passthrough.
5. Registry integration: status transitions ('registered' -> 'text_extracted'
   -> 'failed'), batch behaviour, and the CLI (extract / batch / stats).

All tests run against temporary SQLite databases and temporary source files;
the production corpus_synthesis.db is never touched.
"""

import contextlib
import gc
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from corpus_synthesis import extractor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_registry(db_path: Path) -> None:
    """Create a document_registry matching the production schema."""
    import corpus_synthesis.document_registry as dr  # type: ignore
    conn = sqlite3.connect(str(db_path))
    conn.executescript(dr.SCHEMA)
    conn.close()


def _add_doc(db_path: Path, doc_id: str, title: str, doc_type: str,
             origin_path: Path, fmt: str,
             status: str = "registered") -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO document_registry "
        "(doc_id, title, doc_type, domain, origin_path, file_format, extraction_status) "
        "VALUES (?, ?, ?, 'business-cases', ?, ?, ?)",
        (doc_id, title, doc_type, str(origin_path), fmt, status),
    )
    conn.commit()
    conn.close()


def _status(db_path: Path, doc_id: str) -> str:
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT extraction_status FROM document_registry WHERE doc_id = ?",
        (doc_id,),
    ).fetchone()
    conn.close()
    return row[0]


def _make_pdf(path: Path) -> None:
    from reportlab.pdfgen import canvas as canvas_mod

    c = canvas_mod.Canvas(str(path))
    c.drawString(72, 720, "PAGE ONE: Carlsberg market overview")
    c.drawString(72, 700, "Revenue grew 12 percent in 2018.")
    c.showPage()
    c.drawString(72, 720, "PAGE TWO: the case question")
    c.drawString(72, 700, "Recommend a pricing strategy for 2025.")
    c.showPage()
    c.save()


def _make_pptx(path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    # Slide 1: title + body + table + notes
    s1 = prs.slides.add_slide(prs.slide_layouts[5])  # Title Only
    s1.shapes.title.text = "Carlsberg Growth Strategy"
    tb = s1.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(8), Inches(2))
    tb.text_frame.text = "Body point one"
    tb.text_frame.add_paragraph().text = "Body point two"
    table = s1.shapes.add_table(2, 2, Inches(0.5), Inches(4),
                                Inches(4), Inches(1.5)).table
    table.cell(0, 0).text = "Year"
    table.cell(0, 1).text = "Revenue"
    table.cell(1, 0). text = "2018"
    table.cell(1, 1).text = "30.2 bn"
    s1.notes_slide.notes_text_frame.text = "Emphasise the pipeline story."

    # Slide 2: blank layout, no title placeholder, plain textbox + group
    s2 = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
    s2.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(6), Inches(1)) \
        .text_frame.text = "Recommendation"
    grp = s2.shapes.add_group_shape()
    grp.shapes.add_textbox(0, 0, 100, 100).text_frame.text = "inside group"
    prs.save(str(path))


class BaseTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp.name)
        self.db = self.root / "test_registry.db"
        self.outdir = self.root / "extractions"
        self.src = self.root / "sources"
        self.src.mkdir(parents=True)
        _make_registry(self.db)

    def tearDown(self):
        gc.collect()
        self.temp.cleanup()


# ---------------------------------------------------------------------------
# 1. Helpers
# ---------------------------------------------------------------------------

class TestHelpers(unittest.TestCase):
    def test_detect_format(self):
        self.assertEqual(extractor.detect_format(Path("a.PDF")), "pdf")
        self.assertEqual(extractor.detect_format(Path("a.pptx")), "pptx")
        self.assertEqual(extractor.detect_format(Path("a.md")), "md")
        self.assertEqual(extractor.detect_format(Path("a.txt")), "txt")
        self.assertIsNone(extractor.detect_format(Path("a.docx")))
        self.assertIsNone(extractor.detect_format(Path("noext")))

    def test_clean_text_collapses_blanks_and_rstrips(self):
        self.assertEqual(
            extractor._clean_text("a  \n\n\n\n\nb"),
            "a\n\nb",
        )

    def test_resolve_source_path_relative_and_absolute(self):
        abs_path = Path(tempfile.gettempdir()).resolve() / "data" / "x.pdf"
        self.assertEqual(extractor.resolve_source_path(str(abs_path)), abs_path)
        rel = extractor.resolve_source_path("casing\\a\\b.pdf")
        self.assertTrue(rel.is_absolute())
        self.assertIn(rel, [extractor.HOME / "casing/a/b.pdf"])


# ---------------------------------------------------------------------------
# 2. PDF
# ---------------------------------------------------------------------------

class TestPdfExtraction(BaseTestCase):
    def test_pdf_page_structure_and_content(self):
        pdf = self.src / "case.pdf"
        _make_pdf(pdf)
        _add_doc(self.db, "pdf-1", "Test Case", "case_booklet", pdf, "pdf")

        out = extractor.extract_document(
            "pdf-1", db_path=self.db, extractions_dir=self.outdir
        )
        text = out.read_text(encoding="utf-8")
        self.assertTrue(out.name == "pdf-1.md")
        self.assertIn("# Test Case", text)
        self.assertIn("## Page 1", text)
        self.assertIn("## Page 2", text)
        self.assertIn("Carlsberg market overview", text)
        self.assertIn("Recommend a pricing strategy", text)
        self.assertIn("| doc_id | pdf-1 |", text)
        self.assertEqual(_status(self.db, "pdf-1"), "text_extracted")

    def test_corrupt_pdf_marks_failed(self):
        pdf = self.src / "bad.pdf"
        pdf.write_bytes(b"%PDF-1.4 garbage \x00\xff\xfe not a pdf")
        _add_doc(self.db, "pdf-bad", "Bad Case", "case_booklet", pdf, "pdf")

        with self.assertRaises(extractor.ExtractionError):
            extractor.extract_document(
                "pdf-bad", db_path=self.db, extractions_dir=self.outdir
            )
        self.assertEqual(_status(self.db, "pdf-bad"), "failed")
        self.assertFalse((self.outdir / "pdf-bad.md").exists())

    def test_plain_text_pdf_fallback_read(self):
        pdf = self.src / "plain.pdf"
        pdf.write_text("Just plain text with a .pdf extension.", encoding="utf-8")
        _add_doc(self.db, "pdf-plain", "Plain Case", "case_booklet", pdf, "pdf")

        out = extractor.extract_document(
            "pdf-plain", db_path=self.db, extractions_dir=self.outdir
        )
        text = out.read_text(encoding="utf-8")
        self.assertIn("Just plain text", text)
        self.assertEqual(_status(self.db, "pdf-plain"), "text_extracted")


# ---------------------------------------------------------------------------
# 3. PPTX
# ---------------------------------------------------------------------------

class TestPptxExtraction(BaseTestCase):
    def test_pptx_slides_tables_and_notes(self):
        pptx = self.src / "deck.pptx"
        _make_pptx(pptx)
        _add_doc(self.db, "deck-1", "Test Deck", "exemplar_deck", pptx, "pptx")

        out = extractor.extract_document(
            "deck-1", db_path=self.db, extractions_dir=self.outdir
        )
        text = out.read_text(encoding="utf-8")
        self.assertIn("## Slide 1: Carlsberg Growth Strategy", text)
        self.assertIn("## Slide 2: Recommendation", text)
        self.assertIn("Body point one", text)
        self.assertIn("Body point two", text)
        self.assertIn("| Year | Revenue |", text)
        self.assertIn("| --- | --- |", text)
        self.assertIn("| 2018 | 30.2 bn |", text)
        self.assertIn("**Notes:**", text)
        self.assertIn("pipeline story", text)
        self.assertIn("inside group", text)
        self.assertEqual(_status(self.db, "deck-1"), "text_extracted")

    def test_pptx_zip_fallback(self):
        pptx = self.src / "deck2.pptx"
        _make_pptx(pptx)
        text = extractor._extract_pptx_fallback(pptx)
        self.assertIn("## Slide 1: Untitled", text)
        self.assertIn("## Slide 2: Untitled", text)
        self.assertIn("Carlsberg Growth Strategy", text)

    def test_corrupt_pptx_marks_failed(self):
        pptx = self.src / "bad.pptx"
        pptx.write_bytes(b"PK\x03\x04 not really a zip of slides")
        _add_doc(self.db, "deck-bad", "Bad Deck", "exemplar_deck", pptx, "pptx")

        with self.assertRaises(extractor.ExtractionError):
            extractor.extract_document(
                "deck-bad", db_path=self.db, extractions_dir=self.outdir
            )
        self.assertEqual(_status(self.db, "deck-bad"), "failed")


# ---------------------------------------------------------------------------
# 4. md / txt
# ---------------------------------------------------------------------------

class TestTextFormats(BaseTestCase):
    def test_markdown_passthrough(self):
        md = self.src / "skill.md"
        md.write_text("# Orientation\n\nWorking brief content.", encoding="utf-8")
        _add_doc(self.db, "md-1", "Test Skill", "casing_skill", md, "md")

        out = extractor.extract_document(
            "md-1", db_path=self.db, extractions_dir=self.outdir
        )
        text = out.read_text(encoding="utf-8")
        self.assertIn("# Test Skill", text)
        self.assertIn("Working brief content.", text)
        self.assertEqual(_status(self.db, "md-1"), "text_extracted")

    def test_txt_passthrough(self):
        txt = self.src / "notes.txt"
        txt.write_text("line one\nline two", encoding="utf-8")
        _add_doc(self.db, "txt-1", "Test Notes", "standard", txt, "txt")

        out = extractor.extract_document(
            "txt-1", db_path=self.db, extractions_dir=self.outdir
        )
        text = out.read_text(encoding="utf-8")
        self.assertIn("line one", text)
        self.assertIn("line two", text)
        self.assertEqual(_status(self.db, "txt-1"), "text_extracted")

    def test_missing_source_marks_failed(self):
        missing = self.src / "nope.md"
        _add_doc(self.db, "md-missing", "Ghost Skill", "casing_skill",
                 missing, "md")
        with self.assertRaises(extractor.ExtractionError):
            extractor.extract_document(
                "md-missing", db_path=self.db, extractions_dir=self.outdir
            )
        self.assertEqual(_status(self.db, "md-missing"), "failed")

    def test_unknown_doc_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            extractor.extract_document(
                "no-such-doc", db_path=self.db, extractions_dir=self.outdir
            )


# ---------------------------------------------------------------------------
# 5. Batch, registry and CLI
# ---------------------------------------------------------------------------

class TestBatchAndRegistry(BaseTestCase):
    def setUp(self):
        super().setUp()
        # good md, good txt, corrupt pdf, good md -> 4 registered docs
        a = self.src / "a.md"; a.write_text("alpha", encoding="utf-8")
        b = self.src / "b.txt"; b.write_text("beta", encoding="utf-8")
        c = self.src / "c.pdf"; c.write_bytes(b"%PDF-1.4 broken")
        d = self.src / "d.md"; d.write_text("delta", encoding="utf-8")
        _add_doc(self.db, "doc-a", "A", "casing_skill", a, "md")
        _add_doc(self.db, "doc-b", "B", "standard", b, "txt")
        _add_doc(self.db, "doc-c", "C", "case_booklet", c, "pdf")
        _add_doc(self.db, "doc-d", "D", "casing_skill", d, "md")

    def test_registered_doc_ids_only_registered(self):
        ids = extractor.registered_doc_ids(100, db_path=self.db)
        self.assertEqual(ids, ["doc-a", "doc-b", "doc-c", "doc-d"])
        # after extracting one, it drops out of the registered list
        extractor.extract_document("doc-a", db_path=self.db,
                                   extractions_dir=self.outdir)
        ids = extractor.registered_doc_ids(100, db_path=self.db)
        self.assertNotIn("doc-a", ids)

    def test_batch_limit_and_partial_failure(self):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            results = extractor.extract_batch(
                2, db_path=self.db, extractions_dir=self.outdir
            )
        self.assertEqual(len(results["ok"]), 2)
        self.assertEqual([d for d, _ in results["ok"]], ["doc-a", "doc-b"])
        self.assertEqual(len(results["failed"]), 0)
        # limit 2 -> doc-c, doc-d untouched
        self.assertEqual(_status(self.db, "doc-c"), "registered")

    def test_batch_continues_past_failures(self):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            results = extractor.extract_batch(
                4, db_path=self.db, extractions_dir=self.outdir
            )
        self.assertEqual(len(results["ok"]), 3)
        self.assertEqual(len(results["failed"]), 1)
        self.assertEqual(results["failed"][0][0], "doc-c")
        self.assertEqual(_status(self.db, "doc-c"), "failed")
        self.assertEqual(_status(self.db, "doc-d"), "text_extracted")


class TestCli(BaseTestCase):
    def setUp(self):
        super().setUp()
        self.md = self.src / "cli.md"
        self.md.write_text("cli content", encoding="utf-8")
        self.pptx = self.src / "cli.pptx"
        _make_pptx(self.pptx)
        _add_doc(self.db, "cli-md", "CLI Skill", "casing_skill", self.md, "md")
        _add_doc(self.db, "cli-pptx", "CLI Deck", "exemplar_deck",
                 self.pptx, "pptx")

    def _run(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = extractor.main(list(argv))
        return code, out.getvalue()

    def test_cli_extract(self):
        code, output = self._run("--db", str(self.db), "extract",
                                 "--doc-id", "cli-md",
                                 "--outdir", str(self.outdir))
        self.assertEqual(code, 0)
        self.assertIn("[ok]", output)
        self.assertTrue((self.outdir / "cli-md.md").exists())
        self.assertEqual(_status(self.db, "cli-md"), "text_extracted")

    def test_cli_extract_unknown_doc(self):
        code, output = self._run("--db", str(self.db), "extract",
                                 "--doc-id", "ghost",
                                 "--outdir", str(self.outdir))
        self.assertEqual(code, 1)
        self.assertIn("not found", output)

    def test_cli_batch(self):
        code, output = self._run("--db", str(self.db), "batch",
                                 "--limit", "5",
                                 "--outdir", str(self.outdir))
        self.assertEqual(code, 0)
        self.assertIn("2 ok, 0 failed", output)
        self.assertEqual(_status(self.db, "cli-md"), "text_extracted")
        self.assertEqual(_status(self.db, "cli-pptx"), "text_extracted")

    def test_cli_stats(self):
        code, output = self._run("--db", str(self.db), "stats")
        self.assertEqual(code, 0)
        self.assertIn('"total_documents": 2', output)
        self.assertIn('"registered": 2', output)
        self.assertIn('"pending_registered": 2', output)


if __name__ == "__main__":
    unittest.main()
