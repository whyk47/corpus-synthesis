#!/usr/bin/env python3
"""Unit tests for IssueTreeGenerator (CS14)."""

import re
import unittest
from corpus_synthesis.issue_tree_generator import (
    IssueTreeGenerator,
    IssueTreeStage,
    STAGE_TITLE_PATTERN,
)


class TestIssueTreeGenerator(unittest.TestCase):

    def setUp(self) -> None:
        self.generator = IssueTreeGenerator()

    def test_stage_title_format_enforcement(self) -> None:
        """Stage titles must strictly match: Stage N. [question answered] ([brief answer])."""
        # Valid title
        stage = IssueTreeStage.create(
            stage_number=1,
            question="Who should the company reach",
            brief_answer="Blocked informal help routes among strained young staff",
        )
        self.assertEqual(
            stage.stage_title,
            "Stage 1. Who should the company reach? (Blocked informal help routes among strained young staff)",
        )
        self.assertTrue(STAGE_TITLE_PATTERN.match(stage.stage_title))

    def test_stage_title_rejection_of_generic_titles(self) -> None:
        """Generic non-question descriptive titles are strictly rejected."""
        with self.assertRaises(ValueError):
            # Missing question mark / question structure
            IssueTreeStage.create(
                stage_number=1,
                question="",
                brief_answer="Generic answer",
            )

    def test_build_issue_tree_structure(self) -> None:
        """Generated issue tree contains 3 MECE stages adhering strictly to the title convention."""
        tree = self.generator.build_issue_tree(
            case_question="How should Carlsberg defend margin against regional craft brewers?",
            target_company="Carlsberg",
        )
        self.assertEqual(tree["stage_count"], 3)
        self.assertTrue(tree["is_mece"])

        for s in tree["stages"]:
            title = s["stage_title"]
            self.assertTrue(
                STAGE_TITLE_PATTERN.match(title),
                f"Stage title '{title}' violates formatting convention",
            )

    def test_export_markdown_and_mermaid(self) -> None:
        """Tree exports clean Markdown with headers and valid Mermaid flowchart."""
        tree = self.generator.build_issue_tree(
            case_question="How should IKEA optimize urban store logistics?",
            target_company="IKEA",
        )
        md = self.generator.export_markdown(tree)
        self.assertIn("## Stage 1.", md)
        self.assertIn("## Stage 2.", md)
        self.assertIn("## Stage 3.", md)

        mermaid = self.generator.export_mermaid(tree)
        self.assertTrue(mermaid.startswith("flowchart TD"))
        self.assertIn("Stage1", mermaid)
        self.assertIn("Stage2", mermaid)


if __name__ == "__main__":
    unittest.main()
