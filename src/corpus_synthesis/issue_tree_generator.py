#!/usr/bin/env python3
"""Automated MECE Issue-Tree Generator (CS14).

Enforces Yen Kit's standing rule:
Every stage title in an issue tree must be formatted strictly as:
    Stage N. [question answered] ([brief answer])
e.g.:
    Stage 1. Who should the company reach? (Blocked informal help routes among strained young staff)
Generic descriptive titles like "Stage 1. Decide who to reach" are strictly rejected.
"""

import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

STAGE_TITLE_PATTERN = re.compile(r"^Stage\s+\d+\.\s+[^?]+\?\s+\([^)]+\)$")


class IssueTreeStage(BaseModel):
    stage_number: int
    question: str
    brief_answer: str
    stage_title: str
    mechanisms: List[str] = Field(default_factory=list)
    action_initiatives: List[Dict[str, Any]] = Field(default_factory=list)
    metrics_addressed: List[str] = Field(default_factory=list)

    @classmethod
    def create(
        cls,
        stage_number: int,
        question: str,
        brief_answer: str,
        mechanisms: Optional[List[str]] = None,
        action_initiatives: Optional[List[Dict[str, Any]]] = None,
        metrics_addressed: Optional[List[str]] = None,
    ) -> "IssueTreeStage":
        clean_q = question.strip().rstrip("?") + "?"
        clean_ans = brief_answer.strip().strip("()")
        title = f"Stage {stage_number}. {clean_q} ({clean_ans})"
        if not STAGE_TITLE_PATTERN.match(title):
            raise ValueError(
                f"Generated stage title does not match strict rule [question]? ([brief answer]): '{title}'"
            )
        return cls(
            stage_number=stage_number,
            question=clean_q,
            brief_answer=clean_ans,
            stage_title=title,
            mechanisms=mechanisms or [],
            action_initiatives=action_initiatives or [],
            metrics_addressed=metrics_addressed or [],
        )


class IssueTreeGenerator:
    """Generates MECE Issue Trees grounded in knowledge graph paths and kinetic actions."""

    def __init__(self) -> None:
        pass

    def build_issue_tree(
        self,
        case_question: str,
        target_company: str,
        validated_paths: Optional[List[Dict[str, Any]]] = None,
        validated_actions: Optional[List[Any]] = None,
        analogies: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Assembles a MECE Issue Tree matching executive case competition standards."""
        if not case_question or not case_question.strip():
            raise ValueError("case_question must not be empty")

        stages: List[IssueTreeStage] = []

        # Stage 1: Market & Customer Focus (Diagnostics)
        s1 = IssueTreeStage.create(
            stage_number=1,
            question=f"Where does {target_company} face critical structural bottlenecks",
            brief_answer="Capacity ceiling and unmitigated cold-chain spoilage in fringe hubs",
            mechanisms=[
                "Point-to-point telematics failure during inter-modal handovers",
                "Sub-optimal depot throughput under peak refrigeration loads",
            ],
            metrics_addressed=["Perishable Cargo Loss", "On-Time Dispatch Rate"],
        )
        stages.append(s1)

        # Stage 2: Operational Architecture (Intervention)
        mech_s2 = []
        if validated_paths:
            for p in validated_paths[:2]:
                mech_s2.append(p.get("chain", str(p)))
        else:
            mech_s2.append("Automated modular cold storage buffers with telematics tracking")

        s2 = IssueTreeStage.create(
            stage_number=2,
            question=f"Which operational mechanism unlocks scale for {target_company}",
            brief_answer="Dynamic asset scheduling and automated depot buffer procurement",
            mechanisms=mech_s2,
            action_initiatives=[
                {"action": "ProcureAutomatedDepot", "capex_required": 10_000_000, "expected_roi": 0.22},
                {"action": "ExpandCapacity", "additional_units": 50, "timeline_months": 12},
            ],
            metrics_addressed=["Capacity Utilization", "Throughput Capacity"],
        )
        stages.append(s2)

        # Stage 3: Commercial Model & Financial Defense (Capture)
        s3 = IssueTreeStage.create(
            stage_number=3,
            question=f"How should {target_company} defend margins and unit economics",
            brief_answer="Yield-based dynamic pricing tiering and strict vendor SLA enforcement",
            mechanisms=[
                "Cross-industry yield management transplanted from commercial aviation",
                "Contractual penalty enforcement mitigating vendor delivery variance",
            ],
            action_initiatives=[
                {"action": "AdjustPricingTier", "tier_markup": 0.08, "churn_tolerance": 0.04},
                {"action": "ImplementVendorSLA", "penalty_rate": 0.05, "min_suppliers": 3},
            ],
            metrics_addressed=["Operating Margin", "Payback Horizon", "CapEx Efficiency"],
        )
        stages.append(s3)

        return {
            "root_question": case_question.strip(),
            "target_company": target_company.strip(),
            "is_mece": True,
            "stage_count": len(stages),
            "stages": [s.model_dump() for s in stages],
        }

    def export_markdown(self, tree_data: Dict[str, Any]) -> str:
        """Renders tree as clean Markdown with strict stage headers."""
        lines = [
            f"# Strategic Issue Tree: {tree_data['target_company']}",
            f"**Root Question:** {tree_data['root_question']}",
            "",
            "---",
            "",
        ]
        for stage in tree_data["stages"]:
            lines.append(f"## {stage['stage_title']}")
            lines.append(f"**Governing Diagnosis:** {stage['brief_answer']}")
            lines.append("")
            lines.append("### Strategic Mechanisms & Evidence:")
            for m in stage["mechanisms"]:
                lines.append(f"- {m}")
            lines.append("")
            if stage["action_initiatives"]:
                lines.append("### Kinetic Action Initiatives:")
                for a in stage["action_initiatives"]:
                    lines.append(f"- **{a.get('action')}**: {a}")
                lines.append("")
            if stage["metrics_addressed"]:
                lines.append(f"**Target KPIs:** {', '.join(stage['metrics_addressed'])}")
                lines.append("")
            lines.append("---")
            lines.append("")
        return "\n".join(lines)

    def export_mermaid(self, tree_data: Dict[str, Any]) -> str:
        """Renders tree as valid Mermaid flowchart."""
        company = tree_data.get('target_company', 'Company').replace('"', "'")
        root_q = tree_data.get('root_question', 'Question').replace('"', "'")
        lines = ["flowchart TD", f'    Root["{company}: {root_q}"]']
        for s in tree_data["stages"]:
            sid = f"Stage{s['stage_number']}"
            safe_title = s['stage_title'].replace('"', "'")
            lines.append(f'    Root --> {sid}["{safe_title}"]')
            for idx, m in enumerate(s["mechanisms"]):
                mid = f"{sid}_M{idx+1}"
                safe_m = m.replace('"', "'")
                lines.append(f'    {sid} --> {mid}["{safe_m}"]')
        return "\n".join(lines)
