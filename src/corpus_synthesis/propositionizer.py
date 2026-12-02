#!/usr/bin/env python3
"""Dense X Retrieval / Propositionizer & Dialectic Tension Engine.

Deconstructs unstructured text into standalone atomic claim tuples:
    Claim = <Subject, Predicate, Object, Context/Condition, Polarity, Confidence>
based on Chen et al. (2023) "Dense X Retrieval: What Retrieval Granularity Does an LLM Need?"

Surfaces non-obvious dialectical tensions, conflicting empirical claims, and
condition-dependent divergence across strategic casing corpora.

Database: corpus_synthesis/corpus_synthesis.db (SQLite)
Table: atomic_claims
"""

import contextlib
import hashlib
import json
import logging
import re
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

from .config import DB_PATH as DEFAULT_DB_PATH

# Ensure local imports resolve
from .entity_classifier import is_valid_entity_subject

# ---------------------------------------------------------------------------
# Database Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS atomic_claims (
    claim_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    context_condition TEXT,
    polarity TEXT CHECK(polarity IN ('positive', 'negative', 'conditional')),
    confidence REAL DEFAULT 1.0,
    raw_snippet TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_atomic_claims_entities ON atomic_claims(subject, object);
CREATE INDEX IF NOT EXISTS idx_atomic_claims_predicate ON atomic_claims(predicate);
CREATE INDEX IF NOT EXISTS idx_atomic_claims_source ON atomic_claims(source_id);
CREATE INDEX IF NOT EXISTS idx_atomic_claims_polarity ON atomic_claims(polarity);
"""

# ---------------------------------------------------------------------------
# Pydantic Model
# ---------------------------------------------------------------------------

PolarityType = Literal["positive", "negative", "conditional"]


def generate_claim_id(
    source_id: str,
    subject: str,
    predicate: str,
    obj: str,
    polarity: str,
    context_condition: Optional[str] = None,
) -> str:
    """Deterministically generates a 16-character hexadecimal claim identifier."""
    cond_norm = (context_condition or "").strip().lower()
    norm_content = (
        f"{source_id.strip()}|"
        f"{subject.strip().lower()}|"
        f"{predicate.strip().lower()}|"
        f"{obj.strip().lower()}|"
        f"{polarity.strip().lower()}|"
        f"{cond_norm}"
    )
    digest = hashlib.sha256(norm_content.encode("utf-8")).hexdigest()[:16]
    return f"clm_{digest}"


class AtomicClaim(BaseModel):
    """Atomic proposition representing an isolated, independently verifiable claim."""

    claim_id: Optional[str] = None
    source_id: str
    subject: str
    predicate: str
    object: str
    context_condition: Optional[str] = None
    polarity: PolarityType = "positive"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    raw_snippet: str
    created_at: Optional[str] = None

    @model_validator(mode="after")
    def populate_claim_id(self) -> "AtomicClaim":
        if not self.claim_id:
            self.claim_id = generate_claim_id(
                self.source_id,
                self.subject,
                self.predicate,
                self.object,
                self.polarity,
                self.context_condition,
            )
        return self


# ---------------------------------------------------------------------------
# Dense X Retrieval Prompts & LLM Schema (Chen et al. 2023)
# ---------------------------------------------------------------------------

DENSE_X_SYSTEM_PROMPT = """Deconstruct the following text into atomic, independent propositions (factual claims).
Follow the principles of Chen et al. (2023) "Dense X Retrieval":
1. Each proposition must represent a distinct, self-contained atomic claim.
2. Resolve all pronouns (it, they, she, he) and referring expressions (the company, the firm, the initiative)
   to canonical entity names based on the surrounding context and metadata.
3. Explicitly extract and isolate any context or conditional qualification under which the claim holds
   (e.g., "under high inflation", "for Tier-3 logistics providers", "when interest rates exceed 5%").
4. Classify polarity as:
   - 'positive': The assertion is directly affirmed.
   - 'negative': The assertion is denied or explicitly refuted (e.g., "does not reduce", "fails to improve").
   - 'conditional': The assertion is contingent, uncertain, or probabilistic (e.g., "may increase under conditions").
5. Return clean structured JSON conforming to the AtomicClaim schema.
"""

PROPOSITION_TOOL_SCHEMA = {
    "name": "record_atomic_claims",
    "description": "Store extracted atomic propositions with resolved entities and conditions",
    "parameters": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string", "description": "Resolved canonical subject entity"},
                        "predicate": {"type": "string", "description": "Normalized relation or action verb"},
                        "object": {"type": "string", "description": "Target entity, metric, or outcome"},
                        "context_condition": {
                            "type": "string",
                            "description": "Boundary condition, scenario, or qualifier (or null if universal)",
                        },
                        "polarity": {
                            "type": "string",
                            "enum": ["positive", "negative", "conditional"],
                            "description": "Assertion polarity",
                        },
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "raw_snippet": {"type": "string", "description": "Source text segment"},
                    },
                    "required": ["subject", "predicate", "object", "polarity", "raw_snippet"],
                },
            }
        },
        "required": ["claims"],
    },
}

# ---------------------------------------------------------------------------
# Antonym & Semantic Equivalence Dictionaries
# ---------------------------------------------------------------------------

ANTONYM_GROUPS: List[Tuple[Set[str], Set[str]]] = [
    # (positive/increase group, negative/decrease group)
    (
        {
            "increase", "increases", "increased", "increasing",
            "boost", "boosts", "boosted", "boosting",
            "expand", "expands", "expanded", "expanding",
            "raise", "raises", "raised", "raising",
            "elevate", "elevates", "elevated",
            "grow", "grows", "grew",
        },
        {
            "decrease", "decreases", "decreased", "decreasing",
            "reduce", "reduces", "reduced", "reducing",
            "lower", "lowers", "lowered", "lowering",
            "cut", "cuts", "cutting",
            "diminish", "diminishes", "diminished",
            "contract", "contracts", "contracted",
            "depress", "depresses", "depressed",
        },
    ),
    # (accelerate group, decelerate/bottleneck group)
    (
        {
            "accelerate", "accelerates", "accelerated", "accelerating",
            "speed up", "speeds up", "sped up",
            "hasten", "hastens",
        },
        {
            "decelerate", "decelerates", "decelerated",
            "slow down", "slows down", "slowed down",
            "bottleneck", "bottlenecks", "bottlenecked",
            "delay", "delays", "delayed",
            "stall", "stalls", "stalled",
        },
    ),
    # (improve/strengthen group, degrade/harm group)
    (
        {
            "improve", "improves", "improved", "improving",
            "enhance", "enhances", "enhanced", "enhancing",
            "strengthen", "strengthens", "strengthened",
            "optimize", "optimizes", "optimized",
            "benefit", "benefits", "benefited",
        },
        {
            "harm", "harms", "harmed", "harming",
            "degrade", "degrades", "degraded", "degrading",
            "weaken", "weakens", "weakened", "weakening",
            "impair", "impairs", "impaired",
            "damage", "damages", "damaged",
            "undermine", "undermines", "undermined",
        },
    ),
    # (enable/facilitate group, prevent/inhibit group)
    (
        {
            "enable", "enables", "enabled", "enabling",
            "facilitate", "facilitates", "facilitated", "facilitating",
            "support", "supports", "supported",
            "allow", "allows", "allowed",
        },
        {
            "prevent", "prevents", "prevented", "preventing",
            "inhibit", "inhibits", "inhibited",
            "block", "blocks", "blocked",
            "impede", "impedes", "impeded",
            "hinder", "hinders", "hindered",
            "restrict", "restricts", "restricted",
        },
    ),
    # (outperform group, underperform group)
    (
        {
            "outperform", "outperforms", "outperformed", "outperforming",
            "beat", "beats",
        },
        {
            "underperform", "underperforms", "underperformed", "underperforming",
            "lag", "lags", "lagged",
        },
    ),
    # (create/generate group, destroy/eliminate group)
    (
        {
            "create", "creates", "created", "creating",
            "generate", "generates", "generated", "generating",
            "produce", "produces", "produced",
        },
        {
            "destroy", "destroys", "destroyed", "destroying",
            "eliminate", "eliminates", "eliminated",
            "erode", "erodes", "eroded",
        },
    ),
    # (cause/lead to group, prevent/mitigate group)
    (
        {
            "cause", "causes", "caused", "causing",
            "lead to", "leads to", "led to",
            "result in", "results in", "resulted in",
            "drive", "drives", "drove",
        },
        {
            "prevent", "prevents", "prevented",
            "mitigate", "mitigates", "mitigated",
            "avert", "averts", "averted",
        },
    ),
]

KNOWN_VERBS = [
    # Multi-word verbal predicates
    "leads to", "lead to", "results in", "result in", "relies on", "rely on",
    "depends on", "depend on", "is driven by", "are driven by", "was driven by",
    "were driven by", "is caused by", "are caused by", "gives rise to",
    "speeds up", "slows down", "focuses on", "focus on", "consists of",
    "consist of", "translates to", "translate to",
    # Single-word predicates
    "increases", "increase", "increased",
    "decreases", "decrease", "decreased",
    "reduces", "reduce", "reduced",
    "lowers", "lower", "lowered",
    "boosts", "boost", "boosted",
    "accelerates", "accelerate", "accelerated",
    "decelerates", "decelerate", "decelerated",
    "bottlenecks", "bottleneck", "bottlenecked",
    "improves", "improve", "improved",
    "harms", "harm", "harmed",
    "degrades", "degrade", "degraded",
    "weakens", "weaken", "weakened",
    "strengthens", "strengthen", "strengthened",
    "enables", "enable", "enabled",
    "prevents", "prevent", "prevented",
    "inhibits", "inhibit", "inhibited",
    "impedes", "impede", "impeded",
    "causes", "cause", "caused",
    "creates", "create", "created",
    "destroys", "destroy", "destroyed",
    "eliminates", "eliminate", "eliminated",
    "outperforms", "outperform", "outperformed",
    "underperforms", "underperform", "underperformed",
    "disrupts", "disrupt", "disrupted",
    "substitutes", "substitute", "substituted",
    "drives", "drive", "drove",
    "impacts", "impact", "impacted",
    "requires", "require", "required",
    "generates", "generate", "generated",
    "delivers", "deliver", "delivered",
    "expands", "expand", "expanded",
    "contracts", "contract", "contracted",
    "demands", "demand", "demanded",
    "supports", "support", "supported",
    "opposes", "oppose", "opposed",
    "optimizes", "optimize", "optimized",
    "mitigates", "mitigate", "mitigated",
    "is", "are", "was", "were", "has", "have", "had",
]
# Sort descending by length so longer phrases match first
KNOWN_VERBS_SORTED = sorted(KNOWN_VERBS, key=lambda x: -len(x))
VERB_REGEX_PATTERN = r"\b(" + "|".join(re.escape(v) for v in KNOWN_VERBS_SORTED) + r")\b"

NEGATION_PATTERN = re.compile(
    r"\b(does not|did not|do not|will not|cannot|can not|could not|would not|"
    r"should not|is not|are not|was not|were not|has not|have not|had not|"
    r"fails to|failed to|failing to|unable to|never|no longer)\s+",
    re.IGNORECASE,
)

CONDITIONAL_MODAL_PATTERN = re.compile(
    r"\b(may|might|could potentially|potentially|under certain conditions)\b",
    re.IGNORECASE,
)

INVALID_PREDICATES: Set[str] = {
    "at", "in", "on", "to", "for", "with", "by", "from", "of", "into", "onto",
    "and", "or", "but", "so", "than", "as", "the", "a", "an", "this", "that",
    "these", "those", "is at", "are at", "was at", "were at"
}

# ---------------------------------------------------------------------------
# Database Management
# ---------------------------------------------------------------------------


def get_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Returns a SQLite connection configured with Row factory."""
    target_db = Path(db_path) if db_path else DEFAULT_DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_db), timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Optional[Union[str, Path]] = None):
    """Context manager yielding an open connection and ensuring commit and closure."""
    conn = get_connection(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_propositions_db(db_path: Optional[Union[str, Path]] = None) -> None:
    """Initializes the atomic_claims table and indexes in the SQLite database."""
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Entity & Text Normalization Helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Cleans and canonicalizes strings for entity & predicate comparison."""
    if not text:
        return ""
    t = text.strip().lower()
    # Strip leading punctuation/bullets
    t = re.sub(r"^[-*•\d.]+\s*", "", t)
    # Strip leading English articles
    t = re.sub(r"^(the|a|an)\s+", "", t)
    # Strip trailing punctuation
    t = re.sub(r"[.,;!?]+$", "", t).strip()
    # Collapse multiple whitespaces
    t = re.sub(r"\s+", " ", t)
    return t


def normalize_entity(entity: str) -> str:
    """Normalizes an entity name by stripping articles, trailing 's' plurals, and extra spaces."""
    norm = normalize_text(entity)
    # Basic singularization for trailing 's' if > 3 chars and not ending in 'ss'
    words = norm.split()
    if words:
        last = words[-1]
        if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
            words[-1] = last[:-1]
        norm = " ".join(words)
    return norm


def find_antonym_group_match(pred: str) -> Optional[Tuple[int, int]]:
    """Returns (group_idx, 0 for group_a / 1 for group_b) if predicate is recognized."""
    p_norm = normalize_text(pred)
    for idx, (grp_a, grp_b) in enumerate(ANTONYM_GROUPS):
        if p_norm in grp_a:
            return (idx, 0)
        if p_norm in grp_b:
            return (idx, 1)
    return None


def are_antonym_predicates(pred_a: str, pred_b: str) -> bool:
    """Checks whether two predicates belong to opposing polarities of the same semantic axis."""
    match_a = find_antonym_group_match(pred_a)
    match_b = find_antonym_group_match(pred_b)
    if match_a and match_b:
        # Same group index, opposite sets (0 vs 1)
        return match_a[0] == match_b[0] and match_a[1] != match_b[1]
    return False


def are_synonym_predicates(pred_a: str, pred_b: str) -> bool:
    """Checks whether two predicates belong to the same semantic group or are identical."""
    pa = normalize_text(pred_a)
    pb = normalize_text(pred_b)
    if pa == pb:
        return True
    match_a = find_antonym_group_match(pa)
    match_b = find_antonym_group_match(pb)
    if match_a and match_b:
        return match_a == match_b
    return False


# ---------------------------------------------------------------------------
# Deterministic Sentence & Clause Parser
# ---------------------------------------------------------------------------


def split_into_sentences(text: str) -> List[str]:
    """Splits text into sentences, respecting abbreviations and bullet lines."""
    lines = text.splitlines()
    sentences = []
    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue
        # Split on sentence terminals followed by space or end of line
        raw_chunks = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9\"'(\[])", line_s)
        for chunk in raw_chunks:
            c = chunk.strip()
            if c:
                sentences.append(c)
    return sentences


def extract_condition(clause: str) -> Tuple[Optional[str], str]:
    """Extracts leading or trailing context/conditional phrases and returns (condition, core_clause)."""
    clean = clause.strip()
    # 1. Leading condition: e.g. "Under high inflation, automation increases costs"
    lead_match = re.match(
        r"^(under\s+[^,]+|in\s+(?:cases of|terms of|regimes with|conditions where)?[^,]+|when\s+[^,]+|if\s+[^,]+|for\s+[^,]+|during\s+[^,]+|where\s+[^,]+|with\s+[^,]+),\s*(.*)$",
        clean,
        re.IGNORECASE,
    )
    if lead_match:
        condition = lead_match.group(1).strip()
        core = lead_match.group(2).strip()
        return condition, core

    # 2. Trailing condition: e.g. "automation increases costs under high inflation"
    trail_match = re.search(
        r"^(.*?)\s+\b(under\s+[^.,;]+|when\s+[^.,;]+|if\s+[^.,;]+|for\s+[^.,;]+|during\s+[^.,;]+|where\s+[^.,;]+)[.]?$",
        clean,
        re.IGNORECASE,
    )
    if trail_match:
        core = trail_match.group(1).strip()
        condition = trail_match.group(2).strip()
        # Verify core has a subject and verb before accepting trailing condition
        if len(core.split()) >= 3:
            return condition, core

    return None, clean


def segment_clauses(sentence: str) -> List[str]:
    """Splits complex sentences across contrastive/coordinating subordinators and semicolons."""
    s = sentence.strip()

    # Pattern A: Subordinating lead: "Although X, Y" / "While X, Y"
    subord_match = re.match(
        r"^(?:Although|While|Whereas|Even though|Even if)\s+([^,]+),\s*(.*)$",
        s,
        re.IGNORECASE,
    )
    if subord_match:
        c1 = subord_match.group(1).strip()
        c2 = subord_match.group(2).strip()
        return [c1, c2]

    # Pattern B: Semicolons and mid-sentence contrastives: "X; however, Y", "X, but Y"
    split_regex = re.compile(
        r"\s*;\s*(?:however|nevertheless|conversely|whereas|in contrast|furthermore|moreover)?\s*|"
        r"\s*,\s*(?:however|conversely|in contrast)\s*|"
        r"\s*,\s*(?:but|whereas|while|yet)\s+",
        re.IGNORECASE,
    )
    parts = split_regex.split(s)
    clauses = [p.strip() for p in parts if p.strip()]
    return clauses if clauses else [s]


def resolve_anaphora(
    subject: str,
    prev_subject: Optional[str],
    context_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolves pronouns and generic firm references to canonical entities."""
    s_norm = subject.strip().lower()
    meta = context_metadata or {}
    canonical_company = (
        meta.get("company_subject")
        or meta.get("company")
        or meta.get("subject")
        or meta.get("client")
    )

    # 1. Company / institutional referring expressions
    if s_norm in {"company", "firm", "organization", "client", "enterprise", "the company", "the firm", "the organization", "the client", "the enterprise"}:
        if canonical_company:
            return str(canonical_company)
        if prev_subject:
            return prev_subject

    # 2. Pronouns
    if s_norm in {"it", "they", "this", "these", "this initiative", "this strategy"}:
        if canonical_company and s_norm == "it":
            return str(canonical_company)
        if prev_subject:
            return prev_subject

    return subject.strip()


def parse_clause_to_claim(
    clause: str,
    raw_snippet: str,
    source_id: str,
    prev_subject: Optional[str] = None,
    context_metadata: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[AtomicClaim, str]]:
    """Deconstructs an individual clause into an AtomicClaim tuple.

    Returns (claim, resolved_subject) or None if unparseable.
    """
    condition, core = extract_condition(clause)

    # Determine polarity
    neg_match = NEGATION_PATTERN.search(core)
    modal_match = CONDITIONAL_MODAL_PATTERN.search(core)

    polarity: PolarityType = "positive"
    if neg_match:
        polarity = "negative"
        # Strip negation auxiliary to isolate canonical verb
        cleaned_core = NEGATION_PATTERN.sub("", core).strip()
    elif modal_match:
        polarity = "conditional"
        cleaned_core = CONDITIONAL_MODAL_PATTERN.sub("", core).strip()
    else:
        cleaned_core = core

    # Clean out adverbials like 'by 20%', 'significantly', 'dramatically'
    cleaned_core = re.sub(
        r"\b(significantly|dramatically|substantially|materially|sharply|moderately)\b",
        "",
        cleaned_core,
        flags=re.IGNORECASE,
    ).strip()

    # Search for known predicate verb phrases
    verb_match = re.search(VERB_REGEX_PATTERN, cleaned_core, re.IGNORECASE)

    if verb_match:
        subj_raw = cleaned_core[:verb_match.start()].strip()
        pred_raw = verb_match.group(1).strip()
        obj_raw = cleaned_core[verb_match.end():].strip()
    else:
        # Fallback heuristic: find standard verb form (SVO)
        # Require candidate verb to be at least 3 letters and NOT in INVALID_PREDICATES
        svo_match = re.match(r"^([A-Za-z0-9\s'-]+?)\s+([a-z]{3,}(?:s|ed|ing)?)\s+(.+)$", cleaned_core, re.IGNORECASE)
        if svo_match:
            cand_pred = svo_match.group(2).strip().lower()
            if cand_pred in INVALID_PREDICATES:
                return None
            subj_raw = svo_match.group(1).strip()
            pred_raw = cand_pred
            obj_raw = svo_match.group(3).strip()
        else:
            return None

    # Strip clean punctuation
    subj_clean = re.sub(r"^[^\w]+|[^\w]+$", "", subj_raw).strip()
    # Strip leading determiners ('the', 'a', 'an') from subject so 'the revenue of X' -> 'revenue of X'
    subj_clean = re.sub(r"^(?:the|a|an)\s+", "", subj_clean, flags=re.IGNORECASE).strip()
    obj_clean = re.sub(r"^[^\w]+|[^\w]+$", "", obj_raw).strip()
    pred_clean = pred_raw.strip().lower()

    if pred_clean in INVALID_PREDICATES or len(pred_clean) < 2:
        return None

    if not subj_clean or not obj_clean or len(subj_clean) < 2 or len(obj_clean) < 2:
        return None

    # Resolve coreference
    resolved_subj = resolve_anaphora(subj_clean, prev_subject, context_metadata)

    if not is_valid_entity_subject(resolved_subj):
        return None

    claim = AtomicClaim(
        source_id=source_id,
        subject=resolved_subj,
        predicate=pred_clean,
        object=obj_clean,
        context_condition=condition,
        polarity=polarity,
        confidence=1.0,
        raw_snippet=raw_snippet.strip(),
    )
    return claim, resolved_subj


# ---------------------------------------------------------------------------
# Proposition Extraction Engine
# ---------------------------------------------------------------------------


def extract_propositions(
    text: str,
    source_id: str,
    context_metadata: Optional[Dict[str, Any]] = None,
    use_llm: bool = False,
    llm_client: Any = None,
) -> List[AtomicClaim]:
    """Deconstructs input text into a list of atomic propositions.

    Supports both LLM extraction (when use_llm=True and client provided)
    and robust deterministic clause-level extraction (offline default).
    """
    if not text or not text.strip():
        return []

    if use_llm and llm_client:
        try:
            return extract_propositions_with_llm(
                text=text,
                source_id=source_id,
                client=llm_client,
                context_metadata=context_metadata,
            )
        except Exception as e:
            logger.warning("LLM proposition extraction failed (%s). Falling back to deterministic parser.", e)

    # Deterministic parser pipeline
    claims: List[AtomicClaim] = []
    sentences = split_into_sentences(text)
    last_known_subject: Optional[str] = None

    for sentence in sentences:
        clauses = segment_clauses(sentence)
        for clause in clauses:
            res = parse_clause_to_claim(
                clause=clause,
                raw_snippet=sentence,
                source_id=source_id,
                prev_subject=last_known_subject,
                context_metadata=context_metadata,
            )
            if res:
                claim, resolved_subj = res
                claims.append(claim)
                # Propagate resolved subject if not a generic pronoun
                if resolved_subj and resolved_subj.lower() not in {"it", "they", "this"}:
                    last_known_subject = resolved_subj

    return claims


def extract_propositions_with_llm(
    text: str,
    source_id: str,
    client: Any,
    model: Optional[str] = None,
    context_metadata: Optional[Dict[str, Any]] = None,
) -> List[AtomicClaim]:
    """Calls an LLM with the Dense X Retrieval proposition extraction prompt and returns AtomicClaims."""
    prompt = (
        f"{DENSE_X_SYSTEM_PROMPT}\n\n"
        f"Context Metadata: {json.dumps(context_metadata or {}, ensure_ascii=False)}\n\n"
        f"Input Text:\n{text}\n\n"
        "Return a JSON array of objects conforming to the schema."
    )

    response = client.generate_content(prompt) if hasattr(client, "generate_content") else client.chat.completions.create(
        model=model or "gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )

    raw_json = response.text if hasattr(response, "text") else response.choices[0].message.content
    cleaned_json = re.sub(r"^```(?:json)?\s*", "", raw_json.strip())
    cleaned_json = re.sub(r"\s*```$", "", cleaned_json)

    data = json.loads(cleaned_json)
    if isinstance(data, dict) and "claims" in data:
        items = data["claims"]
    elif isinstance(data, list):
        items = data
    else:
        items = [data]

    claims: List[AtomicClaim] = []
    for item in items:
        claim = AtomicClaim(
            source_id=source_id,
            subject=item["subject"],
            predicate=item["predicate"],
            object=item["object"],
            context_condition=item.get("context_condition"),
            polarity=item.get("polarity", "positive"),
            confidence=float(item.get("confidence", 1.0)),
            raw_snippet=item.get("raw_snippet", text[:120]),
        )
        claims.append(claim)
    return claims


# ---------------------------------------------------------------------------
# Storage & Persistence
# ---------------------------------------------------------------------------


def store_propositions(
    claims: List[AtomicClaim],
    db_path: Optional[Union[str, Path, sqlite3.Connection]] = None,
) -> int:
    """Inserts or updates atomic claims in the SQLite database.

    Returns the number of claims successfully persisted.
    """
    if not claims:
        return 0

    count = 0
    sql = """
    INSERT INTO atomic_claims (
        claim_id, source_id, subject, predicate, object,
        context_condition, polarity, confidence, raw_snippet
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(claim_id) DO UPDATE SET
        source_id = excluded.source_id,
        subject = excluded.subject,
        predicate = excluded.predicate,
        object = excluded.object,
        context_condition = excluded.context_condition,
        polarity = excluded.polarity,
        confidence = excluded.confidence,
        raw_snippet = excluded.raw_snippet
    """

    if isinstance(db_path, sqlite3.Connection):
        db_path.executescript(SCHEMA)
        for claim in claims:
            db_path.execute(
                sql,
                (
                    claim.claim_id,
                    claim.source_id,
                    claim.subject,
                    claim.predicate,
                    claim.object,
                    claim.context_condition,
                    claim.polarity,
                    claim.confidence,
                    claim.raw_snippet,
                ),
            )
            count += 1
        db_path.commit()
        return count

    init_propositions_db(db_path)
    with db_session(db_path) as conn:
        for claim in claims:
            conn.execute(
                sql,
                (
                    claim.claim_id,
                    claim.source_id,
                    claim.subject,
                    claim.predicate,
                    claim.object,
                    claim.context_condition,
                    claim.polarity,
                    claim.confidence,
                    claim.raw_snippet,
                ),
            )
            count += 1

    return count


# ---------------------------------------------------------------------------
# Dialectic Tension & Contradiction Detection Engine
# ---------------------------------------------------------------------------


def detect_contradictions(
    db_path: Optional[Union[str, Path]] = None,
    entity_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Surfaces non-obvious dialectical tensions and contradictory claims.

    Identifies claim pairs sharing subject and object where:
    1. Polarity Conflict: Identical/synonymous predicates have opposing polarities.
    2. Antonym Conflict: Predicates are semantic antonyms under compatible conditions.
    3. Conditional Divergence: Contradictory assertions exist under divergent context conditions.

    Returns a structured Tension Matrix.
    """
    init_propositions_db(db_path)

    with db_session(db_path) as conn:
        if entity_filter:
            param = f"%{entity_filter.strip().lower()}%"
            rows = conn.execute(
                """
                SELECT claim_id, source_id, subject, predicate, object,
                       context_condition, polarity, confidence, raw_snippet, created_at
                FROM atomic_claims
                WHERE lower(subject) LIKE ? OR lower(object) LIKE ?
                ORDER BY created_at ASC
                LIMIT 5000
                """,
                (param, param),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT claim_id, source_id, subject, predicate, object,
                       context_condition, polarity, confidence, raw_snippet, created_at
                FROM atomic_claims
                ORDER BY created_at ASC
                LIMIT 5000
                """
            ).fetchall()

    if len(rows) < 2:
        return []

    import collections
    claims_data = [dict(row) for row in rows]
    tensions: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()

    # Index claims by (normalized_subject, normalized_object) for sub-millisecond lookup
    claims_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in claims_data:
        s_norm = normalize_entity(c["subject"])
        o_norm = normalize_entity(c["object"])
        if s_norm and o_norm:
            claims_by_pair[(s_norm, o_norm)].append(c)

    for (norm_subj, norm_obj), group in claims_by_pair.items():
        if len(group) < 2:
            continue

        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a = group[i]
                b = group[j]

                pair_key = (min(a["claim_id"], b["claim_id"]), max(a["claim_id"], b["claim_id"]))
                if pair_key in seen_pairs:
                    continue

                pred_a = a["predicate"].strip().lower()
                pred_b = b["predicate"].strip().lower()
                pol_a = a["polarity"]
                pol_b = b["polarity"]
                cond_a = a["context_condition"]
                cond_b = b["context_condition"]

                is_synonym = are_synonym_predicates(pred_a, pred_b)
                is_antonym = are_antonym_predicates(pred_a, pred_b)

                if not (is_synonym or is_antonym):
                    continue

                norm_cond_a = normalize_text(cond_a or "")
                norm_cond_b = normalize_text(cond_b or "")
                same_condition = norm_cond_a == norm_cond_b

                conflict_type: Optional[str] = None
                tension_summary: Optional[str] = None

                # Case 1: Same/synonym predicate with opposing polarities
                if is_synonym and ((pol_a == "positive" and pol_b == "negative") or (pol_a == "negative" and pol_b == "positive")):
                    if same_condition:
                        conflict_type = "polarity_conflict"
                        cond_str = f" under '{cond_a}'" if cond_a else ""
                        tension_summary = (
                            f"Direct contradiction: Source '{a['source_id']}' asserts '{a['subject']} {pred_a} {a['object']}' "
                            f"({pol_a}){cond_str}, but Source '{b['source_id']}' denies it ({pol_b})."
                        )
                    else:
                        conflict_type = "conditional_divergence"
                        tension_summary = (
                            f"Dialectical divergence: '{a['subject']} {pred_a} {a['object']}' holds ({pol_a}) "
                            f"under condition '{cond_a or 'baseline'}', but fails ({pol_b}) under '{cond_b or 'baseline'}'."
                        )

                # Case 2: Antonym predicates with identical (positive) polarities
                elif is_antonym and pol_a == "positive" and pol_b == "positive":
                    if same_condition:
                        conflict_type = "antonym_conflict"
                        cond_str = f" under '{cond_a}'" if cond_a else ""
                        tension_summary = (
                            f"Antonym opposition: Source '{a['source_id']}' claims '{a['subject']} {pred_a} {a['object']}', "
                            f"whereas Source '{b['source_id']}' claims '{b['subject']} {pred_b} {b['object']}'{cond_str}."
                        )
                    else:
                        conflict_type = "conditional_divergence"
                        tension_summary = (
                            f"Conditional trade-off: '{a['subject']}' '{pred_a}' '{a['object']}' under '{cond_a or 'baseline'}', "
                            f"but '{pred_b}' '{b['object']}' under '{cond_b or 'baseline'}'."
                        )

                if conflict_type and tension_summary:
                    seen_pairs.add(pair_key)
                    tension_id = f"ten_{hashlib.sha256(f'{pair_key[0]}_{pair_key[1]}'.encode()).hexdigest()[:12]}"
                    tensions.append({
                        "tension_id": tension_id,
                        "conflict_type": conflict_type,
                        "subject": a["subject"],
                        "object": a["object"],
                        "claim_a_id": a["claim_id"],
                        "claim_b_id": b["claim_id"],
                        "source_a": a["source_id"],
                        "source_b": b["source_id"],
                        "predicate_a": pred_a,
                        "predicate_b": pred_b,
                        "polarity_a": pol_a,
                        "polarity_b": pol_b,
                        "condition_a": cond_a,
                        "condition_b": cond_b,
                        "snippet_a": a["raw_snippet"],
                        "snippet_b": b["raw_snippet"],
                        "confidence": round(min(float(a["confidence"]), float(b["confidence"])), 3),
                        "tension_summary": tension_summary,
                    })

    return tensions
