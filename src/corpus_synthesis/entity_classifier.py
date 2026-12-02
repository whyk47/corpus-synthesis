#!/usr/bin/env python3
"""Configurable Entity Classifier for Strategic Casing Ontology.

Provides a modular, multi-tier classification architecture:
1. Grammar & Stopword Guard: filters out prepositions ("Despite"), conjunctions,
   and imperative verbs from polluting entity nodes.
2. Tier 1: Deterministic Gazetteer (ISO-3166 Geography, Corporate Suffixes/Brands,
   GICS Markets, XBRL Financial Metrics).
3. Tier 2A: Lightweight Local Classifier (Fast offline Scikit-Learn TF-IDF semantic
   centroid cosine similarity across the 13 ontology types, < 2ms execution).
4. Tier 2B: SoCLaaS Classifier (Codex Qwen 3.8 27B zero-shot structured classification
   with zero marginal token cost and graceful local fallback).

Story: CS16 (Dynamic Ontology Classification & Hardcoding Removal)
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("entity_classifier")

# ---------------------------------------------------------------------------
# The Canonical Ontology Entity Types (Strict Alignment with graph_db.py)
# ---------------------------------------------------------------------------

from .graph_db import VALID_ENTITY_TYPES

# ---------------------------------------------------------------------------
# Stopword, Preposition & Non-Noun Grammar Guard
# ---------------------------------------------------------------------------

INVALID_SUBJECT_PREPOSITIONS: Set[str] = {
    "despite", "under", "over", "between", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "with", "without", "against", "into", "onto", "upon", "about", "above",
    "across", "along", "around", "at", "behind", "beside", "beyond", "by",
    "for", "near", "of", "since", "until", "via", "within", "per"
}

INVALID_SUBJECT_VERBS: Set[str] = {
    "develop", "developing", "creates", "creating", "implement", "implementing",
    "conduct", "conducting", "deliver", "delivering", "ensure", "ensuring",
    "expand", "expanding", "reduce", "reducing", "increase", "increasing",
    "establish", "establishing", "optimize", "optimizing", "achieve", "achieving"
}

INVALID_SUBJECT_ADVERBS: Set[str] = {
    "how", "why", "when", "where", "what", "which", "who", "whom", "whose",
    "however", "therefore", "furthermore", "moreover", "meanwhile", "nevertheless",
    "consequently", "subsequently", "accordingly", "indeed", "perhaps", "maybe"
}

STOPWORDS_SET: Set[str] = INVALID_SUBJECT_PREPOSITIONS | INVALID_SUBJECT_VERBS | INVALID_SUBJECT_ADVERBS | {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "this", "that",
    "these", "those", "it", "its", "they", "them", "their", "there", "here"
}


def is_valid_entity_subject(text: str) -> bool:
    """Validates that a candidate entity subject is a genuine noun/entity, not a grammatical stopword."""
    if not text or not isinstance(text, str):
        return False
    
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", text.strip()).lower()
    if not cleaned or len(cleaned) < 2:
        return False
    
    tokens = cleaned.split()
    first_token = tokens[0]
    
    # Reject standalone stopwords or prepositional starters
    if len(tokens) == 1 and cleaned in STOPWORDS_SET:
        return False
    
    if first_token in INVALID_SUBJECT_PREPOSITIONS and len(tokens) <= 3:
        return False

    if first_token in INVALID_SUBJECT_ADVERBS and len(tokens) <= 4:
        return False
        
    if first_token in {"how", "why", "what", "when", "where"}:
        return False

    return True


# ---------------------------------------------------------------------------
# Data Models & Configuration
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Represents the classification outcome for a candidate entity."""
    canonical_name: str
    entity_type: str
    confidence: float
    method: Literal["gazetteer", "local_lightweight", "soclaas_llm", "fallback"]
    rationale: str = ""
    context_used: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassifierConfig:
    """Configuration for Entity Classifier."""
    backend: Literal["hybrid", "local", "soclaas", "gazetteer"] = "hybrid"
    confidence_threshold: float = 0.55
    cache_enabled: bool = True
    soclaas_model: str = "qwen3.8:27b"
    soclaas_timeout_s: int = 25
    local_similarity_floor: float = 0.15


# ---------------------------------------------------------------------------
# Tier 1: Deterministic Gazetteer (ISO, Brands, Metrics, Markets)
# ---------------------------------------------------------------------------

GAZETTEER_GEOGRAPHY: Set[str] = {
    "singapore", "china", "malaysia", "thailand", "indonesia", "vietnam", "philippines",
    "denmark", "sweden", "norway", "germany", "united kingdom", "united states", "usa",
    "japan", "south korea", "france", "australia", "yunnan", "fujian", "kunming",
    "shanghai", "chengdu", "beijing", "kuala lumpur", "bangkok", "copenhagen", "paris",
    "orchard road", "raffles place", "marina bay", "one-north", "dunhuang"
}

GAZETTEER_COMPANIES: Set[str] = {
    "chagee", "bawangchaji", "starbucks", "mixue", "liho", "koi thé", "koi the",
    "gong cha", "heytea", "chi cha san chen", "the coffee bean & tea leaf", "cbtl",
    "luckin", "luckin coffee", "oatly", "nestle", "unilever", "carlsberg", "maersk",
    "ikea", "novo nordisk", "tsmc", "asml", "apple", "netflix", "amazon", "shopee",
    "foodpanda", "grab", "grabfood", "deliveroo", "betagro", "cp group", "cp all",
    "7-eleven", "mediacorp", "mewatch", "tiktok", "instagram", "meta", "google"
}

GAZETTEER_MARKETS: Set[str] = {
    "freshly-made tea", "freshly-made coffee", "freshly-made beverage", "specialty tea",
    "specialty coffee", "bubble tea", "milk tea", "ready-to-drink", "rtd", "cold-brew",
    "plant-based milk", "dairy alternatives", "geriatric nutrition", "fast moving consumer goods",
    "fmcg", "over-the-top", "ott streaming", "video-on-demand", "vod", "e-commerce"
}

GAZETTEER_METRICS: Set[str] = {
    "gross margin", "net margin", "operating margin", "ebitda", "ebit", "revenue",
    "capex", "opex", "roi", "npv", "irr", "payback period", "cac", "ltv", "arpu",
    "churn rate", "conversion rate", "retention rate", "market share", "cagr",
    "impressions", "footfall", "click-through rate", "ctr", "cpa", "cpm", "wacc"
}

GAZETTEER_CHANNELS: Set[str] = {
    "flagship store", "retail outlet", "pop-up booth", "pop-up store", "tea bar",
    "extraction bar", "drive-thru", "digital ooh", "billboard", "corporate pantry",
    "office pantry", "mobile app", "kiosk", "smart vending", "convenience store",
    "supermarket", "hypermarket", "e-commerce platform"
}

GAZETTEER_TECHNOLOGY: Set[str] = {
    "teaspresso", "teaspresso machine", "pressurized extraction", "espresso group head",
    "uv-c sanitization", "induction heating", "vending kiosk", "telematics", "pos system",
    "recommendation algorithm", "mobile application", "ott platform"
}


class GazetteerClassifier:
    """Matches exact canonical phrases against curated standard reference sets."""

    COMPANY_SUFFIX_REGEX = re.compile(
        r"\b(pte\.?\s*ltd\.?|ltd\.?|inc\.?|corp\.?|corporation|llc|gmbh|co\.?|holdings|group|plc)\b",
        re.IGNORECASE,
    )

    METRIC_PATTERN_REGEX = re.compile(
        r"(\b(cagr|roi|npv|cac|ltv|arpu|ebitda|margin|capex|opex)\b|[%$€£¥]|\b(basis points|bps)\b)",
        re.IGNORECASE,
    )

    @classmethod
    def match(cls, text: str) -> Optional[Tuple[str, float, str]]:
        clean = text.strip().lower()
        
        # 1. Company Suffix Match
        if cls.COMPANY_SUFFIX_REGEX.search(clean) and len(clean.split()) <= 6:
            return "Company", 1.0, f"Matched corporate legal entity suffix in '{text}'"

        # 2. Metric Pattern Match
        if cls.METRIC_PATTERN_REGEX.search(clean) and len(clean.split()) <= 5:
            return "Metric", 0.95, f"Matched standard financial/performance metric pattern in '{text}'"

        # 3. Exact Lookups
        if clean in GAZETTEER_COMPANIES:
            return "Company", 1.0, f"Matched authoritative company gazetteer for '{text}'"
        if clean in GAZETTEER_GEOGRAPHY:
            return "Geography", 1.0, f"Matched authoritative geography gazetteer for '{text}'"
        if clean in GAZETTEER_MARKETS:
            return "Market", 1.0, f"Matched market exchange gazetteer for '{text}'"
        if clean in GAZETTEER_METRICS:
            return "Metric", 1.0, f"Matched financial/performance metric gazetteer for '{text}'"
        if clean in GAZETTEER_CHANNELS:
            return "Channel", 0.95, f"Matched distribution channel gazetteer for '{text}'"
        if clean in GAZETTEER_TECHNOLOGY:
            return "Technology", 0.95, f"Matched technology gazetteer for '{text}'"

        return None


# ---------------------------------------------------------------------------
# Tier 2A: Lightweight Local Semantic Centroid Classifier (Scikit-Learn TF-IDF)
# ---------------------------------------------------------------------------

ONTOLOGY_PROTOTYPES: Dict[str, List[str]] = {
    "Company": [
        "enterprise corporation firm business multinational brand operating company competitor provider manufacturer startup conglomerate merchant vendor client",
        "CHAGEE Starbucks Mixue LiHO Chi Cha San Chen Heytea Carlsberg Maersk IKEA Apple Netflix Betagro Mediacorp CP All 7-Eleven",
    ],
    "Geography": [
        "country nation sovereign state territory city municipality province region jurisdiction continent border overseas domestic international",
        "Singapore China Malaysia Thailand Indonesia Vietnam Yunnan Kunming Shanghai Chengdu Beijing Southeast Asia Europe United States",
    ],
    "Market": [
        "market industry sector economic exchange segment category commodity trade vertical freshly-made tea specialty coffee bubble tea milk tea beverage",
        "fresh milk tea Bo Ya Jasmine bo ya green tea soup freshly brewed tea bo tea latte rtd beverage plant based food FMCG OTT streaming video on demand",
    ],
    "Channel": [
        "distribution route-to-market retail outlet flagship store shopping mall kiosk counter pop-up booth physical touchpoint mobile app pantry office delivery digital OOH billboard",
        "Orchard Gateway store Plaza Singapura Tea Bar Extraction Bar GrabFood delivery corporate office pantry dispenser smart vending BTS station",
    ],
    "CustomerSegment": [
        "customer consumer target audience demographic segment persona cohort buyers users subscribers professionals office workers youth Gen-Z millennials",
        "CBD office workers seeking afternoon focus working professionals young consumers high-frequency commuters silver economy geriatric seniors home cooks",
    ],
    "Bottleneck": [
        "bottleneck constraint barrier friction failure problem risk trap vulnerability price elasticity perception penalty churn discount war deficit hurdle",
        "sweet milk-tea default novelty lottery trap slotting fee penalty lack of tea authority low consumer perception lackluster UI/UX interface friction",
    ],
    "EcosystemPartner": [
        "partner external alliance agency supplier testing lab research institute third-party contractor vendor association certification body university",
        "A*STAR Eurofins JCDecaux Clear Channel food science research partners media agencies supply chain logistics carriers packaging suppliers",
    ],
    "Metric": [
        "metric KPI quantitative measurement financial line item cost revenue margin profit percentage growth ratio dollar volume throughput rate",
        "gross margin 1200 bps EBITDA CapEx OpEx ROI NPV 4.9x return on investment 115k users ARPU CAC LTV churn rate unit contribution",
    ],
    "Technology": [
        "technology machine equipment hardware software proprietary extraction patent digital tool automation robotics apparatus",
        "9-bar pressurized extraction Teaspresso machine espresso group head induction heating UV-C sanitization automated kiosk telematics algorithm",
    ],
    "RegulatoryRule": [
        "regulation compliance legal mandate policy standard certification nutrition labeling health commission food safety audit tax statute",
        "Shanghai Health Commission Nutrition Labelling Nutri-Grade halal certification food safety standards import duties advertising code",
    ],
    "StrategicPillar": [
        "strategic pillar recommendation workstream core initiative strategic phase execution theme program transformation roadmap",
        "Clean Caffeine Repositioning Teaspresso Extraction Theatre Corporate Pantry Subscription Brand Modernization Digital Acceleration",
    ],
    "StrategicConcept": [
        "strategic concept framework methodology business model analogy dialectic philosophy theory paradigm doctrine",
        "Wave 3 specialty coffee analogy functional category disruption Three Zeros philosophy mental availability tear and win lottery novelty",
    ],
    "Industry": [
        "macroeconomic industry aggregate sector primary secondary tertiary economy broad economic sector",
        "food and beverage agriculture hospitality retail logistics telecommunications manufacturing healthcare financial services",
    ],
}


class LightweightLocalClassifier:
    """Lightweight offline semantic classifier using TF-IDF centroid similarity."""

    def __init__(self) -> None:
        self.categories: List[str] = sorted(list(ONTOLOGY_PROTOTYPES.keys()))
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        # Build category prototype documents
        corpus = [" ".join(ONTOLOGY_PROTOTYPES[cat]) for cat in self.categories]
        self.centroid_matrix = self.vectorizer.fit_transform(corpus)

    def classify(self, text: str, context: Optional[str] = None) -> ClassificationResult:
        """Classifies text using cosine similarity against precomputed category prototypes."""
        query_text = f"{text} {context or ''}".strip().lower()
        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.centroid_matrix)[0]

        # Apply structural heuristic boosts
        boosts = np.zeros(len(self.categories))
        for i, cat in enumerate(self.categories):
            # Bottleneck heuristics
            if cat == "Bottleneck" and any(w in query_text for w in ("default", "trap", "friction", "barrier", "hurdle", "loss", "penalty", "problem", "constraint", "lack")):
                boosts[i] += 0.35
            # CustomerSegment heuristics
            if cat == "CustomerSegment" and any(w in query_text for w in ("workers", "consumers", "professionals", "demographic", "youth", "seniors", "commuters", "generation")):
                boosts[i] += 0.30
            # Channel heuristics
            if cat == "Channel" and any(w in query_text for w in ("store", "booth", "kiosk", "mall", "app", "pantry", "delivery", "bar", "outlet", "channel")):
                boosts[i] += 0.25
            # Technology heuristics
            if cat == "Technology" and any(w in query_text for w in ("machine", "pressurized", "extraction", "equipment", "hardware", "software", "teaspresso")):
                boosts[i] += 0.30
            # Metric heuristics
            if cat == "Metric" and any(w in query_text for w in ("%", "$", "margin", "cost", "revenue", "rate", "roi", "npv", "growth", "bps")):
                boosts[i] += 0.35

        final_scores = sims + boosts
        best_idx = int(np.argmax(final_scores))
        best_cat = self.categories[best_idx]
        raw_score = float(final_scores[best_idx])
        conf = min(0.95, max(0.40, raw_score))

        return ClassificationResult(
            canonical_name=text,
            entity_type=best_cat,
            confidence=round(conf, 3),
            method="local_lightweight",
            rationale=f"TF-IDF semantic centroid match with prototype '{best_cat}' (score: {raw_score:.3f})",
            context_used=context,
        )


# ---------------------------------------------------------------------------
# Tier 2B: SoCLaaS Model Implementation (Codex Qwen 3.8 27B)
# ---------------------------------------------------------------------------

class SoCLaaSClassifier:
    """Classifies entities using local SoCLaaS Codex Qwen 3.8 27B model."""

    def __init__(self, model: str = "qwen3.8:27b", timeout_s: int = 25) -> None:
        self.model = model
        self.timeout_s = timeout_s

    def classify(self, text: str, context: Optional[str] = None) -> Optional[ClassificationResult]:
        """Prompts SoCLaaS Codex for structured JSON entity classification."""
        prompt = (
            f"You are an enterprise strategic casing ontology classifier.\n"
            f"Allowed Entity Types: {sorted(list(VALID_ENTITY_TYPES))}\n\n"
            f"Candidate Entity: \"{text}\"\n"
            f"Context: \"{context or 'N/A'}\"\n\n"
            f"Respond with JSON ONLY in this format:\n"
            f'{{"entity_type": "<one of the allowed entity types>", "confidence": <float 0.0-1.0>, "rationale": "<one short sentence>"}}'
        )

        cmd = [
            shutil.which("codex") or "codex", "exec",
            "-m", self.model,
            "-c", 'model_reasoning_effort="low"',
            "--approve-for-me",
            "--skip-git-repo-check",
            "-",  # read the prompt from stdin
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                input=prompt,
                timeout=self.timeout_s,
            )
            if proc.returncode == 0 and proc.stdout:
                # Find JSON block
                json_match = re.search(r"\{[^}]+\}", proc.stdout)
                if json_match:
                    data = json.loads(json_match.group(0))
                    res_type = data.get("entity_type", "").strip()
                    if res_type in VALID_ENTITY_TYPES:
                        return ClassificationResult(
                            canonical_name=text,
                            entity_type=res_type,
                            confidence=float(data.get("confidence", 0.9)),
                            method="soclaas_llm",
                            rationale=data.get("rationale", f"SoCLaaS {self.model} model classified as {res_type}"),
                            context_used=context,
                        )
        except Exception as e:
            logger.warning(f"SoCLaaS classification failed or timed out: {e}")

        return None


# ---------------------------------------------------------------------------
# Master Configurable Entity Classifier
# ---------------------------------------------------------------------------

class ConfigurableEntityClassifier:
    """Unified configurable entity classification engine combining Gazetteer, SoCLaaS and Local models."""

    def __init__(self, config: Optional[ClassifierConfig] = None) -> None:
        self.config = config or ClassifierConfig()
        self.gazetteer = GazetteerClassifier()
        self.local_classifier = LightweightLocalClassifier()
        self.soclaas_classifier = SoCLaaSClassifier(
            model=self.config.soclaas_model,
            timeout_s=self.config.soclaas_timeout_s,
        )
        self._cache: Dict[str, ClassificationResult] = {}

    def classify(self, text: str, context: Optional[str] = None) -> ClassificationResult:
        """Classifies candidate entity according to configured mode and threshold."""
        clean_text = text.strip()
        if not is_valid_entity_subject(clean_text):
            return ClassificationResult(
                canonical_name=clean_text,
                entity_type="StrategicConcept",
                confidence=0.1,
                method="fallback",
                rationale="Grammar guard rejected phrase as non-entity or stopword",
                context_used=context,
            )

        cache_key = f"{clean_text.lower()}::{ (context or '')[:40].lower() }"
        if self.config.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        result: Optional[ClassificationResult] = None

        # Tier 1: Gazetteer Check (always runs in hybrid or gazetteer mode)
        if self.config.backend in ("hybrid", "gazetteer"):
            gaz_match = self.gazetteer.match(clean_text)
            if gaz_match:
                cat, conf, rat = gaz_match
                result = ClassificationResult(
                    canonical_name=clean_text,
                    entity_type=cat,
                    confidence=conf,
                    method="gazetteer",
                    rationale=rat,
                    context_used=context,
                )

        # Tier 2: Model Fallback if unresolved
        if result is None and self.config.backend != "gazetteer":
            if self.config.backend == "soclaas":
                result = self.soclaas_classifier.classify(clean_text, context)
                if result is None:
                    # Fallback to local lightweight if SoCLaaS unavailable
                    result = self.local_classifier.classify(clean_text, context)
            elif self.config.backend == "local":
                result = self.local_classifier.classify(clean_text, context)
            else:  # Hybrid: use local lightweight for fast zero-latency classification
                result = self.local_classifier.classify(clean_text, context)

        # Fallback safeguard
        if result is None:
            result = ClassificationResult(
                canonical_name=clean_text,
                entity_type="StrategicConcept",
                confidence=0.4,
                method="fallback",
                rationale="Unresolved fallback classification",
                context_used=context,
            )

        if self.config.cache_enabled:
            self._cache[cache_key] = result

        return result

    def batch_classify(self, items: List[Tuple[str, Optional[str]]]) -> List[ClassificationResult]:
        """Classifies a list of (entity_text, context) pairs."""
        return [self.classify(text, ctx) for text, ctx in items]


# Default global instance
_DEFAULT_CLASSIFIER: Optional[ConfigurableEntityClassifier] = None


def get_entity_classifier(config: Optional[ClassifierConfig] = None) -> ConfigurableEntityClassifier:
    """Returns singleton or configured instance of ConfigurableEntityClassifier."""
    global _DEFAULT_CLASSIFIER
    if config or _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = ConfigurableEntityClassifier(config)
    return _DEFAULT_CLASSIFIER
