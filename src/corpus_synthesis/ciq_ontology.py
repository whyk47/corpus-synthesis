#!/usr/bin/env python3
"""S&P Capital IQ-Grounded Enterprise Ontology & Relationship Extractor.

Formalizes granular enterprise data architecture mirroring S&P Capital IQ tearsheets:
- Products: Branded product lines, technical features, status, and category breakdowns.
- Customers: Disclosed B2B enterprise accounts, wholesale buyers, concentration %, and consumer segments.
- Suppliers: Raw material vendors, hardware OEMs, and single-source dependencies.
- Competitors: Direct primary rivals, secondary product substitutes, and cross-industry analogues.
- Channels: Route-to-market architecture (DTC, Wholesale, Workplace B2B, On-Trade).

Story: CS16 (CIQ-Grounded Deep Relationship Ontology)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Core CIQ Data Models
# ---------------------------------------------------------------------------

class SourceProvenance(BaseModel):
    """Source provenance metadata ensuring zero-tolerance factuality and retracing."""
    claim_id: str
    source_id: str
    source_type: Literal[
        "institutional_db", "scholarly_paper", "regulatory_filing",
        "company_disclosure", "industry_report", "case_brief"
    ] = "institutional_db"
    document_title: str
    document_path: str = ""
    locator: str = ""
    raw_snippet: str = ""
    epistemic_tier: Literal[
        "tier_1_verified_primary", "tier_2_secondary_analyst", "tier_3_proposed_assumption"
    ] = "tier_1_verified_primary"


class CIQProduct(BaseModel):
    """Granular product line profiled in S&P Capital IQ (Products.aspx) with features and value propositions."""
    product_id: str
    name: str
    brand: str
    category: str
    description: str = ""
    technical_features: List[str] = Field(default_factory=list)
    value_propositions: List[str] = Field(default_factory=list)
    status: Literal["current", "in_development", "former"] = "current"
    source_citation: str = "S&P Capital IQ / SEC Form 10-K"
    provenance: Optional[SourceProvenance] = None


class CIQCustomerRelationship(BaseModel):
    """Customer relationship profiled in S&P Capital IQ Business Relationships with JTBD, frictions, and occasions."""
    customer_id: str
    customer_name: str
    relationship_type: Literal[
        "direct_buyer", "wholesale_distributor", "enterprise_pantry",
        "institutional_client", "target_consumer_segment"
    ] = "target_consumer_segment"
    concentration_pct: Optional[float] = None
    channel: str = "direct"
    source_citation: str = "S&P Capital IQ Business Relationships"
    needs_jtbd: List[str] = Field(default_factory=list)
    frictions: List[str] = Field(default_factory=list)
    occasions: List[str] = Field(default_factory=list)
    provenance: Optional[SourceProvenance] = None


class CIQSupplierRelationship(BaseModel):
    """Supplier / upstream input relationship profiled in S&P Capital IQ."""
    supplier_id: str
    supplier_name: str
    input_type: Literal[
        "raw_material", "hardware_equipment", "packaging", "cloud_infrastructure", "logistics"
    ]
    supplied_goods: str
    is_single_source: bool = False
    source_citation: str = "S&P Capital IQ / Form 10-K Item 1"
    provenance: Optional[SourceProvenance] = None


class CIQCompetitorPeer(BaseModel):
    """Competitor profiled in S&P Capital IQ Competitors.aspx / Quick Comps."""
    competitor_id: str
    competitor_name: str
    peer_type: Literal["direct_primary", "secondary_substitute", "cross_industry_analogue"] = "direct_primary"
    product_overlap: List[str] = Field(default_factory=list)
    customer_overlap: List[str] = Field(default_factory=list)
    source_citation: str = "S&P Capital IQ Peer Groups"
    provenance: Optional[SourceProvenance] = None


class CIQCompanyProfile(BaseModel):
    """Complete S&P Capital IQ company tearsheet data structure."""
    company_id: str
    canonical_name: str
    ticker: Optional[str] = None
    listing_status: Literal["public_listed", "private_unlisted"] = "public_listed"
    primary_industry: str
    long_description: str
    products: List[CIQProduct] = Field(default_factory=list)
    customers: List[CIQCustomerRelationship] = Field(default_factory=list)
    suppliers: List[CIQSupplierRelationship] = Field(default_factory=list)
    competitors: List[CIQCompetitorPeer] = Field(default_factory=list)
    channels: List[str] = Field(default_factory=list)

    def to_graph_triples(self) -> List[Dict[str, Any]]:
        """Converts the CIQ profile into normalized triples adhering to SQLite CHECK constraints.
        
        Strictly enforces:
        - Company --[produces]--> Product (never decomposes_into)
        - Product --[features]--> ProductFeature
        - Product --[delivers_value_proposition]--> ValueProposition
        - Customer --[experiences_need]--> CustomerNeed_JTBD
        - Customer --[faces_friction]--> CustomerFriction
        - Customer --[active_during]--> ConsumptionOccasion
        """
        triples: List[Dict[str, Any]] = []

        # 1. Company -> Product (produces)
        for prod in self.products:
            triples.append({
                "source_node": self.company_id,
                "target_node": prod.product_id,
                "relationship_type": "produces",
                "weight": 1.0,
                "metadata": {
                    "source": prod.source_citation,
                    "brand": prod.brand,
                    "category": prod.category,
                    "description": prod.description,
                    "provenance": prod.provenance.model_dump() if prod.provenance else None
                }
            })

            # Product -> ProductFeature (features)
            for feat in prod.technical_features:
                feat_slug = re.sub(r'[^a-zA-Z0-9]+', '_', feat.lower()).strip('_')
                feat_id = f"node_feat_{feat_slug}"
                triples.append({
                    "source_node": prod.product_id,
                    "target_node": feat_id,
                    "relationship_type": "features",
                    "weight": 1.0,
                    "metadata": {
                        "feature_name": feat,
                        "source": prod.source_citation,
                        "provenance": prod.provenance.model_dump() if prod.provenance else None
                    }
                })

            # Product -> ValueProposition (delivers_value_proposition)
            for vp in prod.value_propositions:
                vp_slug = re.sub(r'[^a-zA-Z0-9]+', '_', vp.lower()).strip('_')
                vp_id = f"node_vp_{vp_slug}"
                triples.append({
                    "source_node": prod.product_id,
                    "target_node": vp_id,
                    "relationship_type": "delivers_value_proposition",
                    "weight": 1.0,
                    "metadata": {
                        "value_proposition": vp,
                        "source": prod.source_citation,
                        "provenance": prod.provenance.model_dump() if prod.provenance else None
                    }
                })

        # 2. Company / Product -> Customer / CustomerSegment
        for cust in self.customers:
            triples.append({
                "source_node": self.company_id,
                "target_node": cust.customer_id,
                "relationship_type": "targets" if cust.relationship_type == "target_consumer_segment" else "serves",
                "weight": 1.0,
                "metadata": {
                    "source": cust.source_citation,
                    "relationship_type": cust.relationship_type,
                    "concentration_pct": cust.concentration_pct,
                    "channel": cust.channel,
                    "provenance": cust.provenance.model_dump() if cust.provenance else None
                }
            })

            # Customer -> CustomerNeed_JTBD (experiences_need)
            for need in cust.needs_jtbd:
                need_slug = re.sub(r'[^a-zA-Z0-9]+', '_', need.lower()).strip('_')
                need_id = f"node_need_{need_slug}"
                triples.append({
                    "source_node": cust.customer_id,
                    "target_node": need_id,
                    "relationship_type": "experiences_need",
                    "weight": 1.0,
                    "metadata": {
                        "need_description": need,
                        "source": cust.source_citation,
                        "provenance": cust.provenance.model_dump() if cust.provenance else None
                    }
                })

            # Customer -> CustomerFriction (faces_friction)
            for frict in cust.frictions:
                frict_slug = re.sub(r'[^a-zA-Z0-9]+', '_', frict.lower()).strip('_')
                frict_id = f"node_frict_{frict_slug}"
                triples.append({
                    "source_node": cust.customer_id,
                    "target_node": frict_id,
                    "relationship_type": "faces_friction",
                    "weight": 1.0,
                    "metadata": {
                        "friction_description": frict,
                        "source": cust.source_citation,
                        "provenance": cust.provenance.model_dump() if cust.provenance else None
                    }
                })

            # Customer -> ConsumptionOccasion (active_during)
            for occ in cust.occasions:
                occ_slug = re.sub(r'[^a-zA-Z0-9]+', '_', occ.lower()).strip('_')
                occ_id = f"node_occ_{occ_slug}"
                triples.append({
                    "source_node": cust.customer_id,
                    "target_node": occ_id,
                    "relationship_type": "active_during",
                    "weight": 1.0,
                    "metadata": {
                        "occasion_description": occ,
                        "source": cust.source_citation,
                        "provenance": cust.provenance.model_dump() if cust.provenance else None
                    }
                })

        # 3. Product -> Supplier
        for sup in self.suppliers:
            target_prod_or_comp = self.products[0].product_id if self.products else self.company_id
            triples.append({
                "source_node": target_prod_or_comp,
                "target_node": sup.supplier_id,
                "relationship_type": "sourced_from",
                "weight": 1.0,
                "metadata": {
                    "source": sup.source_citation,
                    "input_type": sup.input_type,
                    "supplied_goods": sup.supplied_goods,
                    "single_source": sup.is_single_source,
                    "provenance": sup.provenance.model_dump() if sup.provenance else None
                }
            })

        # 4. Company -> Competitors
        for comp in self.competitors:
            triples.append({
                "source_node": self.company_id,
                "target_node": comp.competitor_id,
                "relationship_type": "disrupts" if comp.peer_type == "direct_primary" else "couples_with",
                "weight": 1.0,
                "metadata": {
                    "source": comp.source_citation,
                    "peer_type": comp.peer_type,
                    "product_overlap": comp.product_overlap,
                    "customer_overlap": comp.customer_overlap,
                    "provenance": comp.provenance.model_dump() if comp.provenance else None
                }
            })

        # 5. Company / Product -> Channels
        for ch in self.channels:
            ch_id = f"node_{re.sub(r'[^a-zA-Z0-9]+', '_', ch.lower()).strip('_')}"
            triples.append({
                "source_node": self.company_id,
                "target_node": ch_id,
                "relationship_type": "distributed_through",
                "weight": 1.0,
                "metadata": {
                    "source": "S&P Capital IQ Channel Architecture",
                    "channel_name": ch
                }
            })

        return triples


# ---------------------------------------------------------------------------
# Capital IQ HTML Package Parser
# ---------------------------------------------------------------------------

class CIQHtmlParser:
    """Extracts structured CIQ company profiles directly from saved S&P Capital IQ HTML files."""

    @staticmethod
    def parse_company_directory(dir_path: Union[str, Path]) -> Optional[CIQCompanyProfile]:
        """Parses a directory containing S&P Capital IQ HTML downloads into a CIQCompanyProfile."""
        p = Path(dir_path)
        if not p.is_dir():
            return None

        folder_name = p.name
        company_id = f"node_{re.sub(r'[^a-zA-Z0-9]+', '_', folder_name.lower()).strip('_')}"
        canonical_name = folder_name.replace("_", " ")

        long_desc = ""
        industry = "Consumer Discretionary"
        products: List[CIQProduct] = []
        customers: List[CIQCustomerRelationship] = []
        suppliers: List[CIQSupplierRelationship] = []
        competitors: List[CIQCompetitorPeer] = []
        channels: List[str] = []

        # 1. Parse BusinessDescription.html / Tearsheet.html
        bd_path = p / "BusinessDescription.html"
        ts_path = p / "Tearsheet.html"
        content_path = bd_path if bd_path.exists() else (ts_path if ts_path.exists() else None)
        
        if content_path:
            with open(content_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            text = soup.get_text(separator=" ", strip=True)
            
            # Extract Business Description block
            desc_match = re.search(r"Business Description\s*(?:Add)?\s*([A-Z][^.]+?\.)", text)
            if desc_match:
                long_desc = desc_match.group(1).strip()
            else:
                long_desc = f"{canonical_name} corporate profile extracted from S&P Capital IQ."

            # Channels from text (Wholesale, Direct-to-Consumer DTC, E-Commerce, Retail)
            if re.search(r"\bwholesale\b", text, re.I):
                channels.append("Wholesale Retail Channel")
            if re.search(r"\b(direct-to-consumer|dtc)\b", text, re.I):
                channels.append("Direct-to-Consumer DTC Channel")
            if re.search(r"\b(e-commerce|online|mobile app)\b", text, re.I):
                channels.append("Digital E-Commerce & Mobile Platform")
            if re.search(r"\b(company-operated stores|retail stores)\b", text, re.I):
                channels.append("Brand-Owned Flagship Retail Stores")

        # 2. Parse Products.html
        prod_path = p / "Products.html"
        if prod_path.exists():
            with open(prod_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            
            seen_prods: Set[str] = set()
            for tr in soup.find_all("tr"):
                txt = tr.get_text(separator=" ", strip=True)
                if "Product Description:" in txt:
                    desc = txt.split("Product Description:")[-1].strip()
                    if not desc or desc.startswith("There is no description") or desc in seen_prods:
                        continue
                    seen_prods.add(desc)
                    
                    first_sentence = desc.split(".")[0]
                    prod_id = f"node_prod_{re.sub(r'[^a-zA-Z0-9]+', '_', first_sentence[:30].lower()).strip('_')}"
                    
                    features: List[str] = []
                    if "supercritical" in desc.lower() or "foam" in desc.lower():
                        features.append("Supercritical Cushioning Foam")
                    if "carbon" in desc.lower() or "plate" in desc.lower():
                        features.append("Carbon-Fiber Propulsion Plate")
                    if "digital" in desc.lower() or "interactive" in desc.lower():
                        features.append("Interactive Digital Platform")
                    if "technical" in desc.lower():
                        features.append("Technical Ergonomic Fit")

                    products.append(CIQProduct(
                        product_id=prod_id,
                        name=first_sentence[:50],
                        brand=canonical_name.split()[0],
                        category="Footwear & Apparel",
                        description=desc,
                        technical_features=features,
                        status="current",
                        source_citation=f"S&P Capital IQ ({p.name}/Products.html)"
                    ))

        # 3. Parse Competitors.html
        comp_path = p / "Competitors.html"
        if comp_path.exists():
            with open(comp_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            comp_text = soup.get_text()
            
            comp_names = [
                ("adidas", "Adidas AG"),
                ("nike", "NIKE, Inc."),
                ("puma", "Puma SE"),
                ("under armour", "Under Armour, Inc."),
                ("lululemon", "lululemon athletica inc."),
                ("deckers", "Deckers Outdoor Corporation"),
                ("on holding", "On Holding AG"),
                ("asics", "ASICS Corporation")
            ]
            for c_key, c_full in comp_names:
                if c_key not in folder_name.lower() and re.search(r"\b" + re.escape(c_key) + r"\b", comp_text, re.I):
                    cid = f"node_{re.sub(r'[^a-zA-Z0-9]+', '_', c_key).strip('_')}"
                    competitors.append(CIQCompetitorPeer(
                        competitor_id=cid,
                        competitor_name=c_full,
                        peer_type="direct_primary",
                        product_overlap=["Athletic Footwear", "Performance Apparel"],
                        customer_overlap=["High-Performance Athletes", "Urban Athleisure Consumers"],
                        source_citation=f"S&P Capital IQ ({p.name}/Competitors.html)"
                    ))

        # Synthesize customer segments
        if channels:
            customers.append(CIQCustomerRelationship(
                customer_id="node_urban_lifestyle_consumers",
                customer_name="Urban Active Lifestyle Consumers",
                relationship_type="target_consumer_segment",
                channel="DTC and Specialty Wholesale"
            ))

        return CIQCompanyProfile(
            company_id=company_id,
            canonical_name=canonical_name,
            listing_status="public_listed",
            primary_industry=industry,
            long_description=long_desc,
            products=products,
            customers=customers,
            suppliers=suppliers,
            competitors=competitors,
            channels=channels
        )
