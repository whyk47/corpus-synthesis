#!/usr/bin/env python3
"""Unit tests for S&P Capital IQ-Grounded Enterprise Ontology & Extractor."""

import pytest
from pathlib import Path
from corpus_synthesis.ciq_ontology import (
    CIQProduct,
    CIQCustomerRelationship,
    CIQSupplierRelationship,
    CIQCompetitorPeer,
    CIQCompanyProfile,
    CIQHtmlParser,
)
from corpus_synthesis.graph_db import VALID_RELATIONSHIP_TYPES


def test_ciq_product_and_triples():
    profile = CIQCompanyProfile(
        company_id="node_chagee",
        canonical_name="CHAGEE Singapore",
        primary_industry="Consumer Staples / Beverage",
        long_description="CHAGEE operates premium modern tea houses specializing in whole-leaf tea.",
        products=[
            CIQProduct(
                product_id="node_jasmine_green_milk_tea",
                name="Jasmine Green Milk Tea",
                brand="CHAGEE",
                category="Fresh Milk Tea",
                description="Signature green tea infused with fresh dairy milk and whole jasmine blossoms.",
                technical_features=["Zero Artificial Flavouring", "Whole-Leaf Teapresso Extraction"],
                status="current"
            )
        ],
        customers=[
            CIQCustomerRelationship(
                customer_id="node_cbd_office_workers",
                customer_name="CBD Office Professionals",
                relationship_type="target_consumer_segment",
                channel="Flagship TEA BAR & Mobile Pick-up"
            )
        ],
        suppliers=[
            CIQSupplierRelationship(
                supplier_id="node_yunnan_tea_cooperative",
                supplier_name="Yunnan High-Mountain Tea Cooperative",
                input_type="raw_material",
                supplied_goods="Single-Origin Whole-Leaf Green Tea",
                is_single_source=False
            )
        ],
        competitors=[
            CIQCompetitorPeer(
                competitor_id="node_chi_cha_san_chen",
                competitor_name="Chi Cha San Chen",
                peer_type="direct_primary",
                product_overlap=["Fresh-Brewed Teapresso", "Taro Milk Tea"],
                customer_overlap=["Tea Connoisseurs", "Young Professionals"]
            )
        ],
        channels=["Flagship Experience TEA BAR", "Corporate Pantry Subscription"]
    )

    triples = profile.to_graph_triples()
    assert len(triples) >= 5

    # Verify every generated relationship strictly complies with SQLite CHECK constraints
    for t in triples:
        rel = t["relationship_type"]
        assert rel in VALID_RELATIONSHIP_TYPES, f"Invalid relationship type: {rel}"
        assert t["source_node"].startswith("node_")
        assert t["target_node"].startswith("node_")


def test_ciq_html_parser_live_lululemon():
    live_ciq_dir = Path("archive/projects/nanyang_capital/research/capiq/01_Lululemon_Athletica_Inc_NasdaqGSLULU")
    if not live_ciq_dir.exists():
        pytest.skip("Live CIQ test directory not available")

    profile = CIQHtmlParser.parse_company_directory(live_ciq_dir)
    assert profile is not None
    assert "lululemon" in profile.canonical_name.lower()
    assert len(profile.products) > 0
    assert len(profile.channels) > 0
    assert len(profile.competitors) > 0

    triples = profile.to_graph_triples()
    assert len(triples) > 0
    for t in triples:
        assert t["relationship_type"] in VALID_RELATIONSHIP_TYPES
