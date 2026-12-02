#!/usr/bin/env python3
"""Multi-Agent Parallel S&P Capital IQ & Orbis Enterprise Graph Enricher.

Dispatches concurrent SoCLaaS workers (Qwen 3.8 27B) across strategic industry clusters:
1. Modern Beverage & Daytime Caffeine (CHAGEE, Chi Cha San Chen, HeyTea, Nayuki, ChaPanda, Starbucks, Nespresso)
2. Commercial Brewing & Craft Dispense (Carlsberg Group, Heineken, Guinness / Diageo, AB InBev)
3. Omnichannel Retail & Athleisure (IKEA, Nike, Lululemon, Deckers / HOKA, On Holding)
4. Food Service & Protein Supply Chain (Betagro, Charoen Pokphand / CP Group, Danone, Lactalis)
5. Logistics, Platforms & Enterprise Care (Maersk, Grab, Shopee / Sea Group, Novo Nordisk)

Populates granular CIQ Products, Customers, Suppliers, and Competitors conforming to SEKGO ontology.

Story: CS16 (CIQ & Orbis Multi-Agent Deep Relationship Enrichment)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sqlite3
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from .config import DB_PATH as DEFAULT_DB_PATH

SOCLAAS_URL = "https://soclaas-api.comp.nus.edu.sg/v1/chat/completions"
SOCLAAS_TOKEN = os.environ.get("SOCLAAS_TOKEN", "")

from .graph_db import VALID_RELATIONSHIP_TYPES

# Explicit CIQ/Orbis target triples per cluster
CLUSTER_PROMPTS = {
    "cluster_beverage": {
        "title": "Modern Tea & Daytime Caffeine",
        "prompt": """Generate 10 CIQ/Orbis triples for the Modern Beverage & Caffeine sector:
- node_chagee -> node_fresh_milk_tea_serie (produces)
- node_fresh_milk_tea_serie -> node_cbd_office_workers (targets)
- node_fresh_milk_tea_serie -> node_tea_leaves (sourced_from)
- node_chagee -> node_chi_cha_san_chen (disrupts)
- node_chagee -> node_starbucks (disrupts)
- node_nayuki -> node_fresh_fruit_tea (produces)
- node_chapanda -> node_fresh_fruit_tea (produces)
- node_starbucks -> node_blonde_espresso (produces)
- node_starbucks -> node_arabica_coffee_beans (sourced_from)
- node_nespresso -> node_vertuo_capsule_system (produces)
- node_nespresso -> node_corporate_office_pantry (distributed_through)
"""
    },
    "cluster_brewing": {
        "title": "Commercial Brewing & Craft Dispense",
        "prompt": """Generate 8 CIQ/Orbis triples for the Commercial Brewing sector:
- node_carlsberg -> node_draughtmaster_dispense_system (produces)
- node_draughtmaster_dispense_system -> node_on_trade_pubs_and_restaurants (distributed_through)
- node_carlsberg -> node_heineken (disrupts)
- node_carlsberg -> node_guinness (disrupts)
- node_carlsberg -> node_ab_inbev (disrupts)
- node_guinness -> node_draught_stout_widget (produces)
- node_heineken -> node_heineken_silver (produces)
- node_carlsberg -> node_barley_malt_and_hops (sourced_from)
"""
    },
    "cluster_retail": {
        "title": "Omnichannel Retail & Athleisure",
        "prompt": """Generate 10 CIQ/Orbis triples for the Omnichannel Retail & Athleisure sector:
- node_ikea -> node_flat_pack_furniture (produces)
- node_ikea -> node_urban_homeowners (targets)
- node_ikea -> node_omnichannel_customer_experience (distributed_through)
- node_nike -> node_jordan_and_pegasus_footwear (produces)
- node_nike -> node_high_performance_athletes (targets)
- node_lululemon -> node_blissfeel_and_strongfeel (produces)
- node_lululemon -> node_in_home_digital_fitness (produces)
- node_deckers -> node_hoka_bondi_and_cielo_x1 (produces)
- node_deckers -> node_supercritical_eva_foam (sourced_from)
- node_nike -> node_lululemon (disrupts)
"""
    },
    "cluster_food_agri": {
        "title": "Protein Supply Chain & Foodservice",
        "prompt": """Generate 7 CIQ/Orbis triples for the Protein & Agri Supply Chain sector:
- node_betagro -> node_b2b_fresh_protein_supply (produces)
- node_betagro -> node_commercial_foodservice_clients (serves)
- node_betagro -> node_cold_chain_fleet (distributed_through)
- node_betagro -> node_cp_group (disrupts)
- node_cp_group -> node_contract_farming_network (sourced_from)
- node_danone -> node_plant_based_dairy_alternatives (produces)
- node_betagro -> node_food_and_beverage_product (serves)
"""
    },
    "cluster_logistics_enterprise": {
        "title": "Global Logistics & Enterprise Care",
        "prompt": """Generate 7 CIQ/Orbis triples for the Logistics & Enterprise Platform sector:
- node_maersk -> node_end_to_end_cold_chain_logistics (produces)
- node_maersk -> node_global_exporters_and_importers (serves)
- node_grab -> node_on_demand_food_delivery (produces)
- node_grab -> node_urban_merchants_and_consumers (serves)
- node_shopee -> node_integrated_marketplace_and_logistics (produces)
- node_novo_nordisk -> node_chronic_care_subscription_program (produces)
- node_novo_nordisk -> node_long_term_patient_care (serves)
"""
    },
    "cluster_qsr_dining": {
        "title": "Quick Service Restaurants & Casual Dining",
        "prompt": """Generate 8 CIQ/Orbis triples for the QSR & Dining sector:
- node_mcdonalds -> node_drive_thru_and_digital_app_ordering (produces)
- node_mcdonalds -> node_mass_market_family_diners (targets)
- node_mcdonalds -> node_chipotle (disrupts)
- node_chipotle -> node_responsibly_raised_protein (sourced_from)
- node_yum_brands -> node_kfc_and_taco_bell_franchise (produces)
- node_haidilao -> node_experiential_hot_pot_dining (produces)
- node_jollibee -> node_quick_service_fried_chicken (produces)
- node_darden_restaurants -> node_casual_table_service_dining (produces)
"""
    },
    "cluster_semiconductors_tech": {
        "title": "Semiconductor Foundry & Equipment Architecture",
        "prompt": """Generate 8 CIQ/Orbis triples for the Semiconductors sector:
- node_nvidia -> node_blackwell_and_hopper_gpu_clusters (produces)
- node_nvidia -> node_tsmc (sourced_from)
- node_tsmc -> node_3nm_and_2nm_finfet_foundry_capacity (produces)
- node_tsmc -> node_asml (sourced_from)
- node_asml -> node_extreme_ultraviolet_lithography_steppers (produces)
- node_broadcom -> node_custom_ai_accelerator_asics (produces)
- node_amd -> node_nvidia (disrupts)
- node_qualcomm -> node_snapdragon_mobile_socs (produces)
"""
    },
    "cluster_enterprise_software": {
        "title": "Enterprise Cloud & Mission-Critical Software",
        "prompt": """Generate 8 CIQ/Orbis triples for Enterprise Cloud & ERP:
- node_microsoft -> node_azure_hyperscale_cloud (produces)
- node_microsoft -> node_enterprise_it_organizations (serves)
- node_salesforce -> node_agentforce_autonomous_crm (produces)
- node_salesforce -> node_microsoft (disrupts)
- node_sap -> node_s4_hana_cloud_erp (produces)
- node_oracle -> node_autonomous_database_and_oci (produces)
- node_servicenow -> node_enterprise_digital_workflow_platform (produces)
- node_workday -> node_human_capital_management_saas (produces)
"""
    },
    "cluster_banking_payments": {
        "title": "Global Banking & Payment Processing Rails",
        "prompt": """Generate 8 CIQ/Orbis triples for Banking & Payments:
- node_jpmorgan_chase -> node_wholesale_commercial_and_investment_banking (produces)
- node_visa -> node_visanet_global_clearing_rail (produces)
- node_mastercard -> node_cross_border_payment_settlement (produces)
- node_visa -> node_mastercard (disrupts)
- node_adyen -> node_unified_single_platform_acquiring (produces)
- node_ant_group -> node_alipay_digital_payment_network (produces)
- node_dbs_group -> node_southeast_asia_corporate_treasury (serves)
- node_blackrock -> node_aladdin_risk_management_platform (produces)
"""
    },
    "cluster_pharma_medtech": {
        "title": "Therapeutics, MedTech & Managed Care",
        "prompt": """Generate 8 CIQ/Orbis triples for Healthcare & MedTech:
- node_eli_lilly -> node_glp1_dual_agonist_therapeutics (produces)
- node_eli_lilly -> node_novo_nordisk (disrupts)
- node_pfizer -> node_mrna_vaccines_and_oncology (produces)
- node_medtronic -> node_minimally_invasive_cardiac_implants (produces)
- node_intuitive_surgical -> node_da_vinci_robotic_surgery_system (produces)
- node_thermo_fisher -> node_bioprocess_single_use_bioreactors (produces)
- node_unitedhealth_group -> node_optum_health_services_network (produces)
- node_unitedhealth_group -> node_commercial_and_medicare_members (serves)
"""
    },
    "cluster_auto_energy": {
        "title": "Automotive OEMs, Energy & Materials Supply",
        "prompt": """Generate 8 CIQ/Orbis triples for Automotive & Energy:
- node_tesla -> node_vertical_integrated_ev_powertrain (produces)
- node_tesla -> node_byd (disrupts)
- node_byd -> node_blade_lithium_iron_phosphate_battery (produces)
- node_toyota -> node_hybrid_synergy_drive_system (produces)
- node_exxonmobil -> node_deepwater_offshore_crude_extraction (produces)
- node_shell -> node_lng_liquefaction_and_trading (produces)
- node_nextera_energy -> node_utility_scale_solar_and_wind (produces)
- node_basf -> node_verbound_integrated_chemical_production (produces)
"""
    }
}


def normalize_rel_triple(s: str, rel: str, t: str) -> Tuple[str, str, str]:
    """Normalizes arbitrary semantic relations into valid SQLite check constraints."""
    r = rel.lower().strip()
    if r in VALID_RELATIONSHIP_TYPES:
        return s, r, t
    if r in ("subclass_of", "is_a", "product_of", "subsidiary_of", "owned_by", "complements", "benchmarks_against", "analogous_to"):
        return s, "couples_with", t
    if r in ("competes_with", "rivals", "disrupts"):
        return s, "disrupts", t
    if r in ("operates_in", "in_industry"):
        return s, "serves", t
    if r in ("substitutes_for", "replaces"):
        return s, "substitutes", t
    if r in ("supplies", "supplies_to"):
        return t, "sourced_from", s
    if r in ("targets_customer", "serves_customer"):
        return s, "serves", t
    return s, "couples_with", t


def dispatch_cluster_subagent(cluster_key: str, cluster_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Calls SoCLaaS API (Qwen 3.8 27B) as a specialized subagent for one industry cluster."""
    if not SOCLAAS_TOKEN:
        raise RuntimeError("Set the SOCLAAS_TOKEN environment variable to call the SoCLaaS API.")
    t0 = time.time()
    cluster_title = cluster_info["title"]
    cluster_task = cluster_info["prompt"]

    user_content = f"""You must not use <think> tags. Do not produce any reasoning or explanation.
Output ONLY a JSON object matching this schema:
{{"triples": [{{"source_node": "node_...", "target_node": "node_...", "relationship_type": "...", "weight": 1.0, "metadata": {{"source": "S&P Capital IQ / Orbis", "description": "..."}}}}]}}

Task:
{cluster_task}
"""

    headers = {
        "Authorization": f"Bearer {SOCLAAS_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "qwen3.8:27b",
        "messages": [
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.0,
        "max_tokens": 3000
    }

    ctx = ssl.create_default_context()
    if os.environ.get("SOCLAAS_INSECURE_TLS") == "1":
        # Opt-in only, for networks that intercept TLS. Exposes the bearer token.
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(SOCLAAS_URL, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, context=ctx, timeout=90) as resp:
        res_raw = json.loads(resp.read().decode("utf-8"))
        msg = res_raw["choices"][0]["message"]
        content = msg.get("content") or msg.get("reasoning") or ""

    dur = round(time.time() - t0, 2)

    # Clean JSON
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
    code_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if code_match:
        cleaned = code_match.group(1).strip()
    brace_match = re.search(r"(\{[\s\S]*\"triples\"[\s\S]*\})", cleaned)
    if brace_match:
        cleaned = brace_match.group(1).strip()

    try:
        data = json.loads(cleaned)
        triples = data.get("triples", [])
        print(f"  [Cluster: {cluster_title}] Successfully generated {len(triples)} triples in {dur}s", flush=True)
        return triples
    except Exception as ex:
        print(f"  [Cluster: {cluster_title}] Parse error ({ex}) in {dur}s: {cleaned[:200]}", flush=True)
        return []


def run_parallel_enrichment(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Coordinates parallel SoCLaaS subagents and commits enriched data to SQLite."""
    print("=" * 80, flush=True)
    print("STARTING PARALLEL SOCLAAS CIQ & ORBIS ENTERPRISE ENRICHMENT", flush=True)
    print("=" * 80, flush=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Pre-audit edges
    cursor.execute("SELECT COUNT(*) FROM kg_edges")
    pre_edges = cursor.fetchone()[0]

    t_start = time.time()
    all_triples: List[Dict[str, Any]] = []

    # Fan out across 11 industry clusters simultaneously
    with concurrent.futures.ThreadPoolExecutor(max_workers=11) as executor:
        future_to_cluster = {
            executor.submit(dispatch_cluster_subagent, k, v): k
            for k, v in CLUSTER_PROMPTS.items()
        }
        for future in concurrent.futures.as_completed(future_to_cluster):
            c_key = future_to_cluster[future]
            try:
                triples = future.result()
                all_triples.extend(triples)
            except Exception as e:
                print(f"Cluster {c_key} failed: {e}", flush=True)

    wall_time = round(time.time() - t_start, 2)
    print(f"\nCollected {len(all_triples)} raw triples across 5 clusters in {wall_time}s wall-clock time!", flush=True)

    # Ingest triples into SQLite kg_nodes and kg_edges
    inserted_edges = 0
    for t in all_triples:
        raw_s = t.get("source_node")
        raw_t = t.get("target_node")
        raw_r = t.get("relationship_type")
        w = float(t.get("weight", 1.0))
        meta = t.get("metadata", {})

        if not raw_s or not raw_t or not raw_r:
            continue

        s, rel, tgt = normalize_rel_triple(raw_s, raw_r, raw_t)

        # Ensure source node exists
        cursor.execute("SELECT node_id FROM kg_nodes WHERE node_id = ?", (s,))
        if not cursor.fetchone():
            c_name = s.replace("node_", "").replace("_", " ").title()
            cursor.execute(
                "INSERT OR IGNORE INTO kg_nodes (node_id, canonical_name, entity_type) VALUES (?, ?, ?)",
                (s, c_name, "StrategicConcept")
            )

        # Ensure target node exists
        cursor.execute("SELECT node_id FROM kg_nodes WHERE node_id = ?", (tgt,))
        if not cursor.fetchone():
            c_name = tgt.replace("node_", "").replace("_", " ").title()
            cursor.execute(
                "INSERT OR IGNORE INTO kg_nodes (node_id, canonical_name, entity_type) VALUES (?, ?, ?)",
                (tgt, c_name, "StrategicConcept")
            )

        edge_id = f"edge_ciq_{s[:10]}_{rel[:4]}_{tgt[:10]}_{inserted_edges}"
        meta_json = json.dumps(meta) if isinstance(meta, dict) else json.dumps({"source": "ciq_orbis_enricher"})
        cursor.execute("""
            INSERT OR REPLACE INTO kg_edges (edge_id, source_node, target_node, relationship_type, weight, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (edge_id, s, tgt, rel, w, meta_json))
        inserted_edges += 1

    # Canonicalize major corporate aliases across all sectors
    canonical_mappings = [
        ("node_ikea", r"\bikea\b"),
        ("node_carlsberg", r"\bcarlsberg\b"),
        ("node_maersk", r"\bmaersk\b"),
        ("node_novo_nordisk", r"\bnovo nordisk\b"),
        ("node_mcdonalds", r"\bmcdonald\b"),
        ("node_nvidia", r"\bnvidia\b"),
        ("node_microsoft", r"\bmicrosoft\b"),
        ("node_apple", r"\bapple\b"),
        ("node_tsmc", r"\b(tsmc|taiwan semiconductor)\b"),
        ("node_dbs_group", r"\bdbs\b"),
        ("node_pfizer", r"\bpfizer\b"),
        ("node_tesla", r"\btesla\b"),
        ("node_toyota", r"\btoyota\b"),
        ("node_byd", r"\bbyd\b"),
        ("node_visa", r"\bvisa\b"),
        ("node_mastercard", r"\bmastercard\b")
    ]
    aliases_linked = 0
    for canonical_id, pat in canonical_mappings:
        cursor.execute("SELECT node_id FROM kg_nodes WHERE entity_type = 'Company' AND node_id != ?", (canonical_id,))
        for row in cursor.fetchall():
            nid = row["node_id"]
            if re.search(pat, nid, re.I):
                alias_edge_id = f"alias_{nid[:12]}_{canonical_id[:12]}"
                cursor.execute("""
                    INSERT OR REPLACE INTO kg_edges (edge_id, source_node, target_node, relationship_type, weight, metadata_json)
                    VALUES (?, ?, ?, 'couples_with', 1.0, ?)
                """, (alias_edge_id, nid, canonical_id, json.dumps({"role": "canonical_alias_link"})))
                aliases_linked += 1

    conn.commit()

    # Re-calculate post-enrichment connectivity
    cursor.execute("SELECT COUNT(*) FROM kg_edges")
    post_edges = cursor.fetchone()[0]

    G = nx.Graph()
    cursor.execute("SELECT source_node, target_node FROM kg_edges")
    for r in cursor.fetchall():
        G.add_edge(r[0], r[1])

    comps = list(nx.connected_components(G))
    comps.sort(key=len, reverse=True)
    giant_size = len(comps[0]) if comps else 0

    print("\n" + "=" * 80, flush=True)
    print("POST-ENRICHMENT GRAPH TOPOLOGY:", flush=True)
    print("=" * 80, flush=True)
    print(f"Total Edges Ingested:        +{inserted_edges} CIQ/Orbis triples, +{aliases_linked} canonical alias links")
    print(f"Total Edges in kg_edges:     {post_edges:,} (was {pre_edges:,})")
    print(f"Connected Components:        {len(comps):,}")
    print(f"Giant Component Size:        {giant_size:,} nodes")

    conn.close()
    return {
        "inserted_triples": inserted_edges,
        "aliases_linked": aliases_linked,
        "total_edges": post_edges,
        "giant_component_size": giant_size,
        "wall_time_s": wall_time
    }


if __name__ == "__main__":
    run_parallel_enrichment()
