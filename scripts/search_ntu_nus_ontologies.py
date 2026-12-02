#!/usr/bin/env python3
"""Search NTU and NUS licensed databases and journals for business/consulting ontologies."""

import sys
from pathlib import Path

from corpus_synthesis import config

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = config.HOME

config.require_adapters(["primo", "summon"])

import primo
import summon

print("=" * 70)
print("1. SEARCHING NTU PRIMO VE (OneSearch Licensed Academic Journals)")
print("=" * 70)

primo_queries = [
    "enterprise ontology business architecture strategy",
    "business model ontology e3value partner ecosystem",
    "consulting strategy ontology decision support",
]

for q in primo_queries:
    print(f"\n--- NTU Primo Query: '{q}' ---")
    try:
        results = primo.search(q, max_n=3, articles=True, peer_reviewed=True)
        if not results:
            print("  No direct results, trying simplified query...")
            words = q.split()[:3]
            results = primo.search(" ".join(words), max_n=3, articles=True, peer_reviewed=True)
        for i, r in enumerate(results[:3], 1):
            title = r.get("title", "Untitled")
            authors = ", ".join(r.get("authors", []))
            year = r.get("year", "n.d.")
            journal = r.get("meta", {}).get("journal", "Unknown Journal")
            doi = r.get("meta", {}).get("doi", "N/A")
            print(f"[{i}] {title}")
            print(f"    Authors: {authors} ({year}) | Journal: {journal}")
            print(f"    DOI: {doi}")
    except Exception as e:
        print(f"  Error querying Primo: {e}")

print("\n" + "=" * 70)
print("2. SEARCHING NUS LIBRARIES SUMMON (ProQuest Summon Academic Articles)")
print("=" * 70)

summon_queries = [
    "enterprise ontology",
    "business model ontology",
    "business ecosystem ontology",
]

for q in summon_queries:
    print(f"\n--- NUS Summon Query: '{q}' ---")
    try:
        results = summon.search(q, max_n=3)
        for i, r in enumerate(results[:3], 1):
            title = r.get("title", "Untitled")
            authors = ", ".join(r.get("authors", []))
            year = r.get("year", "n.d.")
            journal = r.get("meta", {}).get("journal", "Unknown Journal")
            doi = r.get("meta", {}).get("doi", "N/A")
            print(f"[{i}] {title}")
            print(f"    Authors: {authors} ({year}) | Journal: {journal}")
            print(f"    DOI: {doi}")
    except Exception as e:
        print(f"  Error querying Summon: {e}")
