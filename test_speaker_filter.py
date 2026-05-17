#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test για να δούμε γιατί το speaker filter δεν δουλεύει
"""
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Test το hybrid searcher
from search_engine.core.hybrid_searcher import get_hybrid_searcher

print("=" * 60)
print("TEST SPEAKER FILTER")
print("=" * 60)

# Test search με "εινα"
query = "είναι"
speaker = "αβραμακης αντωνιου ελευθεριος"

print(f"\nQuery: '{query}'")
print(f"Speaker filter: '{speaker}'")

print("\nSearching...")
hybrid_searcher = get_hybrid_searcher(retrieval_size=500)
results = hybrid_searcher.search(query, top_k=500, rerank=True, return_full_text=False)

print(f"Found {len(results)} results")

if results:
    print("\nFirst 5 results:")
    for i, res in enumerate(results[:5], 1):
        member_name = res.get('member_name', 'N/A')
        party_name = res.get('party_name', 'N/A')
        print(f"\n{i}. member_name: '{member_name}'")
        print(f"   party_name: '{party_name}'")
        print(f"   score: {res.get('score', 0):.4f}")

        # Check if speaker matches
        if member_name:
            if speaker.lower() in member_name.lower():
                print(f"   ✓ MATCH!")
            else:
                print(f"   ✗ NO MATCH")

    # Count matches
    matches = sum(1 for r in results if r.get('member_name') and speaker.lower() in r['member_name'].lower())
    print(f"\nTotal matches with speaker filter: {matches}/{len(results)}")

print("\n" + "=" * 60)
