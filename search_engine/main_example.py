#!/usr/bin/env python3
"""
Example Usage - Modular Search Engine
Δείχνει πώς να χρησιμοποιήσετε BM25, Semantic και Hybrid search
"""
import sys
import os

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from search_engine.core.bm25_searcher import get_bm25_searcher
from search_engine.core.semantic_searcher import get_semantic_searcher
from search_engine.core.hybrid_searcher import get_hybrid_searcher


def example_bm25_search():
    """
    Example 1: BM25 Search (Baseline)
    Καλό για: keyword queries, specific terms
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: BM25 SEARCH (BASELINE)")
    print("="*60)

    # Initialize BM25 searcher
    searcher = get_bm25_searcher()

    # Search
    query = "οικονομική κρίση"
    print(f"\n🔍 Query: '{query}'")

    results = searcher.search(query, top_k=5)

    # Display results
    print(f"\n📊 Found {len(results)} results:\n")
    for i, res in enumerate(results, 1):
        print(f"{i}. [Score: {res['score']:.4f}] {res['member_name']} ({res['party_name']})")
        print(f"   Date: {res['sitting_date']}")
        if 'speech_text' in res:
            print(f"   Text: {res['speech_text'][:200]}...")
        print()


def example_hybrid_search():
    """
    Example 2: Hybrid Search (BM25 + Semantic Reranking)
    Καλό για: όλα τα queries! Best of both worlds
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: HYBRID SEARCH (BM25 + RERANKING)")
    print("="*60)

    # Initialize hybrid searcher
    searcher = get_hybrid_searcher(
        retrieval_size=100,  # Top-100 από BM25
        alpha=0.7            # 70% BM25, 30% semantic
    )

    # Search
    query = "οικονομική ανάπτυξη"
    print(f"\n🔍 Query: '{query}'")

    results = searcher.search(query, top_k=5, rerank=True)

    # Display results
    print(f"\n📊 Found {len(results)} results:\n")
    for i, res in enumerate(results, 1):
        bm25_score = res.get('score', 0)
        semantic_score = res.get('semantic_score', 0)
        hybrid_score = res.get('hybrid_score', 0)

        print(f"{i}. [Hybrid: {hybrid_score:.4f} | BM25: {bm25_score:.4f} | Semantic: {semantic_score:.4f}]")
        print(f"   {res['member_name']} ({res['party_name']})")
        print(f"   Date: {res['sitting_date']}")
        print()


def example_comparison():
    """
    Example 3: Compare BM25 vs Hybrid
    Δείτε τη διαφορά στα rankings!
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: BM25 vs HYBRID COMPARISON")
    print("="*60)

    query = "ανεργία νέων"
    print(f"\n🔍 Query: '{query}'")

    # BM25 search
    bm25_searcher = get_bm25_searcher()
    bm25_results = bm25_searcher.search(query, top_k=5, return_full_text=False)

    # Hybrid search
    hybrid_searcher = get_hybrid_searcher()
    hybrid_results = hybrid_searcher.search(query, top_k=5, rerank=True)

    # Compare
    print("\n📊 BM25 RESULTS:")
    for i, res in enumerate(bm25_results, 1):
        print(f"{i}. [Score: {res['score']:.4f}] {res['member_name']}")

    print("\n📊 HYBRID RESULTS (BM25 + Semantic):")
    for i, res in enumerate(hybrid_results, 1):
        print(f"{i}. [Score: {res.get('hybrid_score', 0):.4f}] {res['member_name']}")

    print("\n💡 Notice: Hybrid reranking μπορεί να αλλάξει τη σειρά!")


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print("MODULAR SEARCH ENGINE - EXAMPLES")
    print("="*70)

    # Example 1: BM25 (always works)
    example_bm25_search()

    # Example 2: Hybrid (needs sentence-transformers)
    try:
        example_hybrid_search()
    except Exception as e:
        print(f"\n⚠️  Hybrid search failed: {e}")
        print("   Install: pip install sentence-transformers")

    # Example 3: Comparison
    try:
        example_comparison()
    except Exception as e:
        print(f"\n⚠️  Comparison failed: {e}")

    print("\n" + "="*70)
    print("✅ EXAMPLES COMPLETED")
    print("="*70)
    print("\n💡 Tip: Για production, χρησιμοποιήστε hybrid_searcher με α=0.7")


if __name__ == '__main__':
    main()
