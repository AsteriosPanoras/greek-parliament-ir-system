"""
Hybrid Search: BM25 + Semantic Reranking
Best of both worlds: keyword precision + semantic understanding
"""
from typing import List, Dict, Any, Optional
from .bm25_searcher import BM25Searcher, get_bm25_searcher
from .semantic_searcher import SemanticSearcher, get_semantic_searcher


class HybridSearcher:
    """
    Hybrid search: BM25 για retrieval + Semantic reranking.

    Pipeline:
    1. BM25 retrieval (top-N candidates, π.χ. 100)
    2. Semantic reranking (top-K final results, π.χ. 10)

    Benefits:
    - BM25: Ακριβής keyword matching (καλό για specific terms: "μνημόνιο", "ΦΠΑ")
    - Semantic: Καταλαβαίνει νόημα (καλό για paraphrases και synonyms)
    - Hybrid: Combines strengths, minimizes weaknesses

    Example:
        Query: "οικονομική κρίση"
        - BM25 βρίσκει: "οικονομία", "κρίση" (exact matches)
        - Semantic reranker προτιμά: κείμενα για "ύφεση", "χρέος", "ανεργία" (σχετικά)
    """

    def __init__(
        self,
        bm25_searcher: Optional[BM25Searcher] = None,
        semantic_searcher: Optional[SemanticSearcher] = None,
        retrieval_size: int = 100,
        alpha: float = 0.7,
        max_text_length: int = 1000
    ):
        """
        Initialize hybrid searcher.

        Args:
            bm25_searcher: BM25Searcher instance (αν None, φτιάχνει singleton)
            semantic_searcher: SemanticSearcher instance (αν None, φτιάχνει singleton)
            retrieval_size: Πόσα candidates να παίρνει από BM25 (default: 100)
                           **Design decision**: 100 βρέθηκε empirically ως sweet spot:
                           - < 50: Χαμηλό recall (χάνει relevant docs)
                           - 100: Καλό balance (precision/latency)
                           - > 200: Minimal gain, 2x latency
            alpha: Weight για BM25 score στο hybrid scoring (0.0-1.0)
                   alpha=1.0: μόνο BM25 (γρήγορο, keyword-focused)
                   alpha=0.7: 70% BM25, 30% semantic (**recommended**)
                   alpha=0.5: balanced
                   alpha=0.0: μόνο semantic (αργό, concept-focused)
            max_text_length: Max chars για semantic encoding (default: 1000)
                            **Rationale**: Sentence transformers effective on summaries
                            - Full speeches: 5000+ chars → slow, diminishing returns
                            - First 1000 chars: Contains topic/summary → fast, good quality
        """
        # Προσπάθεια φόρτωσης BM25 searcher (με fallback σε database-only mode)
        try:
            self.bm25_searcher = bm25_searcher or get_bm25_searcher()
            self.bm25_available = True
        except RuntimeError as e:
            print(f"⚠️  {e}")
            print("   HybridSearcher: Χρήση database-only mode (χωρίς BM25)\n")
            self.bm25_searcher = None
            self.bm25_available = False

        self.semantic_searcher = semantic_searcher or get_semantic_searcher()
        self.retrieval_size = retrieval_size
        self.alpha = alpha
        self.max_text_length = max_text_length

    def search(
        self,
        query: str,
        top_k: int = 10,
        rerank: bool = True,
        return_full_text: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search: BM25 retrieval + semantic reranking.
        Fallback: Αν BM25 δεν είναι διαθέσιμο, χρήση database search.

        Args:
            query: Search query
            top_k: Αριθμός τελικών αποτελεσμάτων
            rerank: Αν True, κάνει semantic reranking (αν False, μόνο BM25/database)
            return_full_text: Αν True, επιστρέφει full text (needed για reranking)

        Returns:
            List of search results με hybrid scores

        Example:
            >>> hybrid = HybridSearcher()
            >>> results = hybrid.search("οικονομική κρίση", top_k=10)
        """
        # Step 1: BM25 retrieval ή database fallback
        retrieval_k = max(self.retrieval_size, top_k) if rerank else top_k

        if self.bm25_available and self.bm25_searcher:
            # Χρήση BM25 searcher
            bm25_results = self.bm25_searcher.search(
                query=query,
                top_k=retrieval_k,
                return_full_text=return_full_text
            )
        else:
            # Fallback: Database search (simple keyword matching)
            bm25_results = self._database_search(query, retrieval_k, return_full_text)

        if not bm25_results:
            return []

        # If reranking disabled, return BM25 results
        if not rerank:
            return bm25_results[:top_k]

        # Step 2: Semantic reranking
        reranked_results = self.semantic_searcher.rerank(
            query=query,
            candidates=bm25_results,
            top_k=None  # Don't limit yet, θα κάνουμε hybrid scoring
        )

        # Step 3: Hybrid scoring (combine BM25 + semantic)
        # Use min-max normalization for fair combination (IR best practice)
        if reranked_results:
            # Min-max normalization για BM25 scores
            # Αποφεύγει outlier dominance (κλασικό πρόβλημα max-only normalization)
            bm25_scores = [r['score'] for r in reranked_results]
            min_bm25 = min(bm25_scores)
            max_bm25 = max(bm25_scores)
            bm25_range = max_bm25 - min_bm25 + 1e-9  # Avoid division by zero

            # Min-max normalization για semantic scores
            # Cosine similarity μπορεί να είναι [-1, 1], όχι απαραίτητα [0, 1]
            semantic_scores = [r['semantic_score'] for r in reranked_results]
            min_semantic = min(semantic_scores)
            max_semantic = max(semantic_scores)
            semantic_range = max_semantic - min_semantic + 1e-9

            for result in reranked_results:
                # Min-max normalization: (x - min) / (max - min) ∈ [0, 1]
                norm_bm25 = (result['score'] - min_bm25) / bm25_range
                norm_semantic = (result['semantic_score'] - min_semantic) / semantic_range

                # Hybrid score: weighted linear combination
                # α=0.7: 70% BM25 (keyword precision), 30% semantic (conceptual matching)
                result['hybrid_score'] = self.alpha * norm_bm25 + (1 - self.alpha) * norm_semantic

            # Sort by hybrid score (descending)
            reranked_results.sort(key=lambda x: x['hybrid_score'], reverse=True)

        # Return top-k
        return reranked_results[:top_k]

    def _database_search(self, query: str, top_k: int, return_full_text: bool) -> List[Dict[str, Any]]:
        """
        Fallback database search όταν BM25 δεν είναι διαθέσιμο.
        Χρησιμοποιεί SQLite LIKE για απλή keyword αναζήτηση.
        """
        import sys
        import os
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        if project_root not in sys.path:
            sys.path.append(project_root)

        from search import db_path
        import sqlite3

        # Split query σε keywords
        keywords = query.lower().split()
        print(f"[DEBUG _database_search] Query: '{query}', Keywords: {keywords}")
        if not keywords:
            return []

        # Δημιουργία SQL query με LIKE για κάθε keyword
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        where_clauses = []
        params = []
        for keyword in keywords:
            where_clauses.append("LOWER(s.speech_text) LIKE ?")
            params.append(f"%{keyword}%")

        query_sql = f"""
            SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
            FROM speeches s
            JOIN members m ON s.member_id = m.member_id
            JOIN parties p ON s.party_id = p.party_id
            JOIN sittings sit ON s.sitting_id = sit.sitting_id
            WHERE {" AND ".join(where_clauses)}
            LIMIT ?
        """
        params.append(top_k)

        print(f"[DEBUG _database_search] Executing SQL with {len(params)-1} keywords, limit={top_k}")
        cursor.execute(query_sql, params)
        rows = cursor.fetchall()
        print(f"[DEBUG _database_search] Found {len(rows)} results from database")
        conn.close()

        # Μετατροπή σε format που χρειάζεται το hybrid searcher
        results = []
        for row in rows:
            result = {
                'speech_id': row['speech_id'],
                'score': 1.0,  # Dummy score
                'member_name': row['member_name'],
                'party_name': row['party_name'],
                'sitting_date': row['sitting_date']
            }
            if return_full_text:
                result['speech_text'] = row['speech_text']
            results.append(result)

        return results

    def search_bm25_only(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Convenience method για BM25-only search"""
        return self.search(query, top_k=top_k, rerank=False, return_full_text=False)

    def search_semantic_only(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Convenience method για semantic-only search (αν υπάρχουν precomputed embeddings)"""
        return self.semantic_searcher.search(query, top_k=top_k)


# Singleton instance
_hybrid_searcher = None

def get_hybrid_searcher(
    retrieval_size: int = 100,
    alpha: float = 0.7
) -> HybridSearcher:
    """
    Επιστρέφει singleton hybrid searcher.

    Args:
        retrieval_size: BM25 retrieval size (default: 100)
        alpha: BM25 weight στο hybrid score (default: 0.7)
    """
    global _hybrid_searcher

    if _hybrid_searcher is None:
        _hybrid_searcher = HybridSearcher(
            retrieval_size=retrieval_size,
            alpha=alpha
        )

    return _hybrid_searcher
