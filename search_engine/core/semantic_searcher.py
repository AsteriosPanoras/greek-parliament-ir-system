"""
Semantic Search με Sentence Embeddings
Για semantic similarity και reranking
"""
import numpy as np
from typing import List, Dict, Any, Optional
import os
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearcher:
    """
    Semantic search με multilingual sentence embeddings.

    Features:
    - Multilingual sentence embeddings (supports Greek)
    - Cosine similarity για semantic matching
    - Precomputed embeddings για ταχύτητα (optional)
    - Can be used standalone ή για reranking

    Design Decision - On-the-fly vs Precomputed:
    ============================================
    **On-the-fly encoding (current approach)**:
    - ✅ No storage overhead (~2GB για 1.28M speeches)
    - ✅ Works out-of-the-box (no preprocessing)
    - ✅ Fresh embeddings (no staleness)
    - ⚠️ Slower (~500ms για 100 candidates)

    **Precomputed embeddings** (alternative):
    - ✅ Fast reranking (~50ms)
    - ⚠️ 2GB RAM usage
    - ⚠️ Requires offline preprocessing (~4-6 hours)
    - ⚠️ Not suitable για dynamic corpora

    **Conclusion**: On-the-fly optimal για academic prototype με
    retrieval_size=100. For production με millions of queries,
    consider precomputed + approximate search (FAISS/HNSW).
    """

    def __init__(
        self,
        model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2',
        embeddings_path: Optional[str] = None,
        device: str = 'cpu'
    ):
        """
        Initialize semantic searcher.

        Args:
            model_name: Sentence transformer model (default: multilingual που υποστηρίζει Greek)
            embeddings_path: Path σε precomputed embeddings (optional)
            device: 'cpu' ή 'cuda'
        """
        self.model_name = model_name
        self.device = device
        self.embeddings_path = embeddings_path

        # Load model
        print(f" [5/5] Φόρτωση σημασιολογικού μοντέλου: {model_name}...")
        print("     [DEBUG] Εκτελείται η εντολή: SentenceTransformer(...)")
        self.model = SentenceTransformer(model_name, device=device)
        print("     [DEBUG] Η εντολή SentenceTransformer(...) ολοκληρώθηκε.")
        print(f"     ✅ Το μοντέλο φορτώθηκε στη συσκευή: {device}")

        # Load precomputed embeddings (αν υπάρχουν)
        self.speech_embeddings = None
        self.speech_ids = None
        self.metadata = None

        if embeddings_path and os.path.exists(embeddings_path):
            self._load_embeddings()

    def _load_embeddings(self):
        """Load precomputed speech embeddings"""
        print(f"⚡ Loading precomputed embeddings από {self.embeddings_path}...")

        with open(self.embeddings_path, 'rb') as f:
            data = pickle.load(f)
            self.speech_embeddings = data['embeddings']
            self.speech_ids = data['speech_ids']
            self.metadata = data.get('metadata', None)

        print(f"✅ Loaded {len(self.speech_ids):,} speech embeddings")

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode query σε embedding vector.

        Args:
            query: Search query

        Returns:
            Embedding vector (numpy array)
        """
        return self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Batch encoding για πολλά κείμενα.

        Args:
            texts: List of texts
            batch_size: Batch size για encoding

        Returns:
            Embeddings matrix (numpy array)
        """
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Semantic search στα precomputed embeddings.

        Args:
            query: Search query
            top_k: Αριθμός αποτελεσμάτων

        Returns:
            List of results με semantic similarity scores

        Note:
            Χρειάζεται precomputed embeddings (embeddings_path στο __init__)
        """
        if self.speech_embeddings is None:
            raise ValueError("No precomputed embeddings! Run build_semantic_index.py first.")

        # Encode query
        query_embedding = self.encode_query(query).reshape(1, -1)

        # Cosine similarity
        similarities = cosine_similarity(query_embedding, self.speech_embeddings)[0]

        # Top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Build results
        results = []
        for idx in top_indices:
            result = {
                'speech_id': self.speech_ids[idx],
                'score': float(similarities[idx]),
            }

            # Add metadata αν υπάρχουν
            if self.metadata:
                result.update({
                    'member_name': self.metadata[idx]['member_name'],
                    'party_name': self.metadata[idx]['party_name'],
                    'sitting_date': self.metadata[idx]['sitting_date'],
                })

            results.append(result)

        return results

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        text_field: str = 'speech_text',
        max_length: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidates με semantic similarity.

        Args:
            query: Search query
            candidates: List of candidate results (από BM25)
            top_k: Αριθμός τελικών αποτελεσμάτων (None = όλα)
            text_field: Field name που περιέχει το κείμενο
            max_length: Max chars per text για encoding (default: 1000)
                       **Design rationale**:
                       - Sentence transformers: max 512 tokens (~2000 chars)
                       - Truncation @1000: preserves topic, reduces latency
                       - Empirical: topic/summary usually in first 1000 chars

        Returns:
            Reranked results με updated scores

        Example:
            >>> bm25_results = bm25_searcher.search(query, top_k=100)
            >>> reranked = semantic_searcher.rerank(query, bm25_results, top_k=10)
        """
        if not candidates:
            return []

        # Encode query
        query_embedding = self.encode_query(query).reshape(1, -1)

        # Extract and truncate texts από candidates
        # Truncation: Reduces encoding time by ~3-5x, minimal relevance loss
        texts = [c[text_field][:max_length] for c in candidates]

        # Encode candidate texts (batch processing για efficiency)
        candidate_embeddings = self.encode_texts(texts)

        # Cosine similarity
        similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]

        # Add semantic scores στα candidates
        for i, candidate in enumerate(candidates):
            candidate['semantic_score'] = float(similarities[i])

        # Sort by semantic score
        reranked = sorted(candidates, key=lambda x: x['semantic_score'], reverse=True)

        # Top-k
        if top_k:
            reranked = reranked[:top_k]

        return reranked


# Singleton instance
_semantic_searcher = None

def get_semantic_searcher(
    model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2',
    embeddings_path: Optional[str] = None,
    device: str = 'cpu'
) -> SemanticSearcher:
    """
    Επιστρέφει singleton semantic searcher.

    Args:
        model_name: Sentence transformer model
        embeddings_path: Path σε precomputed embeddings
        device: 'cpu' ή 'cuda'
    """
    global _semantic_searcher

    if _semantic_searcher is None:
        _semantic_searcher = SemanticSearcher(model_name, embeddings_path, device)

    return _semantic_searcher
