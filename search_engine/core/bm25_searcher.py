"""
BM25 Search Engine (Baseline)
State-of-the-art ranking algorithm για keyword-based search
"""
import numpy as np
import hashlib
from typing import List, Dict, Any, Optional

# --- ΝΕΑ ΠΡΟΣΕΓΓΙΣΗ: Εισαγωγή των ήδη φορτωμένων δεδομένων ---
# Το search.py είναι πλέον η "single source of truth" για τα δεδομένα του index.
# Αυτό το module απλώς τα χρησιμοποιεί.
import sys
import os

# Adjust path to import from the root 'search.py'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from search import bm25, metadata, speech_ids, get_speech_text, BM25_AVAILABLE
# -------------------------------------------------------------

from .preprocessing import get_preprocessor


class BM25Searcher:
    """
    BM25 search engine που χρησιμοποιεί τα κεντρικά, ήδη φορτωμένα δεδομένα.
    """

    def __init__(self):
        """
        Initialize BM25 searcher. Τα δεδομένα (bm25, metadata, etc.)
        είναι ήδη φορτωμένα από το module 'search'.
        """
        self.preprocessor = get_preprocessor()

        # Έλεγχος αν τα BM25 δεδομένα είναι διαθέσιμα
        if not BM25_AVAILABLE or bm25 is None:
            raise RuntimeError(
                "❌ BM25 index δεν είναι διαθέσιμο (ανεπαρκής μνήμη ή δεν βρέθηκε).\n"
                "   Χρησιμοποιήστε το HybridSearcher με database-only mode ή\n"
                "   απελευθερώστε μνήμη και επανεκκινήστε το app."
            )

        # Ανάθεση των ήδη φορτωμένων δεδομένων στις ιδιότητες της κλάσης
        self.bm25 = bm25
        self.speech_ids = speech_ids
        self.metadata = metadata
        print("     -> Ο BM25Searcher χρησιμοποιεί τα υπάρχοντα δεδομένα.")

    def search(
        self,
        query: str,
        top_k: int = 10,
        min_score: float = 0.01,
        return_full_text: bool = False,
        deduplicate: bool = True
    ) -> List[Dict[str, Any]]:
        """
        BM25 search με Greek **stemming** (NOT lemmatization).
        """
        # Preprocess query
        query_tokens = self.preprocessor.preprocess(query)

        if not query_tokens:
            return []

        # BM25 scoring
        scores = self.bm25.get_scores(query_tokens)

        # Get top indices - OPTIMIZED: argpartition instead of full sort
        candidate_k = min(top_k * 10, len(scores))

        if len(scores) <= candidate_k:
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices_unsorted = np.argpartition(scores, -candidate_k)[-candidate_k:]
            sorted_idx = np.argsort(scores[top_indices_unsorted])[::-1]
            top_indices = top_indices_unsorted[sorted_idx]

        # Collect results
        seen_speech_ids = set()
        seen_text_hashes = set() if deduplicate else None
        results = []

        for idx in top_indices:
            if len(results) >= top_k:
                break

            speech_id = self.speech_ids[idx]
            score = scores[idx]

            if score < min_score:
                continue
            if speech_id in seen_speech_ids:
                continue
            seen_speech_ids.add(speech_id)

            result = {
                'speech_id': speech_id,
                'score': float(score),
                'member_name': self.metadata[idx]['member_name'],
                'party_name': self.metadata[idx]['party_name'],
                'sitting_date': self.metadata[idx]['sitting_date'],
            }

            if return_full_text:
                speech_text = get_speech_text(speech_id)
                if deduplicate:
                    text_hash = hashlib.md5(speech_text.encode('utf-8')).hexdigest()
                    if text_hash in seen_text_hashes:
                        continue
                    seen_text_hashes.add(text_hash)
                result['speech_text'] = speech_text

            results.append(result)

        return results

    def get_query_tokens(self, query: str) -> List[str]:
        """
        Επιστρέφει τα preprocessed tokens του query.
        """
        return self.preprocessor.preprocess(query)


# Singleton instance
_bm25_searcher = None

def get_bm25_searcher() -> BM25Searcher:
    """
    Επιστρέφει singleton BM25 searcher.
    """
    global _bm25_searcher

    if _bm25_searcher is None:
        print("     -> Αρχικοποίηση του BM25Searcher...")
        _bm25_searcher = BM25Searcher()

    return _bm25_searcher
