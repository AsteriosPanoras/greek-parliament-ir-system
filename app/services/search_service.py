"""
Search Service - Γρήγορη αναζήτηση με BM25 index.
Χρησιμοποιεί pre-built BM25 index αντί για αργά SQL LIKE queries.
"""
import os
import pickle
import numpy as np
import sqlite3
import unicodedata

# --- Paths ---
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
index_dir = os.path.join(project_root, 'search_index')
db_path = os.path.join(project_root, 'speeches.db')

# --- Global variables (lazy loading) ---
_bm25 = None
_speech_ids = None
_metadata = None
_stemmer = None


def _load_index():
    """Lazy load του BM25 index."""
    global _bm25, _speech_ids, _metadata

    if _bm25 is not None:
        return True

    bm25_path = os.path.join(index_dir, 'bm25.pkl')
    ids_path = os.path.join(index_dir, 'speech_ids.pkl')
    meta_path = os.path.join(index_dir, 'metadata.pkl')

    if not os.path.exists(bm25_path):
        print(f"[SEARCH SERVICE] BM25 index not found at {bm25_path}")
        return False

    print("[SEARCH SERVICE] Loading BM25 index...")
    with open(bm25_path, 'rb') as f:
        _bm25 = pickle.load(f)

    with open(ids_path, 'rb') as f:
        _speech_ids = pickle.load(f)

    with open(meta_path, 'rb') as f:
        _metadata = pickle.load(f)

    print(f"[SEARCH SERVICE] Loaded {len(_speech_ids):,} speeches")
    return True


def _get_stemmer():
    """Lazy load του Greek stemmer."""
    global _stemmer
    if _stemmer is None:
        import Stemmer
        _stemmer = Stemmer.Stemmer('greek')
    return _stemmer


def _remove_accents(text):
    """Αφαιρεί τόνους από ελληνικό κείμενο."""
    if not text:
        return text
    nfd = unicodedata.normalize('NFD', text)
    without_accents = ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')
    return unicodedata.normalize('NFC', without_accents)


def _preprocess_query(query):
    """Preprocess query με stemming. Αφαιρεί τόνους πριν το stemming."""
    import re
    import sys
    sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
    from stop_words import GREEK_STOPWORDS

    stemmer = _get_stemmer()

    # Lowercase και καθαρισμός
    text = query.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()

    # Φιλτράρισμα stopwords (με αφαίρεση τόνων για έλεγχο)
    filtered = [t for t in tokens if _remove_accents(t) not in GREEK_STOPWORDS and len(t) > 2 and not t.isdigit()]

    # Αφαίρεση τόνων ΠΡΙΝ το stemming για consistent results με το index
    if filtered:
        tokens_no_accents = [_remove_accents(t) for t in filtered]
        return stemmer.stemWords(tokens_no_accents)
    return []


def search_bm25(query, top_k=100, year_from=None, year_to=None, speaker=None, party=None):
    """
    Γρήγορη BM25 αναζήτηση.

    Args:
        query: Search query string
        top_k: Max αποτελέσματα
        year_from, year_to: Χρονικά φίλτρα
        speaker: Φίλτρο ομιλητή
        party: Φίλτρο κόμματος

    Returns:
        List of results με speech_id, score, member_name, party_name, sitting_date, speech_text
    """
    if not _load_index():
        print("[SEARCH SERVICE] Index not available, falling back to database search")
        return None  # Caller should fallback to database search

    # Preprocess query
    query_tokens = _preprocess_query(query)
    if not query_tokens:
        return []

    print(f"[SEARCH SERVICE] Query tokens: {query_tokens}")

    # BM25 scoring - ΠΟΛΥ γρήγορο!
    scores = _bm25.get_scores(query_tokens)

    # Get top indices
    top_indices = np.argsort(scores)[::-1]

    # Prepare filters
    year_from_int = int(year_from) if year_from else None
    year_to_int = int(year_to) if year_to else None
    speaker_lower = speaker.lower() if speaker else None
    party_lower = party.lower() if party else None

    # Collect results with filtering
    results = []
    seen_ids = set()

    for idx in top_indices:
        if len(results) >= top_k:
            break

        score = scores[idx]
        if score < 0.01:  # Skip irrelevant
            break

        speech_id = _speech_ids[idx]
        if speech_id in seen_ids:
            continue
        seen_ids.add(speech_id)

        meta = _metadata[idx]

        # Apply filters
        if speaker_lower:
            member_name = meta.get('member_name') or ''
            if speaker_lower not in member_name.lower():
                continue

        if party_lower:
            party_name = meta.get('party_name') or ''
            if party_lower not in party_name.lower():
                continue

        if year_from_int or year_to_int:
            try:
                date_str = meta.get('sitting_date') or ''
                if not date_str:
                    continue
                # Parse year from date
                if '-' in date_str:
                    year = int(date_str.split('-')[0])
                elif '/' in date_str:
                    parts = date_str.split('/')
                    year = int(parts[2]) if len(parts[2]) == 4 else int(parts[0])
                else:
                    year = int(date_str[:4])

                if year_from_int and year < year_from_int:
                    continue
                if year_to_int and year > year_to_int:
                    continue
            except (ValueError, IndexError):
                pass

        results.append({
            'speech_id': speech_id,
            '_relevance_score': float(score),
            'member_name': meta.get('member_name') or '',
            'party_name': meta.get('party_name') or '',
            'sitting_date': meta.get('sitting_date') or ''
        })

    print(f"[SEARCH SERVICE] Found {len(results)} results")

    # Fetch speech texts in batch
    if results:
        _fetch_speech_texts(results)

    return results


def _fetch_speech_texts(results, max_length=500):
    """Fetch speech texts in batch για performance."""
    if not results:
        return

    speech_ids = [r['speech_id'] for r in results]

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Batch query
    placeholders = ','.join(['?' for _ in speech_ids])
    cursor.execute(f"""
        SELECT speech_id, speech_text
        FROM speeches
        WHERE speech_id IN ({placeholders})
    """, speech_ids)

    texts = {row[0]: row[1] for row in cursor.fetchall()}
    conn.close()

    # Add texts to results
    for result in results:
        text = texts.get(result['speech_id'], '')
        if len(text) > max_length:
            result['speech_text'] = text[:max_length] + '...'
        else:
            result['speech_text'] = text


def get_query_stems(query):
    """Επιστρέφει τα stems του query για highlighting."""
    return _preprocess_query(query)
