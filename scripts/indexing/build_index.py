# Φτιάχνει BM25 index με Greek lemmatization.
# Βρίσκει όλες τις οικογένειες λέξεων!

from rank_bm25 import BM25Okapi
import sqlite3
import os
import pickle
import gc
import re
import unicodedata
from tqdm import tqdm
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
index_dir = os.path.join(project_root, 'search_index')
os.makedirs(index_dir, exist_ok=True)
sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
from stop_words import GREEK_STOPWORDS
import Stemmer

# Initialize Greek stemmer
stemmer = Stemmer.Stemmer('greek')


def remove_accents(text):
    """Αφαιρεί τόνους από ελληνικό κείμενο."""
    if not text:
        return text
    nfd = unicodedata.normalize('NFD', text)
    without_accents = ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')
    return unicodedata.normalize('NFC', without_accents)

def preprocess_text(text):
    """
    Preprocessing με Greek stemming.
    Μετατρέπει όλες τις μορφές μιας λέξης στη βασική της.
    ΣΗΜΑΝΤΙΚΟ: Αφαιρεί τόνους ΠΡΙΝ το stemming για consistency.
    """
    # Lowercase και καθαρισμός
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()

    # Φιλτράρισμα stopwords και μικρών λέξεων
    # Αφαιρούμε τόνους για έλεγχο stopwords
    filtered_tokens = [
        token for token in tokens
        if remove_accents(token) not in GREEK_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    # Αφαίρεση τόνων ΠΡΙΝ το stemming για consistent results
    if filtered_tokens:
        tokens_no_accents = [remove_accents(t) for t in filtered_tokens]
        return stemmer.stemWords(tokens_no_accents)
    return []


def build_index(batch_size=50000):
    """
    Δημιουργεί BM25 index σε batches για memory efficiency.
    """
    print("=" * 60)
    print("  BM25 Index Builder με Greek Stemming")
    print("=" * 60)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Μέτρηση ομιλιών
    cursor.execute("SELECT COUNT(*) FROM speeches")
    total_speeches = cursor.fetchone()[0]
    print(f"\n📊 Σύνολο ομιλιών: {total_speeches:,}")

    # Fetch all speeches with metadata
    print("\n⏳ Φόρτωση ομιλιών από database...")
    cursor.execute("""
        SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
    """)

    # Process in batches
    tokenized_corpus = []
    speech_ids = []
    metadata = []

    print(f"\n⏳ Tokenization σε batches των {batch_size:,}...")

    batch_num = 0
    while True:
        batch = cursor.fetchmany(batch_size)
        if not batch:
            break

        batch_num += 1
        print(f"  Batch {batch_num}: {len(batch):,} ομιλίες...")

        for row in tqdm(batch, desc=f"Batch {batch_num}", leave=False):
            speech_id, text, member_name, party_name, sitting_date = row

            # Tokenize
            tokens = preprocess_text(text)

            if tokens:  # Μόνο αν έχει tokens
                tokenized_corpus.append(tokens)
                speech_ids.append(speech_id)
                metadata.append({
                    'member_name': member_name,
                    'party_name': party_name,
                    'sitting_date': sitting_date
                })

        # Garbage collection μετά από κάθε batch
        gc.collect()

    conn.close()

    print(f"\n✅ Tokenized {len(tokenized_corpus):,} ομιλίες")

    # Build BM25 index
    print("\n⏳ Δημιουργία BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)

    # Καθαρισμός tokenized corpus για εξοικονόμηση μνήμης
    del tokenized_corpus
    gc.collect()

    # Save index
    print("\n💾 Αποθήκευση index...")

    bm25_path = os.path.join(index_dir, 'bm25.pkl')
    ids_path = os.path.join(index_dir, 'speech_ids.pkl')
    meta_path = os.path.join(index_dir, 'metadata.pkl')

    with open(bm25_path, 'wb') as f:
        pickle.dump(bm25, f)
    print(f"  ✅ {bm25_path}")

    with open(ids_path, 'wb') as f:
        pickle.dump(speech_ids, f)
    print(f"  ✅ {ids_path}")

    with open(meta_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"  ✅ {meta_path}")

    # File sizes
    bm25_size = os.path.getsize(bm25_path) / (1024 * 1024)
    ids_size = os.path.getsize(ids_path) / (1024 * 1024)
    meta_size = os.path.getsize(meta_path) / (1024 * 1024)

    print(f"\n📦 Μεγέθη αρχείων:")
    print(f"  - bm25.pkl: {bm25_size:.1f} MB")
    print(f"  - speech_ids.pkl: {ids_size:.1f} MB")
    print(f"  - metadata.pkl: {meta_size:.1f} MB")
    print(f"  - Σύνολο: {bm25_size + ids_size + meta_size:.1f} MB")

    print("\n" + "=" * 60)
    print("✅ BM25 Index δημιουργήθηκε επιτυχώς!")
    print("=" * 60)


if __name__ == "__main__":
    build_index()
