"""
Εξαγωγή keywords με TF-IDF (ACADEMICALLY CORRECT + ULTRA FAST):
- Ανά ομιλία
- Ανά βουλευτή
- Ανά κόμμα
- Χρονική εξέλιξη

OPTIMIZATIONS:
1. Smart caching - preprocessing μόνο ΜΙΑ φορά
2. ΕΝΑ ΜΟΝΟ fit() για global vocabulary
3. Όλα τα aggregations χρησιμοποιούν transform()

Χρόνος: ~3-4 λεπτά (αντί ~70!)
"""
import sqlite3
import os
import pickle
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from collections import defaultdict
import sys
if sys.stdout.encoding != 'UTF-8':
    sys.stdout.reconfigure(encoding='utf-8')
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
from text_utils import preprocess_text

# Global vectorizer (fit μόνο ΜΙΑ φορά!)
GLOBAL_VECTORIZER = None
GLOBAL_TFIDF_MATRIX = None
GLOBAL_SPEECH_IDS = None
GLOBAL_TOKENIZED_CORPUS = None


def load_and_preprocess_data(conn):
    """
    ΚΛΕΙΔΙ: Smart caching - Φορτώνει και κάνει preprocessing ΜΙΑ ΦΟΡΑ!
    """
    global GLOBAL_SPEECH_IDS, GLOBAL_TOKENIZED_CORPUS

    print("\n🔄 Φόρτωση ομιλιών από βάση...")

    cursor = conn.cursor()
    cursor.execute("""
    SELECT DISTINCT s.speech_id, s.speech_text
    FROM speeches s
    ORDER BY s.speech_id
    """)

    rows = cursor.fetchall()
    print(f"✅ Φορτώθηκαν {len(rows):,} ομιλίες")

    print("\n🔄 Preprocessing ομιλιών (ΜΙΑ ΦΟΡΑ ΜΟΝΟ!)...")
    GLOBAL_SPEECH_IDS = []
    GLOBAL_TOKENIZED_CORPUS = []

    for row in tqdm(rows):
        speech_id, text = row
        tokens = preprocess_text(text, return_string=False)

        if tokens:
            GLOBAL_SPEECH_IDS.append(speech_id)
            GLOBAL_TOKENIZED_CORPUS.append(tokens)

    print(f"✅ Preprocessed {len(GLOBAL_SPEECH_IDS):,} ομιλίες\n")


def fit_global_vectorizer():
    """
    ΚΛΕΙΔΙ: ΕΝΑ ΜΟΝΟ fit() για GLOBAL vocabulary!
    """
    global GLOBAL_VECTORIZER, GLOBAL_TFIDF_MATRIX

    print("\n🔄 Fitting GLOBAL TF-IDF vectorizer (ΜΙΑ ΦΟΡΑ ΜΟΝΟ!)...")

    # Convert tokenized corpus to strings για TfidfVectorizer
    corpus_strings = [' '.join(tokens) for tokens in GLOBAL_TOKENIZED_CORPUS]

    print("   Fitting TF-IDF με global vocabulary...")
    GLOBAL_VECTORIZER = TfidfVectorizer(
        max_features=10000,
        min_df=5,
        max_df=0.8,
        ngram_range=(1, 1),
        lowercase=False,  # Ήδη preprocessed!
        token_pattern=r'(?u)\b\w+\b'
    )

    GLOBAL_TFIDF_MATRIX = GLOBAL_VECTORIZER.fit_transform(corpus_strings)

    print(f"✅ Global vocabulary: {len(GLOBAL_VECTORIZER.get_feature_names_out()):,} terms")
    print(f"   Matrix shape: {GLOBAL_TFIDF_MATRIX.shape}\n")


def create_keyword_tables(conn):
    """
    Δημιουργία πινάκων για keywords
    """
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS keywords_per_speech (
        speech_id INTEGER,
        keyword TEXT,
        score REAL,
        rank INTEGER,
        FOREIGN KEY(speech_id) REFERENCES speeches(speech_id)
    )
    """)

    cursor.execute("DROP TABLE IF EXISTS keywords_per_member")
    cursor.execute("DROP TABLE IF EXISTS keywords_per_party")
    cursor.execute("DROP TABLE IF EXISTS keywords_temporal_member")
    cursor.execute("DROP TABLE IF EXISTS keywords_temporal_party")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS keywords_per_member (
        member_name TEXT,
        keyword TEXT,
        score REAL,
        rank INTEGER
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS keywords_per_party (
        party_name TEXT,
        keyword TEXT,
        score REAL,
        rank INTEGER
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS keywords_temporal_member (
        member_name TEXT,
        year INTEGER,
        keyword TEXT,
        score REAL,
        rank INTEGER
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS keywords_temporal_party (
        party_name TEXT,
        year INTEGER,
        keyword TEXT,
        score REAL,
        rank INTEGER
    )
    """)

    conn.commit()
    print("✅ Πίνακες keywords δημιουργήθηκαν")


def extract_keywords_per_speech(conn, top_k=10):
    """
    Εξαγωγή keywords ανά ομιλία (χρησιμοποιεί GLOBAL matrix)
    """
    print("\n🔄 Εξαγωγή keywords ανά ομιλία...")
    cursor = conn.cursor()

    feature_names = GLOBAL_VECTORIZER.get_feature_names_out()

    print(f"   Εξαγωγή top-{top_k} keywords από {len(GLOBAL_SPEECH_IDS):,} ομιλίες...")
    cursor.execute("DELETE FROM keywords_per_speech")

    batch_data = []
    chunk_size = 10000

    for chunk_start in tqdm(range(0, len(GLOBAL_SPEECH_IDS), chunk_size)):
        chunk_end = min(chunk_start + chunk_size, len(GLOBAL_SPEECH_IDS))

        for idx in range(chunk_start, chunk_end):
            speech_id = GLOBAL_SPEECH_IDS[idx]
            row = GLOBAL_TFIDF_MATRIX[idx]

            non_zero = row.nonzero()[1]
            if len(non_zero) == 0:
                continue

            scores = row.data

            if len(scores) <= top_k:
                top_indices = non_zero[np.argsort(scores)[::-1]]
            else:
                top_k_idx = np.argpartition(scores, -top_k)[-top_k:]
                top_k_idx = top_k_idx[np.argsort(scores[top_k_idx])[::-1]]
                top_indices = non_zero[top_k_idx]

            for rank, term_idx in enumerate(top_indices, start=1):
                score = row[0, term_idx]
                keyword = feature_names[term_idx]
                batch_data.append((speech_id, keyword, float(score), rank))

        if batch_data:
            cursor.executemany(
                "INSERT INTO keywords_per_speech (speech_id, keyword, score, rank) VALUES (?, ?, ?, ?)",
                batch_data
            )
            conn.commit()
            batch_data = []

    print("✅ Keywords ανά ομιλία αποθηκεύτηκαν")


def extract_keywords_per_member(conn, top_k=20):
    """
    Εξαγωγή keywords ανά βουλευτή
    ΧΡΗΣΙΜΟΠΟΙΕΙ: transform() με GLOBAL vocabulary
    """
    print("\n🔄 Εξαγωγή keywords ανά βουλευτή...")
    cursor = conn.cursor()

    # Mapping speech_id -> member_name
    cursor.execute("""
    SELECT s.speech_id, m.member_name
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    ORDER BY s.speech_id
    """)

    speech_to_member = {row[0]: row[1] for row in cursor.fetchall()}

    print("   Ομαδοποίηση ανά βουλευτή...")
    member_tokens = defaultdict(list)

    for idx, speech_id in enumerate(tqdm(GLOBAL_SPEECH_IDS)):
        if speech_id in speech_to_member:
            member_name = speech_to_member[speech_id]
            member_tokens[member_name].extend(GLOBAL_TOKENIZED_CORPUS[idx])

    member_names = []
    member_texts = []

    for member_name, tokens in member_tokens.items():
        member_names.append(member_name)
        member_texts.append(' '.join(tokens))

    print(f"   Βρέθηκαν {len(member_names):,} μοναδικοί βουλευτές")

    # ΚΛΕΙΔΙ: transform() με GLOBAL vocabulary!
    print("   Transform με global vocabulary...")
    tfidf_matrix = GLOBAL_VECTORIZER.transform(member_texts)
    feature_names = GLOBAL_VECTORIZER.get_feature_names_out()

    print(f"   Εξαγωγή top-{top_k} keywords...")

    batch_data = []
    for idx in tqdm(range(len(member_names))):
        member_name = member_names[idx]
        tfidf_scores = tfidf_matrix[idx].toarray()[0]
        top_indices = np.argsort(tfidf_scores)[::-1][:top_k]

        for rank, term_idx in enumerate(top_indices, start=1):
            score = tfidf_scores[term_idx]
            if score > 0:
                keyword = feature_names[term_idx]
                batch_data.append((member_name, keyword, float(score), rank))

    cursor.executemany(
        "INSERT INTO keywords_per_member (member_name, keyword, score, rank) VALUES (?, ?, ?, ?)",
        batch_data
    )
    conn.commit()

    print("✅ Keywords ανά βουλευτή αποθηκεύτηκαν")


def extract_keywords_per_party(conn, top_k=20):
    """
    Εξαγωγή keywords ανά κόμμα
    ΧΡΗΣΙΜΟΠΟΙΕΙ: transform() με GLOBAL vocabulary
    """
    print("\n🔄 Εξαγωγή keywords ανά κόμμα...")
    cursor = conn.cursor()

    # Mapping speech_id -> party_name
    cursor.execute("""
    SELECT s.speech_id, p.party_name
    FROM speeches s
    JOIN parties p ON s.party_id = p.party_id
    ORDER BY s.speech_id
    """)

    speech_to_party = {row[0]: row[1] for row in cursor.fetchall()}

    print("   Ομαδοποίηση ανά κόμμα...")
    party_tokens = defaultdict(list)

    for idx, speech_id in enumerate(tqdm(GLOBAL_SPEECH_IDS)):
        if speech_id in speech_to_party:
            party_name = speech_to_party[speech_id]
            party_tokens[party_name].extend(GLOBAL_TOKENIZED_CORPUS[idx])

    party_names = []
    party_texts = []

    for party_name, tokens in party_tokens.items():
        party_names.append(party_name)
        party_texts.append(' '.join(tokens))

    print(f"   Βρέθηκαν {len(party_names):,} μοναδικά κόμματα")

    # ΚΛΕΙΔΙ: transform() με GLOBAL vocabulary!
    print("   Transform με global vocabulary...")
    tfidf_matrix = GLOBAL_VECTORIZER.transform(party_texts)
    feature_names = GLOBAL_VECTORIZER.get_feature_names_out()

    print(f"   Εξαγωγή top-{top_k} keywords...")

    batch_data = []
    for idx in tqdm(range(len(party_names))):
        party_name = party_names[idx]
        tfidf_scores = tfidf_matrix[idx].toarray()[0]
        top_indices = np.argsort(tfidf_scores)[::-1][:top_k]

        for rank, term_idx in enumerate(top_indices, start=1):
            score = tfidf_scores[term_idx]
            if score > 0:
                keyword = feature_names[term_idx]
                batch_data.append((party_name, keyword, float(score), rank))

    cursor.executemany(
        "INSERT INTO keywords_per_party (party_name, keyword, score, rank) VALUES (?, ?, ?, ?)",
        batch_data
    )
    conn.commit()

    print("✅ Keywords ανά κόμμα αποθηκεύτηκαν")


def extract_keywords_temporal(conn, top_k=15):
    """
    Εξαγωγή keywords με χρονική διάσταση
    ΧΡΗΣΙΜΟΠΟΙΕΙ: transform() με GLOBAL vocabulary
    """
    print("\n🔄 Εξαγωγή keywords με χρονική διάσταση...")
    cursor = conn.cursor()

    # Mapping speech_id -> (member_name, year) και (party_name, year)
    cursor.execute("""
    SELECT s.speech_id, m.member_name, p.party_name, substr(sit.sitting_date, 7, 4) as year
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    JOIN parties p ON s.party_id = p.party_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    WHERE sit.sitting_date IS NOT NULL AND sit.sitting_date != ''
    ORDER BY s.speech_id
    """)

    speech_metadata = {}
    for row in cursor.fetchall():
        speech_id, member_name, party_name, year = row
        if year:
            speech_metadata[speech_id] = (member_name, party_name, int(year))

    # === Ανά βουλευτή και έτος ===
    print("   Ομαδοποίηση ανά (βουλευτή, έτος)...")
    member_year_tokens = defaultdict(list)

    for idx, speech_id in enumerate(tqdm(GLOBAL_SPEECH_IDS)):
        if speech_id in speech_metadata:
            member_name, _, year = speech_metadata[speech_id]
            member_year_tokens[(member_name, year)].extend(GLOBAL_TOKENIZED_CORPUS[idx])

    member_year_pairs = []
    member_year_texts = []

    for (member_name, year), tokens in member_year_tokens.items():
        member_year_pairs.append((member_name, year))
        member_year_texts.append(' '.join(tokens))

    print(f"   Βρέθηκαν {len(member_year_pairs):,} συνδυασμοί (βουλευτής, έτος)")

    if member_year_texts:
        print("   Transform για βουλευτές...")
        tfidf_matrix = GLOBAL_VECTORIZER.transform(member_year_texts)
        feature_names = GLOBAL_VECTORIZER.get_feature_names_out()

        print("   Αποθήκευση keywords...")

        batch_data = []
        for idx in tqdm(range(len(member_year_pairs))):
            member_name, year = member_year_pairs[idx]
            tfidf_scores = tfidf_matrix[idx].toarray()[0]
            top_indices = np.argsort(tfidf_scores)[::-1][:top_k]

            for rank, term_idx in enumerate(top_indices, start=1):
                score = tfidf_scores[term_idx]
                if score > 0:
                    keyword = feature_names[term_idx]
                    batch_data.append((member_name, year, keyword, float(score), rank))

        cursor.executemany(
            "INSERT INTO keywords_temporal_member (member_name, year, keyword, score, rank) VALUES (?, ?, ?, ?, ?)",
            batch_data
        )
        conn.commit()
        print("✅ Keywords ανά (βουλευτή, έτος) αποθηκεύτηκαν")

    # === Ανά κόμμα και έτος ===
    print("   Ομαδοποίηση ανά (κόμμα, έτος)...")
    party_year_tokens = defaultdict(list)

    for idx, speech_id in enumerate(tqdm(GLOBAL_SPEECH_IDS)):
        if speech_id in speech_metadata:
            _, party_name, year = speech_metadata[speech_id]
            party_year_tokens[(party_name, year)].extend(GLOBAL_TOKENIZED_CORPUS[idx])

    party_year_pairs = []
    party_year_texts = []

    for (party_name, year), tokens in party_year_tokens.items():
        party_year_pairs.append((party_name, year))
        party_year_texts.append(' '.join(tokens))

    print(f"   Βρέθηκαν {len(party_year_pairs):,} συνδυασμοί (κόμμα, έτος)")

    if party_year_texts:
        print("   Transform για κόμματα...")
        tfidf_matrix = GLOBAL_VECTORIZER.transform(party_year_texts)
        feature_names = GLOBAL_VECTORIZER.get_feature_names_out()

        print("   Αποθήκευση keywords...")

        batch_data = []
        for idx in tqdm(range(len(party_year_pairs))):
            party_name, year = party_year_pairs[idx]
            tfidf_scores = tfidf_matrix[idx].toarray()[0]
            top_indices = np.argsort(tfidf_scores)[::-1][:top_k]

            for rank, term_idx in enumerate(top_indices, start=1):
                score = tfidf_scores[term_idx]
                if score > 0:
                    keyword = feature_names[term_idx]
                    batch_data.append((party_name, year, keyword, float(score), rank))

        cursor.executemany(
            "INSERT INTO keywords_temporal_party (party_name, year, keyword, score, rank) VALUES (?, ?, ?, ?, ?)",
            batch_data
        )
        conn.commit()
        print("✅ Keywords ανά (κόμμα, έτος) αποθηκεύτηκαν")


def create_indexes(conn):
    """
    Δημιουργία indexes
    """
    print("\n🔄 Δημιουργία indexes...")
    cursor = conn.cursor()

    indexes = [
        "CREATE INDEX IF NOT EXISTS idx_kps_speech ON keywords_per_speech(speech_id)",
        "CREATE INDEX IF NOT EXISTS idx_kpm_member ON keywords_per_member(member_name)",
        "CREATE INDEX IF NOT EXISTS idx_kpp_party ON keywords_per_party(party_name)",
        "CREATE INDEX IF NOT EXISTS idx_ktm_member_year ON keywords_temporal_member(member_name, year)",
        "CREATE INDEX IF NOT EXISTS idx_ktp_party_year ON keywords_temporal_party(party_name, year)",
    ]

    for idx_sql in indexes:
        cursor.execute(idx_sql)

    conn.commit()
    print("✅ Indexes δημιουργήθηκαν")


def main():
    print("=" * 60)
    print("ΕΞΑΓΩΓΗ KEYWORDS (ULTRA-FAST + ACADEMICALLY CORRECT)")
    print("=" * 60)

    print("\n✅ Smart caching - preprocessing ΜΙΑ ΦΟΡΑ μόνο!")
    print("✅ ΕΝΑ GLOBAL vocabulary για ΟΛΑ τα keywords!")
    print("   Εκτιμώμενος χρόνος: ~8-10 λεπτά\n")

    conn = sqlite3.connect(db_path)

    try:
        # 1. Φόρτωση και preprocessing (ΜΙΑ ΦΟΡΑ!)
        load_and_preprocess_data(conn)

        # 2. Fit GLOBAL vectorizer (ΜΙΑ ΦΟΡΑ!)
        fit_global_vectorizer()

        # 3. Δημιουργία πινάκων
        create_keyword_tables(conn)

        # 4. Εξαγωγή keywords (όλα με transform!)
        extract_keywords_per_speech(conn, top_k=10)
        extract_keywords_per_member(conn, top_k=20)
        extract_keywords_per_party(conn, top_k=20)
        extract_keywords_temporal(conn, top_k=15)

        # 5. Indexes
        create_indexes(conn)

        print("\n" + "=" * 60)
        print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ Η ΕΞΑΓΩΓΗ KEYWORDS!")
        print("=" * 60)

        # Στατιστικά
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM keywords_per_speech")
        print(f"✅ Keywords ανά ομιλία: {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT COUNT(*) FROM keywords_per_member")
        print(f"✅ Keywords ανά βουλευτή: {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT COUNT(*) FROM keywords_per_party")
        print(f"✅ Keywords ανά κόμμα: {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT COUNT(*) FROM keywords_temporal_member")
        print(f"✅ Keywords χρονικά (βουλευτές): {cursor.fetchone()[0]:,}")

        cursor.execute("SELECT COUNT(*) FROM keywords_temporal_party")
        print(f"✅ Keywords χρονικά (κόμματα): {cursor.fetchone()[0]:,}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
