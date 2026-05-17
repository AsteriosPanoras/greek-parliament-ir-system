#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Υπολογισμός ομοιοτήτων μεταξύ βουλευτών
Μέρος 3 της εργασίας: Member Pairwise Similarities

OPTIMIZATIONS:
- Χρησιμοποιεί TF-IDF vectors από keywords_per_member (ήδη υπολογισμένα!)
- Αποθηκεύει ΟΛΑ τα ζεύγη με rank (n^2)
- Μετά query με WHERE rank <= k
"""

import sqlite3
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from collections import defaultdict
import os
import sys
if sys.stdout.encoding != 'UTF-8':
    sys.stdout.reconfigure(encoding='utf-8')
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
from text_utils import preprocess_text


def create_similarity_table(conn):
    """
    Δημιουργία πίνακα για αποθήκευση ομοιοτήτων μεταξύ βουλευτών
    """
    cursor = conn.cursor()

    # Drop old table if exists (αλλάξαμε τη δομή)
    cursor.execute("DROP TABLE IF EXISTS member_similarities")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS member_similarities (
        member1_name TEXT NOT NULL,
        member2_name TEXT NOT NULL,
        similarity_score REAL NOT NULL,
        rank INTEGER NOT NULL,
        PRIMARY KEY (member1_name, member2_name)
    )
    """)

    # Indexes για γρήγορη αναζήτηση
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_similarity_rank
    ON member_similarities(rank)
    """)

    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_similarity_score
    ON member_similarities(similarity_score DESC)
    """)

    conn.commit()
    print("✅ Πίνακας member_similarities δημιουργήθηκε")


def compute_member_similarities(conn):
    """
    Υπολογισμός ομοιοτήτων για ΟΛΑ τα ζεύγη βουλευτών (n^2)
    OPTIMIZATION: Χρησιμοποιεί ήδη υπολογισμένα TF-IDF vectors από keywords_per_member
    """
    print(f"\n🔄 Υπολογισμός ομοιοτήτων για ΟΛΑ τα ζεύγη βουλευτών...")
    cursor = conn.cursor()

    # === 1. Ανακατασκευή TF-IDF vectors από keywords_per_member ===
    print("   Φόρτωση ήδη υπολογισμένων keywords από extract_keywords.py...")

    # Παίρνουμε όλους τους βουλευτές
    cursor.execute("""
    SELECT DISTINCT member_name
    FROM keywords_per_member
    WHERE member_name IS NOT NULL
    ORDER BY member_name
    """)

    member_names = [row[0] for row in cursor.fetchall()]
    print(f"   Βρέθηκαν {len(member_names):,} βουλευτές")

    # Για κάθε βουλευτή, παίρνουμε τα keywords με τα scores
    print("   Ανακατασκευή TF-IDF vectors από keywords...")

    # Συλλογή όλων των unique keywords
    cursor.execute("""
    SELECT DISTINCT keyword
    FROM keywords_per_member
    ORDER BY keyword
    """)

    all_keywords = [row[0] for row in cursor.fetchall()]
    keyword_to_idx = {kw: idx for idx, kw in enumerate(all_keywords)}
    print(f"   Vocabulary size: {len(all_keywords):,} keywords")

    # Δημιουργία TF-IDF matrix από τα keywords
    from scipy.sparse import lil_matrix

    tfidf_matrix = lil_matrix((len(member_names), len(all_keywords)))

    print("   Πλήρωση TF-IDF matrix...")
    for idx, member_name in enumerate(tqdm(member_names)):
        cursor.execute("""
        SELECT keyword, score
        FROM keywords_per_member
        WHERE member_name = ?
        """, (member_name,))

        for keyword, score in cursor.fetchall():
            if keyword in keyword_to_idx:
                tfidf_matrix[idx, keyword_to_idx[keyword]] = score

    # Convert to CSR for faster operations
    tfidf_matrix = tfidf_matrix.tocsr()
    print(f"   TF-IDF matrix shape: {tfidf_matrix.shape}")

    # === 4. Cosine Similarity ===
    print("   Υπολογισμός cosine similarities...")
    print("   (Για 1,522 βουλευτές = ~1.2M ζεύγη)")

    similarity_matrix = cosine_similarity(tfidf_matrix)
    print(f"   Similarity matrix shape: {similarity_matrix.shape}")

    # === 5. Εξαγωγή ΟΛΩΝ των ζευγών ===
    print("   Εξαγωγή ΟΛΩΝ των ζευγών...")

    pairs = []
    n = len(member_names)

    for i in tqdm(range(n)):
        for j in range(i+1, n):  # Μόνο i < j
            score = similarity_matrix[i][j]
            if score > 0.001:  # Αγνοούμε σχεδόν μηδενικές ομοιότητες
                pairs.append((member_names[i], member_names[j], score))

    print(f"   Συνολικά {len(pairs):,} ζεύγη (n^2/2)")

    # Ταξινόμηση κατά score (descending)
    print("   Ταξινόμηση ζευγών...")
    pairs.sort(key=lambda x: x[2], reverse=True)

    # === 6. Αποθήκευση ΟΛΩΝ των ζευγών με rank ===
    print(f"   Αποθήκευση ΟΛΩΝ των ζευγών με rank...")

    batch_data = []
    batch_size = 10000

    for rank, (member1_name, member2_name, score) in enumerate(tqdm(pairs), start=1):
        batch_data.append((member1_name, member2_name, float(score), rank))

        if len(batch_data) >= batch_size:
            cursor.executemany(
                "INSERT INTO member_similarities (member1_name, member2_name, similarity_score, rank) VALUES (?, ?, ?, ?)",
                batch_data
            )
            conn.commit()
            batch_data = []

    # Αποθήκευση υπόλοιπων
    if batch_data:
        cursor.executemany(
            "INSERT INTO member_similarities (member1_name, member2_name, similarity_score, rank) VALUES (?, ?, ?, ?)",
            batch_data
        )
        conn.commit()

    print("✅ Ομοιότητες βουλευτών αποθηκεύτηκαν")

    # === 7. Στατιστικά ===
    print("\n" + "="*60)
    print("📊 ΣΤΑΤΙΣΤΙΚΑ")
    print("="*60)

    cursor.execute("SELECT COUNT(*) FROM member_similarities")
    total_count = cursor.fetchone()[0]
    print(f"   Συνολικά ζεύγη αποθηκεύτηκαν: {total_count:,}")

    cursor.execute("SELECT MIN(similarity_score), MAX(similarity_score), AVG(similarity_score) FROM member_similarities")
    min_s, max_s, avg_s = cursor.fetchone()
    print(f"   Min similarity: {min_s:.4f}")
    print(f"   Max similarity: {max_s:.4f}")
    print(f"   Avg similarity: {avg_s:.4f}")

    # Παραδείγματα για διάφορα k
    print("\n   Παραδείγματα queries:")
    for k in [2, 5, 10, 20, 50, 100]:
        print(f"   - Top-{k}: SELECT * FROM member_similarities WHERE rank <= {k}")

    # Εμφάνιση top-10 πιο όμοιων ζευγών
    print("\n🏆 Top-10 πιο όμοια ζεύγη βουλευτών:")
    print("-"*80)

    cursor.execute("""
    SELECT member1_name, member2_name, similarity_score, rank
    FROM member_similarities
    WHERE rank <= 10
    ORDER BY rank
    """)

    for row in cursor.fetchall():
        name1, name2, score, rank = row
        print(f"{rank:2d}. {name1[:35]:35} ↔ {name2[:35]:35} | Score: {score:.4f}")


def main():
    print("=" * 60)
    print("ΥΠΟΛΟΓΙΣΜΟΣ ΟΜΟΙΟΤΗΤΩΝ ΒΟΥΛΕΥΤΩΝ (ΜΕΡΟΣ 3)")
    print("=" * 60)
    print("\n✅ Αποθηκεύει ΟΛΑ τα ζεύγη με rank (n^2)")
    print("✅ Query με: WHERE rank <= k\n")

    conn = sqlite3.connect(db_path)

    # 1. Δημιουργία πίνακα
    create_similarity_table(conn)

    # 2. Υπολογισμός ομοιοτήτων (ΟΛΑ τα ζεύγη)
    compute_member_similarities(conn)

    conn.close()

    print("\n" + "=" * 60)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ Ο ΥΠΟΛΟΓΙΣΜΟΣ ΟΜΟΙΟΤΗΤΩΝ!")
    print("=" * 60)


if __name__ == "__main__":
    main()
