#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSI Topics PCA Visualization - 2D Dimensionality Reduction
Μέρος 4 της εργασίας: PCA visualization για LSI topic centroids

ΣΗΜΑΝΤΙΚΟ: Αυτό είναι PCA πάνω σε TOPIC CENTROIDS, όχι απευθείας στα LSI vectors.
Κάθε centroid υπολογίζεται από τις top-K ομιλίες με τα υψηλότερα scores σε κάθε
LSI dimension. Η PCA στη συνέχεια μειώνει τα centroids σε 2D για visualization.

Αυτό το script:
  1. Υπολογίζει topic "centroids" από τα top-K speeches ανά LSI dimension
  2. Εφαρμόζει PCA στα centroids για 2D visualization
  3. Αποθηκεύει τα 2D coordinates (pca_x, pca_y) στη βάση

ΣΗΜΑΝΤΙΚΟ: Δεν χρειάζεται να ξανατρέξεις το compute_lsi.py!
           Χρησιμοποιεί τα ήδη υπάρχοντα LSI speech vectors.

Χρήση:
  python scripts/analysis/compute_lsi_pca.py
"""

import sqlite3
import numpy as np
from sklearn.decomposition import PCA
import json
import os
from collections import defaultdict
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')


# =============================================================================
# CONFIGURATION
# =============================================================================
# Top-K speeches για centroid calculation
# Rationale: Χρησιμοποιούμε τις 1000 ομιλίες με τα υψηλότερα absolute scores
# σε κάθε LSI dimension για να υπολογίσουμε representative centroids.
# - Πολύ μικρό K (π.χ. 100): Πιο extreme/focused centroids αλλά λιγότερο stable
# - Πολύ μεγάλο K (π.χ. 10000): Πιο smooth centroids αλλά λιγότερο discriminative
# - K=1000 είναι ~0.1% του corpus, balance μεταξύ stability και focus
TOP_K_SPEECHES = 1000


def compute_topic_centroids(conn, top_k=TOP_K_SPEECHES):
    """
    Υπολογίζει topic centroids από τα LSI speech vectors.

    ΜΕΘΟΔΟΛΟΓΙΑ:
    Για κάθε LSI dimension (topic), επιλέγουμε τις top-K ομιλίες με τα υψηλότερα
    absolute scores και υπολογίζουμε τον μέσο όρο των vectors τους.
    Αυτό δίνει ένα representative centroid για κάθε topic.

    ΣΗΜΑΝΤΙΚΟ: Τα LSI dimensions ΔΕΝ είναι clusters!
    - LSI dimensions = semantic axes (latent factors)
    - Centroids = representative points για κάθε axis

    Args:
        conn: Database connection
        top_k: Πόσες ομιλίες να χρησιμοποιηθούν για κάθε centroid (default: 1000)

    Returns:
        dict: {topic_id: centroid_vector}
    """
    print("\n🔄 Υπολογισμός topic centroids από LSI speech vectors...")
    print(f"   Μέθοδος: Top-{top_k} speeches ανά LSI dimension")
    cursor = conn.cursor()

    # Πάρε όλα τα topics
    cursor.execute("SELECT topic_id FROM lsi_topics ORDER BY topic_id")
    topic_ids = [row[0] for row in cursor.fetchall()]

    if not topic_ids:
        print("❌ Δεν βρέθηκαν LSI topics στη βάση!")
        return None

    print(f"   Βρέθηκαν {len(topic_ids)} topics")

    print("   Φόρτωση LSI speech vectors...")

    # Φόρτωσε όλα τα LSI speech vectors
    cursor.execute("SELECT speech_id, vector_json FROM lsi_speech_vectors")

    vectors_list = []
    speech_ids_list = []

    print("   Parsing LSI vectors...")
    for speech_id, vector_json in tqdm(cursor.fetchall(), desc="   Loading vectors"):
        vector = np.array(json.loads(vector_json))
        vectors_list.append(vector)
        speech_ids_list.append(speech_id)

    if not vectors_list:
        print("❌ Δεν βρέθηκαν LSI speech vectors!")
        print("   Τρέξε πρώτα: python scripts/analysis/compute_lsi.py")
        return None

    total_speeches = len(vectors_list)
    print(f"   ✓ Φορτώθηκαν {total_speeches:,} speech vectors")
    print(f"   ✓ Top-K ratio: {top_k}/{total_speeches} = {top_k/total_speeches:.2%} του corpus")

    # Convert to numpy array
    all_vectors = np.array(vectors_list)
    n_topics = all_vectors.shape[1]

    if n_topics != len(topic_ids):
        print(f"⚠️  WARNING: LSI vectors έχουν {n_topics} dimensions αλλά υπάρχουν {len(topic_ids)} topics στη βάση")
        print(f"   Θα χρησιμοποιήσουμε {min(n_topics, len(topic_ids))} topics")
        topic_ids = topic_ids[:n_topics]

    # Για κάθε topic dimension, βρες τις ομιλίες με extreme values (high absolute value)
    # και υπολόγισε το centroid τους
    print(f"\n   Υπολογισμός centroids για {len(topic_ids)} topics...")

    topic_centroids = {}

    for topic_idx in tqdm(range(len(topic_ids)), desc="   Computing centroids"):
        topic_id = topic_ids[topic_idx]

        # Πάρε τα scores για αυτή τη dimension
        topic_scores = all_vectors[:, topic_idx]

        # Βρες τις ομιλίες με τα υψηλότερα absolute scores (είτε θετικά είτε αρνητικά)
        abs_scores = np.abs(topic_scores)
        top_indices = np.argsort(abs_scores)[-top_k:]

        # Υπολόγισε το centroid των top ομιλιών
        top_vectors = all_vectors[top_indices]
        centroid = np.mean(top_vectors, axis=0)

        topic_centroids[topic_id] = centroid

    print(f"   ✓ Υπολογίστηκαν {len(topic_centroids)} topic centroids")

    return topic_centroids


def compute_lsi_topics_pca(conn):
    """
    Υπολογισμός 2D PCA coordinates για LSI topic centroids visualization.

    ΣΗΜΑΝΤΙΚΟ: Αυτή η PCA εφαρμόζεται στα TOPIC CENTROIDS, όχι στα raw LSI vectors.
    Σκοπός είναι η QUALITATIVE visualization της σημασιολογικής εγγύτητας μεταξύ topics.

    Η 2D αναπαράσταση:
    - Κοντινά σημεία = topics με παρόμοιο semantic content
    - Μακρινά σημεία = topics με διαφορετικό content
    - ΔΕΝ είναι ground truth, είναι QUALITATIVE aid για exploration
    """
    print("\n🔄 Υπολογισμός PCA για LSI Topic Centroids...")
    print("   ℹ️  Σκοπός: Qualitative visualization της θεματικής εγγύτητας")

    # Υπολογισμός topic centroids
    topic_centroids = compute_topic_centroids(conn)

    if topic_centroids is None:
        return

    cursor = conn.cursor()

    # Prepare data για PCA
    topic_ids = sorted(topic_centroids.keys())
    topic_vectors = [topic_centroids[tid] for tid in topic_ids]

    # Convert to numpy array
    X = np.array(topic_vectors)
    print(f"\n   Topic centroids matrix shape: {X.shape}")
    print(f"   (Κάθε row = 1 topic centroid, κάθε column = 1 LSI dimension)")

    # Εφαρμογή PCA για 2D reduction
    print("\n   Εφαρμογή PCA για 2D reduction...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    print(f"   ✓ PCA completed!")
    print(f"\n   📊 PCA EXPLAINED VARIANCE")
    print(f"   " + "-"*50)
    print(f"      PC1: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"      PC2: {pca.explained_variance_ratio_[1]:.2%}")
    print(f"      Total (2D): {pca.explained_variance_ratio_.sum():.2%}")
    print(f"\n   ℹ️  Interpretation:")
    print(f"      - 2D captures {pca.explained_variance_ratio_.sum():.0%} της variance των centroids")
    print(f"      - Χαμηλό % σημαίνει ότι topics είναι spread σε πολλές dimensions")
    print(f"      - Η visualization είναι qualitative, όχι definitive")

    # Αποθήκευση topic centroids και PCA coordinates στη βάση
    print("   Αποθήκευση topic centroids και PCA coordinates...")

    for idx, topic_id in enumerate(topic_ids):
        centroid = topic_centroids[topic_id]
        centroid_json = json.dumps(centroid.tolist())
        pca_x = float(X_pca[idx, 0])
        pca_y = float(X_pca[idx, 1])

        cursor.execute("""
        UPDATE lsi_topics
        SET topic_vector_json = ?, pca_x = ?, pca_y = ?
        WHERE topic_id = ?
        """, (centroid_json, pca_x, pca_y, topic_id))

    conn.commit()
    print("   ✅ Topic centroids και PCA coordinates αποθηκεύτηκαν στη βάση!")

    # Στατιστικά
    print("\n📊 ΣΤΑΤΙΣΤΙΚΑ PCA")
    print("="*60)
    print(f"   Topics processed: {len(topic_ids)}")
    print(f"   Original dimensions: {X.shape[1]}")
    print(f"   Reduced dimensions: 2")
    print(f"   Total explained variance: {pca.explained_variance_ratio_.sum():.2%}")

    # Show sample
    print("\n🔍 Sample PCA coordinates:")
    cursor.execute("""
    SELECT topic_id, pca_x, pca_y, explained_variance,
           SUBSTR(top_keywords, 1, 60) as keywords
    FROM lsi_topics
    ORDER BY explained_variance DESC
    LIMIT 5
    """)

    for topic_id, pca_x, pca_y, variance, keywords in cursor.fetchall():
        print(f"   Topic {topic_id}: ({pca_x:.3f}, {pca_y:.3f}) - {keywords}...")


def main():
    print("=" * 80)
    print("LSI TOPIC CENTROIDS - PCA VISUALIZATION")
    print("2D Dimensionality Reduction για qualitative topic exploration")
    print("=" * 80)
    print("\n💡 Αυτό το script:")
    print("   ✓ Χρησιμοποιεί τα ήδη υπάρχοντα LSI speech vectors")
    print("   ✓ ΔΕΝ χρειάζεται να ξανατρέξεις το compute_lsi.py")
    print(f"   ✓ Υπολογίζει topic centroids από τα top-{TOP_K_SPEECHES} speeches ανά dimension")
    print("   ✓ Εφαρμόζει PCA στα centroids για 2D visualization")
    print("\n⚠️  ΣΗΜΑΝΤΙΚΟ:")
    print("   Αυτό είναι PCA πάνω σε TOPIC CENTROIDS, όχι στα raw LSI vectors.")
    print("   Σκοπός: Qualitative visualization της θεματικής εγγύτητας.")

    conn = sqlite3.connect(db_path)

    # Υπολογισμός PCA coordinates
    compute_lsi_topics_pca(conn)

    conn.close()

    print("\n" + "=" * 80)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ Ο ΥΠΟΛΟΓΙΣΜΟΣ PCA!")
    print("=" * 80)
    print("\n💡 Χρήση:")
    print("   Άνοιξε το webapp → Analytics → LSI Topics tab")
    print("   Θα δεις το 2D scatter plot visualization!")
    print("\n✅ Interpretation guide:")
    print("   - Κάθε σημείο = ένα LSI topic centroid")
    print("   - Κοντινά topics = σημασιολογικά παρόμοια")
    print("   - Μέγεθος = explained variance")
    print("   - Hover για keywords και details")
    print("\n⚠️  Remember: Η visualization είναι QUALITATIVE aid,")
    print("   όχι definitive ground truth για topic relationships.")


if __name__ == "__main__":
    main()
