#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Party Similarity Analysis - 2D PCA Visualization
Μέρος 4 της εργασίας: Ανάλυση ομοιότητας κομμάτων

Αυτό το script:
  1. Υπολογίζει party "centroids" από τα LSI speech vectors
  2. Υπολογίζει cosine similarity μεταξύ όλων των ζευγών κομμάτων
  3. Εφαρμόζει PCA για 2D visualization
  4. Αποθηκεύει τα αποτελέσματα στη βάση

Χρήση:
  python scripts/analysis/compute_party_similarity.py
"""

import sqlite3
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import json
import os
from collections import defaultdict
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')


def create_party_similarity_tables(conn):
    """Δημιουργία πινάκων για party similarity analysis."""
    cursor = conn.cursor()

    # Drop old tables if exist
    cursor.execute("DROP TABLE IF EXISTS party_vectors")
    cursor.execute("DROP TABLE IF EXISTS party_similarities")

    # Πίνακας για party centroids και PCA coordinates
    cursor.execute("""
    CREATE TABLE party_vectors (
        party_name TEXT PRIMARY KEY,
        centroid_json TEXT,
        pca_x REAL,
        pca_y REAL,
        num_speeches INTEGER
    )
    """)

    # Πίνακας για pairwise party similarities
    cursor.execute("""
    CREATE TABLE party_similarities (
        party1_name TEXT,
        party2_name TEXT,
        similarity_score REAL,
        PRIMARY KEY (party1_name, party2_name)
    )
    """)

    # Indexes
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_party_sim_score
    ON party_similarities(similarity_score DESC)
    """)

    conn.commit()
    print("✅ Πίνακες party similarity δημιουργήθηκαν")


def compute_party_centroids(conn):
    """
    Υπολογίζει party centroids από τα LSI speech vectors.
    Για κάθε κόμμα, παίρνει τον μέσο όρο των LSI vectors όλων των ομιλιών του.
    """
    print("\n🔄 Υπολογισμός party centroids από LSI speech vectors...")
    cursor = conn.cursor()

    # Φόρτωση LSI speech vectors με party information
    print("   Φόρτωση LSI speech vectors με party info...")

    cursor.execute("""
    SELECT lsi.speech_id, lsi.vector_json, p.party_name
    FROM lsi_speech_vectors lsi
    JOIN speeches s ON lsi.speech_id = s.speech_id
    JOIN parties p ON s.party_id = p.party_id
    WHERE p.party_name IS NOT NULL
    """)

    # Group vectors by party
    party_vectors = defaultdict(list)

    print("   Grouping vectors by party...")
    for speech_id, vector_json, party_name in tqdm(cursor.fetchall(), desc="   Processing"):
        vector = np.array(json.loads(vector_json))
        party_vectors[party_name].append(vector)

    if not party_vectors:
        print("❌ Δεν βρέθηκαν LSI speech vectors με party info!")
        return None, None

    print(f"\n   ✓ Βρέθηκαν {len(party_vectors)} κόμματα")

    # Υπολογισμός centroids
    print("   Υπολογισμός centroids για κάθε κόμμα...")

    party_centroids = {}
    party_speech_counts = {}

    for party_name, vectors in tqdm(party_vectors.items(), desc="   Computing centroids"):
        vectors_array = np.array(vectors)
        centroid = np.mean(vectors_array, axis=0)

        party_centroids[party_name] = centroid
        party_speech_counts[party_name] = len(vectors)

    # Εμφάνιση stats
    print(f"\n   📊 Party Statistics:")
    sorted_parties = sorted(party_speech_counts.items(), key=lambda x: x[1], reverse=True)
    for party, count in sorted_parties[:10]:
        print(f"      {party}: {count:,} ομιλίες")

    if len(sorted_parties) > 10:
        print(f"      ... και {len(sorted_parties) - 10} ακόμα κόμματα")

    return party_centroids, party_speech_counts


def compute_party_similarities(party_centroids):
    """Υπολογίζει cosine similarity μεταξύ όλων των ζευγών κομμάτων."""
    print("\n🔄 Υπολογισμός party similarities...")

    party_names = sorted(party_centroids.keys())
    centroids_matrix = np.array([party_centroids[name] for name in party_names])

    # Υπολογισμός cosine similarity matrix
    similarity_matrix = cosine_similarity(centroids_matrix)

    # Δημιουργία pairwise similarities
    similarities = []
    for i, party1 in enumerate(party_names):
        for j, party2 in enumerate(party_names):
            if i < j:  # Αποφυγή duplicates (party1-party2 = party2-party1)
                score = float(similarity_matrix[i, j])
                similarities.append((party1, party2, score))
                similarities.append((party2, party1, score))  # Και τα δύο directions

    print(f"   ✓ Υπολογίστηκαν {len(similarities)} pairwise similarities")

    # Show top-5 most similar parties
    print("\n   🏆 Top-5 πιο όμοια ζεύγη κομμάτων:")
    sorted_sims = sorted(similarities, key=lambda x: x[2], reverse=True)
    seen = set()
    count = 0
    for party1, party2, score in sorted_sims:
        pair = tuple(sorted([party1, party2]))
        if pair not in seen and party1 != party2:
            print(f"      {party1} ↔ {party2}: {score:.4f}")
            seen.add(pair)
            count += 1
            if count >= 5:
                break

    return similarities


def compute_party_pca(party_centroids):
    """Εφαρμόζει PCA στα party centroids για 2D visualization."""
    print("\n🔄 Εφαρμογή PCA για 2D visualization...")

    party_names = sorted(party_centroids.keys())
    centroids_matrix = np.array([party_centroids[name] for name in party_names])

    print(f"   Party centroids matrix shape: {centroids_matrix.shape}")

    # PCA to 2D
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(centroids_matrix)

    print(f"   ✓ PCA completed!")
    print(f"   ✓ Explained variance ratio: {pca.explained_variance_ratio_.sum():.2%}")
    print(f"      - PC1: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"      - PC2: {pca.explained_variance_ratio_[1]:.2%}")

    # Create dict με PCA coordinates
    pca_dict = {}
    for i, party_name in enumerate(party_names):
        pca_dict[party_name] = (float(pca_coords[i, 0]), float(pca_coords[i, 1]))

    return pca_dict


def save_party_data(conn, party_centroids, party_speech_counts, pca_dict, similarities):
    """Αποθηκεύει party centroids, PCA coordinates, και similarities στη βάση."""
    print("\n🔄 Αποθήκευση δεδομένων στη βάση...")
    cursor = conn.cursor()

    # Save party vectors
    print("   Αποθήκευση party vectors...")
    party_data = []
    for party_name in party_centroids.keys():
        centroid = party_centroids[party_name]
        centroid_json = json.dumps(centroid.tolist())
        pca_x, pca_y = pca_dict[party_name]
        num_speeches = party_speech_counts[party_name]

        party_data.append((
            party_name,
            centroid_json,
            pca_x,
            pca_y,
            num_speeches
        ))

    cursor.executemany("""
    INSERT INTO party_vectors (party_name, centroid_json, pca_x, pca_y, num_speeches)
    VALUES (?, ?, ?, ?, ?)
    """, party_data)

    # Save similarities
    print("   Αποθήκευση party similarities...")
    cursor.executemany("""
    INSERT INTO party_similarities (party1_name, party2_name, similarity_score)
    VALUES (?, ?, ?)
    """, similarities)

    conn.commit()
    print("   ✅ Όλα τα δεδομένα αποθηκεύτηκαν!")


def main():
    print("=" * 80)
    print("PARTY SIMILARITY ANALYSIS")
    print("2D PCA Visualization & Similarity Heatmap")
    print("=" * 80)
    print("\n💡 Αυτό το script:")
    print("   ✓ Υπολογίζει party centroids από LSI speech vectors")
    print("   ✓ Υπολογίζει cosine similarity μεταξύ κομμάτων")
    print("   ✓ Εφαρμόζει PCA για 2D visualization")
    print("   ✓ Αποθηκεύει όλα τα δεδομένα στη βάση")

    conn = sqlite3.connect(db_path)

    # 1. Δημιουργία πινάκων
    create_party_similarity_tables(conn)

    # 2. Υπολογισμός party centroids
    party_centroids, party_speech_counts = compute_party_centroids(conn)

    if party_centroids is None:
        conn.close()
        return

    # 3. Υπολογισμός similarities
    similarities = compute_party_similarities(party_centroids)

    # 4. Υπολογισμός PCA coordinates
    pca_dict = compute_party_pca(party_centroids)

    # 5. Αποθήκευση στη βάση
    save_party_data(conn, party_centroids, party_speech_counts, pca_dict, similarities)

    conn.close()

    # 6. Στατιστικά
    print("\n📊 ΤΕΛΙΚΑ ΣΤΑΤΙΣΤΙΚΑ")
    print("="*60)
    print(f"   Κόμματα: {len(party_centroids)}")
    print(f"   Pairwise similarities: {len(similarities)}")

    print("\n" + "=" * 80)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ Η ΑΝΑΛΥΣΗ!")
    print("=" * 80)
    print("\n💡 Επόμενο βήμα:")
    print("   Άνοιξε το webapp → Analytics → Party Similarity tab")
    print("   Θα δεις:")
    print("     • 2D scatter plot με όλα τα κόμματα")
    print("     • Similarity heatmap")
    print("     • Κοντινά κόμματα = παρόμοιες ομιλίες")


if __name__ == "__main__":
    main()
