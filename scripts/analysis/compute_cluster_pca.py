#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cluster PCA Visualization - 2D Dimensionality Reduction
Υπολογίζει PCA coordinates για clusters για visualization

Χρήση:
  python scripts/analysis/compute_cluster_pca.py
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


def compute_cluster_centroids(conn):
    """Υπολογίζει cluster centroids από LSI speech vectors."""
    print("\n🔄 Υπολογισμός cluster centroids...")
    cursor = conn.cursor()

    # Φόρτωση LSI vectors με cluster assignment
    print("   Φόρτωση LSI vectors με cluster info...")
    cursor.execute("""
    SELECT lsi.speech_id, lsi.vector_json, sc.cluster_id
    FROM lsi_speech_vectors lsi
    JOIN speech_clusters sc ON lsi.speech_id = sc.speech_id
    """)

    cluster_vectors = defaultdict(list)

    for speech_id, vector_json, cluster_id in tqdm(cursor.fetchall(), desc="   Processing"):
        vector = np.array(json.loads(vector_json))
        cluster_vectors[cluster_id].append(vector)

    if not cluster_vectors:
        print("❌ Δεν βρέθηκαν cluster assignments!")
        return None

    print(f"\n   ✓ Βρέθηκαν {len(cluster_vectors)} clusters")

    # Υπολογισμός centroids
    cluster_centroids = {}
    cluster_sizes = {}

    for cluster_id, vectors in tqdm(cluster_vectors.items(), desc="   Computing centroids"):
        vectors_array = np.array(vectors)
        centroid = np.mean(vectors_array, axis=0)
        cluster_centroids[cluster_id] = centroid
        cluster_sizes[cluster_id] = len(vectors)

    return cluster_centroids, cluster_sizes


def compute_pca(cluster_centroids):
    """Εφαρμόζει PCA για 2D."""
    print("\n🔄 Εφαρμογή PCA...")

    cluster_ids = sorted(cluster_centroids.keys())
    centroids_matrix = np.array([cluster_centroids[cid] for cid in cluster_ids])

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(centroids_matrix)

    print(f"   ✓ PCA completed! Explained variance: {pca.explained_variance_ratio_.sum():.2%}")

    pca_dict = {}
    for i, cluster_id in enumerate(cluster_ids):
        pca_dict[cluster_id] = (float(pca_coords[i, 0]), float(pca_coords[i, 1]))

    return pca_dict


def save_pca_coordinates(conn, pca_dict):
    """Αποθηκεύει PCA coordinates στον cluster_info πίνακα."""
    print("\n🔄 Αποθήκευση PCA coordinates...")
    cursor = conn.cursor()

    # Πρώτα check αν υπάρχουν οι στήλες
    cursor.execute("PRAGMA table_info(cluster_info)")
    columns = [col[1] for col in cursor.fetchall()]

    if 'pca_x' not in columns:
        cursor.execute("ALTER TABLE cluster_info ADD COLUMN pca_x REAL")
    if 'pca_y' not in columns:
        cursor.execute("ALTER TABLE cluster_info ADD COLUMN pca_y REAL")

    # Αποθήκευση
    for cluster_id, (pca_x, pca_y) in pca_dict.items():
        cursor.execute("""
        UPDATE cluster_info
        SET pca_x = ?, pca_y = ?
        WHERE cluster_id = ?
        """, (pca_x, pca_y, cluster_id))

    conn.commit()
    print("   ✅ PCA coordinates αποθηκεύτηκαν!")


def main():
    print("=" * 80)
    print("CLUSTER PCA VISUALIZATION")
    print("=" * 80)

    conn = sqlite3.connect(db_path)

    # 1. Υπολογισμός centroids
    result = compute_cluster_centroids(conn)
    if result is None:
        conn.close()
        return

    cluster_centroids, cluster_sizes = result

    # 2. PCA
    pca_dict = compute_pca(cluster_centroids)

    # 3. Αποθήκευση
    save_pca_coordinates(conn, pca_dict)

    conn.close()

    print("\n🎉 Ολοκληρώθηκε! Άνοιξε το webapp → Analytics → Clustering tab")


if __name__ == "__main__":
    main()
