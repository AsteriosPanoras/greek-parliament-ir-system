#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Speech Clustering με K-Means - MEMORY EFFICIENT & DISCRIMINATIVE
Μέρος 5 της εργασίας: Ομαδοποίηση ομιλιών

MEMORY EFFICIENCY:
- Sample-based training (50k) → model fitting χωρίς full load
- Batch prediction → όλα τα 2.5M vectors χωρίς OOM
- Streaming DB writes → δεν κρατά όλα στη RAM

SCIENTIFIC RIGOR:
- Controlled k-range [5, 10, 15, 20, 25] → systematic exploration
- Two-stage k selection: Elbow (coarse) → Silhouette (local refinement)
- Discriminative keywords: intra-cluster / inter-cluster ratio
- MiniBatchKMeans: proven approximation με minimal accuracy loss

JUSTIFICATIONS:
- Silhouette: comparative metric (relative ranking), όχι absolute quality
- MiniBatchKMeans: καλή προσέγγιση centroids, πολύ χαμηλότερο cost
- Discriminative keywords: όχι generic "government/policy", αλλά cluster-specific

Χρόνος: ~3-5 λεπτά για 2.5M ομιλίες
"""

import sqlite3
import numpy as np
import json
import logging
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm
from collections import defaultdict
import os
import random

# Logging setup (όχι print spam)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')

# Kneed library για αυτόματο elbow detection (optional - εγκατάσταση: pip install kneed)
try:
    from kneed import KneeLocator
    KNEED_AVAILABLE = True
except ImportError:
    KNEED_AVAILABLE = False
    print("⚠️  Η βιβλιοθήκη 'kneed' δεν είναι εγκατεστημένη.")
    print("   Για καλύτερο elbow detection: pip install kneed")
    print("   Θα χρησιμοποιηθεί απλοποιημένη μέθοδος.\n")


def load_lsi_sample(conn, sample_size):
    """
    Φόρτωση random sample από LSI vectors για training
    MEMORY EFFICIENT: Φορτώνει μόνο sample, όχι όλα
    """
    logging.info(f"Φόρτωση random sample ({sample_size:,} vectors) για training...")
    cursor = conn.cursor()

    # Random sampling για αντιπροσωπευτικότητα
    cursor.execute("""
    SELECT speech_id, vector_json
    FROM lsi_speech_vectors
    ORDER BY RANDOM()
    LIMIT ?
    """, (sample_size,))

    rows = cursor.fetchall()
    logging.info(f"Φορτώθηκαν {len(rows):,} sample vectors")

    speech_ids = []
    vectors = []

    for speech_id, vector_json in tqdm(rows, desc="Parsing JSON", leave=False):
        speech_ids.append(speech_id)
        vectors.append(json.loads(vector_json))

    vectors_matrix = np.array(vectors)
    logging.info(f"Sample matrix shape: {vectors_matrix.shape}")

    return speech_ids, vectors_matrix


def predict_and_save_batches(conn, model, batch_size=50000):
    """
    Prediction σε ΟΛΟΥΣ τους vectors + STREAMING DB writes

    ΚΛΕΙΔΙ: Δεν κρατά αποτελέσματα στη RAM - γράφει κατευθείαν στη βάση
    Webapp-ready: Αξιόπιστο για οποιοδήποτε μέγεθος corpus

    Returns: total_count (για verification)
    """
    logging.info(f"Prediction σε όλα τα vectors (batches των {batch_size:,})...")
    cursor = conn.cursor()

    # Count total
    cursor.execute("SELECT COUNT(*) FROM lsi_speech_vectors")
    total = cursor.fetchone()[0]
    logging.info(f"Σύνολο: {total:,} speeches")

    # Clear old results
    cursor.execute("DELETE FROM speech_clusters")
    conn.commit()

    total_processed = 0
    offset = 0

    while True:
        cursor.execute("""
        SELECT speech_id, vector_json
        FROM lsi_speech_vectors
        ORDER BY speech_id
        LIMIT ? OFFSET ?
        """, (batch_size, offset))

        batch = cursor.fetchall()
        if not batch:
            break

        logging.info(f"Batch {offset//batch_size + 1}: Processing {len(batch)} vectors...")

        # Parse batch
        batch_ids = []
        batch_vectors = []
        for speech_id, vector_json in batch:
            batch_ids.append(speech_id)
            batch_vectors.append(json.loads(vector_json))

        batch_matrix = np.array(batch_vectors)

        # Predict
        batch_labels = model.predict(batch_matrix)
        batch_distances = model.transform(batch_matrix).min(axis=1)

        # STREAMING INSERT (δεν κρατά στη RAM)
        batch_data = [
            (int(batch_ids[i]), int(batch_labels[i]), float(batch_distances[i]))
            for i in range(len(batch_ids))
        ]

        cursor.executemany(
            "INSERT INTO speech_clusters (speech_id, cluster_id, distance_to_centroid) VALUES (?, ?, ?)",
            batch_data
        )
        conn.commit()

        total_processed += len(batch)
        offset += len(batch)

    logging.info(f"✅ Predicted και αποθήκευσε όλες τις {total_processed:,} ομιλίες")

    return total_processed


def find_optimal_k_elbow(vectors, k_range=[5, 10, 15, 20, 25], sample_size=50000):
    """
    Elbow Method για εύρεση βέλτιστου k

    Χρησιμοποιεί controlled k-range για systematic exploration:
    - Coarse search σε περιορισμένο range
    - Αποφυγή υπερβολικά μεγάλων k (αδικαιολόγητα πολύπλοκα)

    OPTIMIZATION: Χρησιμοποιεί sample για ταχύτητα (δεν αλλάζει το elbow)
    """
    logging.info("Elbow Method - Coarse search για βέλτιστο k...")
    logging.info(f"Δοκιμάζω k values: {k_range}")

    # Sampling για ταχύτητα
    if len(vectors) > sample_size:
        logging.info(f"Χρήση δείγματος {sample_size:,} από {len(vectors):,} vectors για ταχύτητα")
        indices = np.random.choice(len(vectors), sample_size, replace=False)
        sample_vectors = vectors[indices]
    else:
        sample_vectors = vectors

    inertias = []

    for k in tqdm(k_range, desc="K-Means για κάθε k", leave=False):
        # MiniBatchKMeans: Καλή προσέγγιση centroids με πολύ χαμηλότερο cost
        # Για elbow detection, το σχετικό pattern (όχι απόλυτα values) έχει σημασία
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=5000,
            random_state=42,
            n_init=3,
            max_iter=100
        )
        kmeans.fit(sample_vectors)
        inertias.append(kmeans.inertia_)

    # Εύρεση του "elbow" με KneeLocator (αν διαθέσιμο) ή απλοποιημένη μέθοδο
    if KNEED_AVAILABLE:
        kneedle = KneeLocator(
            k_range, inertias,
            curve='convex',
            direction='decreasing'
        )
        suggested_k = kneedle.elbow if kneedle.elbow else k_range[len(k_range)//2]
    else:
        # Fallback: Απλοποιημένη μέθοδος με 2η παράγωγο
        if len(k_range) >= 3:
            differences = np.diff(inertias)
            second_diff = np.diff(differences)
            elbow_idx = np.argmax(second_diff) + 1
            suggested_k = k_range[elbow_idx]
        else:
            suggested_k = k_range[len(k_range)//2]

    logging.info("Inertia values:")
    for k, inertia in zip(k_range, inertias):
        marker = " ← Elbow" if k == suggested_k else ""
        logging.info(f"  k={k:2d}: {inertia:,.0f}{marker}")

    logging.info(f"Προτεινόμενο k από Elbow Method: {suggested_k}")

    return suggested_k, dict(zip(k_range, inertias))


def find_optimal_k_silhouette(vectors, k_candidates, sample_size=50000):
    """
    Silhouette Analysis για local refinement γύρω από το elbow

    ΣΗΜΑΝΤΙΚΟ: Silhouette χρησιμοποιείται ΣΥΓΚΡΙΤΙΚΑ (relative ranking),
    όχι ως απόλυτο quality metric. Σε high-dimensional semantic spaces
    τα απόλυτα values δεν είναι το κλειδί - το relative ordering είναι.

    OPTIMIZATION: Sampling για fit + silhouette computation
    Επιστρέφει fitted model για το βέλτιστο k (να μην ξανατρέχουμε)
    """
    logging.info("Silhouette Analysis - Local refinement...")
    logging.info(f"Δοκιμάζω k values: {k_candidates}")
    logging.info("(Silhouette: comparative metric, όχι absolute quality)")

    # Sampling για ταχύτητα
    if len(vectors) > sample_size:
        logging.info(f"Χρήση δείγματος {sample_size:,} από {len(vectors):,} vectors")
        indices = np.random.choice(len(vectors), sample_size, replace=False)
        sample_vectors = vectors[indices]
    else:
        sample_vectors = vectors

    silhouette_scores = []
    fitted_models = []

    for k in tqdm(k_candidates, desc="Silhouette για κάθε k", leave=False):
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=5000,
            random_state=42,
            n_init=10,
            max_iter=100
        )
        labels = kmeans.fit_predict(sample_vectors)
        fitted_models.append(kmeans)

        # Silhouette score (sample αν πολύ μεγάλο)
        if len(sample_vectors) > 30000:
            sil_sample_size = 20000
            sil_indices = np.random.choice(len(sample_vectors), sil_sample_size, replace=False)
            score = silhouette_score(sample_vectors[sil_indices], labels[sil_indices])
        else:
            score = silhouette_score(sample_vectors, labels)

        silhouette_scores.append(score)

    best_idx = np.argmax(silhouette_scores)
    best_k = k_candidates[best_idx]
    best_model = fitted_models[best_idx]

    logging.info("Silhouette scores:")
    for k, score in zip(k_candidates, silhouette_scores):
        marker = " ← Best" if k == best_k else ""
        logging.info(f"  k={k:2d}: {score:.4f}{marker}")

    logging.info(f"Βέλτιστο k από Silhouette: {best_k}")

    return best_k, best_model, dict(zip(k_candidates, silhouette_scores))


def extract_cluster_keywords(
    conn,
    n_clusters,
    top_k=10,
    min_keyword_appearances=5,
    max_global_freq=0.5
):
    """
    Εξαγωγή FILTERED DISCRIMINATIVE keywords για κάθε cluster

    WEBAPP-READY IMPROVEMENTS:
    1. Φιλτράρει σπάνια keywords (< min_appearances στο cluster)
    2. Φιλτράρει generic keywords (> max_global_freq σε όλο το corpus)
    3. Dynamic sampling: μικρά clusters → όλα, μεγάλα → representative sample
    4. Discriminative scoring: intra-cluster / inter-cluster ratio

    Args:
        conn: DB connection
        n_clusters: Αριθμός clusters
        top_k: Top keywords ανά cluster
        min_keyword_appearances: Minimum εμφανίσεις στο cluster (default: 5)
        max_global_freq: Maximum % εμφανίσεων globally (default: 0.5 = 50%)

    Returns:
        cluster_keywords: Dict[cluster_id -> List[keywords]]
    """
    logging.info(f"Εξαγωγή filtered discriminative top-{top_k} keywords...")
    cursor = conn.cursor()

    # 1. Get cluster assignments from DB
    logging.info("Φόρτωση cluster assignments...")
    cursor.execute("SELECT speech_id, cluster_id FROM speech_clusters")
    cluster_assignments = {sid: cid for sid, cid in cursor.fetchall()}

    # Count total speeches for global frequency threshold
    total_speeches = len(cluster_assignments)
    max_global_appearances = int(total_speeches * max_global_freq)

    # 2. Φόρτωση keywords with global stats
    logging.info("Φόρτωση keywords και global statistics...")
    cursor.execute("""
    SELECT speech_id, keyword, score
    FROM keywords_per_speech
    ORDER BY speech_id
    """)

    speech_keywords = defaultdict(list)
    all_keyword_appearances = defaultdict(int)  # How many speeches each keyword appears in
    all_keyword_scores = defaultdict(list)  # For global average

    for speech_id, keyword, score in tqdm(cursor.fetchall(), desc="Loading keywords", leave=False):
        speech_keywords[speech_id].append((keyword, score))
        all_keyword_appearances[keyword] += 1
        all_keyword_scores[keyword].append(score)

    # Pre-compute global averages (faster)
    global_avg_scores = {kw: np.mean(scores) for kw, scores in all_keyword_scores.items()}

    # 3. Εξαγωγή FILTERED DISCRIMINATIVE keywords ανά cluster
    logging.info("Aggregation ανά cluster με filtering...")
    cluster_keywords = {}

    # Get cluster sizes for dynamic sampling
    cursor.execute("""
    SELECT cluster_id, COUNT(*) as size
    FROM speech_clusters
    GROUP BY cluster_id
    """)
    cluster_sizes = {cid: size for cid, size in cursor.fetchall()}

    for cluster_id in tqdm(range(n_clusters), desc="Processing clusters"):
        cluster_size = cluster_sizes.get(cluster_id, 0)

        if cluster_size == 0:
            cluster_keywords[cluster_id] = []
            continue

        # DYNAMIC SAMPLING: small clusters → all, large → representative sample
        if cluster_size <= 1000:
            sample_size = cluster_size  # Use all
        elif cluster_size <= 10000:
            sample_size = 5000
        else:
            sample_size = 10000  # Large clusters

        # Get speech IDs for this cluster
        cursor.execute("""
        SELECT speech_id
        FROM speech_clusters
        WHERE cluster_id = ?
        ORDER BY RANDOM()
        LIMIT ?
        """, (cluster_id, sample_size))

        cluster_speech_ids = [row[0] for row in cursor.fetchall()]

        # Aggregation keywords
        keyword_scores = defaultdict(list)
        for sid in cluster_speech_ids:
            if sid in speech_keywords:
                for keyword, score in speech_keywords[sid]:
                    keyword_scores[keyword].append(score)

        # FILTERING + DISCRIMINATIVENESS
        discriminative_scores = {}

        for kw, scores in keyword_scores.items():
            # FILTER 1: Min appearances in cluster
            if len(scores) < min_keyword_appearances:
                continue

            # FILTER 2: Max global frequency (remove generic keywords)
            if all_keyword_appearances[kw] > max_global_appearances:
                continue

            # DISCRIMINATIVENESS: intra-cluster avg / global avg
            cluster_avg = np.mean(scores)
            global_avg = global_avg_scores.get(kw, 1e-6)
            discriminative_scores[kw] = cluster_avg / (global_avg + 1e-6)

        # Sort by discriminativeness
        sorted_keywords = sorted(discriminative_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        cluster_keywords[cluster_id] = [kw for kw, _ in sorted_keywords]

    logging.info("✅ Filtered discriminative keywords εξήχθησαν")
    return cluster_keywords


def compute_cluster_metrics(conn, n_clusters):
    """
    Υπολογισμός validation metrics ανά cluster

    WEBAPP DISPLAY:
    - Cluster size (αριθμός ομιλιών)
    - Average distance to centroid (cohesion metric)
    - Relative size (% του συνόλου)

    Returns:
        Dict[cluster_id -> metrics_dict]
    """
    logging.info("Υπολογισμός validation metrics ανά cluster...")
    cursor = conn.cursor()

    # Get overall stats
    cursor.execute("SELECT COUNT(*) FROM speech_clusters")
    total_speeches = cursor.fetchone()[0]

    cluster_metrics = {}

    for cluster_id in range(n_clusters):
        cursor.execute("""
        SELECT
            COUNT(*) as size,
            AVG(distance_to_centroid) as avg_distance,
            MIN(distance_to_centroid) as min_distance,
            MAX(distance_to_centroid) as max_distance
        FROM speech_clusters
        WHERE cluster_id = ?
        """, (cluster_id,))

        size, avg_dist, min_dist, max_dist = cursor.fetchone()

        cluster_metrics[cluster_id] = {
            'size': int(size or 0),
            'avg_distance': float(avg_dist or 0),
            'min_distance': float(min_dist or 0),
            'max_distance': float(max_dist or 0),
            'relative_size': (size / total_speeches * 100) if total_speeches > 0 else 0
        }

    logging.info("✅ Cluster metrics υπολογίστηκαν")
    return cluster_metrics


def create_clustering_tables(conn):
    """
    Δημιουργία πινάκων για clustering αποτελέσματα

    WEBAPP-READY IMPROVEMENTS:
    - Timestamp για reproducibility
    - Model version για tracking
    - Indexes για fast queries (cluster_id και speech_id)
    - Extended metrics (min/max distance, relative size)
    """
    cursor = conn.cursor()

    # Drop old tables
    cursor.execute("DROP TABLE IF EXISTS speech_clusters")
    cursor.execute("DROP TABLE IF EXISTS cluster_info")

    # Πίνακας με cluster assignment κάθε ομιλίας
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS speech_clusters (
        speech_id INTEGER PRIMARY KEY,
        cluster_id INTEGER NOT NULL,
        distance_to_centroid REAL,
        FOREIGN KEY(speech_id) REFERENCES speeches(speech_id)
    )
    """
    )

    # Πίνακας με πληροφορίες κάθε cluster (EXTENDED METRICS)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cluster_info (
        cluster_id INTEGER PRIMARY KEY,
        size INTEGER,
        top_keywords TEXT,
        avg_distance REAL,
        min_distance REAL,
        max_distance REAL,
        relative_size REAL,
        timestamp TEXT,
        model_version TEXT
    )
    """
    )

    # Indexes για fast lookups
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_cluster_id
    ON speech_clusters(cluster_id)
    """
    )

    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_speech_id_lookup
    ON speech_clusters(speech_id)
    """
    )

    conn.commit()
    logging.info("✅ Πίνακες clustering δημιουργήθηκαν (με extended metrics)")


def save_clustering_results(conn, cluster_keywords, cluster_metrics, n_clusters):
    """
    Αποθήκευση αποτελεσμάτων στη βάση (DB-BASED APPROACH)

    WEBAPP-READY: Δεν παίρνει speech_ids/labels/distances από RAM
    Διαβάζει από τη DB (ήδη αποθηκευμένα από predict_and_save_batches)

    Args:
        conn: DB connection
        cluster_keywords: Dict[cluster_id -> List[keywords]]
        cluster_metrics: Dict[cluster_id -> metrics_dict]
        n_clusters: Αριθμός clusters
    """
    import datetime

    logging.info("Αποθήκευση cluster info στη βάση...")
    cursor = conn.cursor()

    # Timestamp και model version για reproducibility
    timestamp = datetime.datetime.now().isoformat()
    model_version = "MiniBatchKMeans_v1"

    # Αποθήκευση cluster info με extended metrics
    for cluster_id in range(n_clusters):
        metrics = cluster_metrics.get(cluster_id, {})
        keywords = cluster_keywords.get(cluster_id, [])
        keywords_str = ', '.join(keywords)

        cursor.execute("""
        INSERT INTO cluster_info (
            cluster_id, size, top_keywords,
            avg_distance, min_distance, max_distance, relative_size,
            timestamp, model_version
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            cluster_id,
            metrics.get('size', 0),
            keywords_str,
            metrics.get('avg_distance', 0.0),
            metrics.get('min_distance', 0.0),
            metrics.get('max_distance', 0.0),
            metrics.get('relative_size', 0.0),
            timestamp,
            model_version
        ))

    conn.commit()
    logging.info("✅ Cluster info αποθηκεύτηκε")


def main():
    # REPRODUCIBILITY: Σταθερά seeds για consistent results
    np.random.seed(42)
    random.seed(42)

    print("=" * 80)
    print("SPEECH CLUSTERING - MEMORY EFFICIENT & DISCRIMINATIVE (ΜΕΡΟΣ 5)")
    print("=" * 80)
    print("\n✅ Sample-based training → memory efficient")
    print("✅ Batch prediction → πλήρης coverage χωρίς OOM")
    print("✅ Discriminative keywords → intra/inter-cluster ratio")
    print("✅ Controlled k-range → systematic exploration\n")

    conn = sqlite3.connect(db_path)

    # 1. Φόρτωση SAMPLE για training (memory efficient)
    TRAINING_SAMPLE = 50000
    sample_ids, sample_vectors = load_lsi_sample(conn, sample_size=TRAINING_SAMPLE)

    # 2. Εύρεση βέλτιστου k με two-stage approach
    # Stage 1: Elbow Method - coarse search
    k_range = [5, 10, 15, 20, 25]  # Controlled range
    elbow_k, inertias = find_optimal_k_elbow(sample_vectors, k_range, sample_size=TRAINING_SAMPLE)

    # Stage 2: Silhouette Analysis - local refinement
    k_candidates = [max(5, elbow_k - 2), elbow_k, elbow_k + 2]
    k_candidates = sorted(set(k_candidates))  # Remove duplicates
    optimal_k, best_model, silhouette_scores = find_optimal_k_silhouette(
        sample_vectors, k_candidates, sample_size=TRAINING_SAMPLE
    )

    print(f"\n🎯 Τελικό βέλτιστο k: {optimal_k}")

    # 3. Δημιουργία πινάκων (ΠΡΙΝ το prediction)
    create_clustering_tables(conn)

    # 4. ΚΛΕΙΔΙ: Batch prediction σε ΟΛΟΥΣ + STREAMING DB writes
    # Δεν φορτώνει όλα στη μνήμη - webapp-ready approach
    total_processed = predict_and_save_batches(conn, best_model, batch_size=50000)
    logging.info(f"✅ Processed {total_processed:,} speeches")

    # 5. Εξαγωγή FILTERED DISCRIMINATIVE keywords από DB
    cluster_keywords = extract_cluster_keywords(
        conn,
        n_clusters=optimal_k,
        top_k=10,
        min_keyword_appearances=5,
        max_global_freq=0.5
    )

    # 6. Υπολογισμός cluster metrics από DB
    cluster_metrics = compute_cluster_metrics(conn, optimal_k)

    # 7. Αποθήκευση cluster info (keywords + metrics)
    save_clustering_results(conn, cluster_keywords, cluster_metrics, optimal_k)

    # 8. Στατιστικά
    print("\n" + "="*60)
    print("📊 ΣΤΑΤΙΣΤΙΚΑ CLUSTERING")
    print("="*60)

    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM speech_clusters")
    total_speeches = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM cluster_info")
    total_clusters = cursor.fetchone()[0]

    print(f"   Συνολικές ομιλίες: {total_speeches:,}")
    print(f"   Αριθμός clusters: {total_clusters}")

    # Top-5 μεγαλύτερα clusters με extended metrics
    print("\n🏆 Top-5 μεγαλύτερα clusters:")
    print("-"*80)

    cursor.execute("""
    SELECT cluster_id, size, top_keywords, avg_distance, relative_size
    FROM cluster_info
    ORDER BY size DESC
    LIMIT 5
    """
    )

    for cluster_id, size, keywords, avg_dist, rel_size in cursor.fetchall():
        print(f"Cluster {cluster_id}: {int(size):,} ομιλίες ({rel_size:.1f}% του συνόλου)")
        print(f"   Avg distance: {avg_dist:.4f}")
        print(f"   Keywords: {keywords[:70]}...\n")

    conn.close()

    print("\n" + "=" * 60)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ ΤΟ CLUSTERING!")
    print("=" * 60)
    print(f"\n✅ Οι ομιλίες ομαδοποιήθηκαν σε {optimal_k} clusters")
    print("✅ Extended metrics: size, avg/min/max distance, relative_size")
    print("✅ Filtered discriminative keywords")
    print("✅ Webapp-ready DB storage με timestamp και model_version")
    print("\n💡 Χρήση:")
    print("   - Cluster info: SELECT * FROM cluster_info")
    print("   - Speech cluster: SELECT cluster_id FROM speech_clusters WHERE speech_id = X")
    print("   - All metrics: SELECT cluster_id, size, relative_size, avg_distance FROM cluster_info")


if __name__ == "__main__":
    main()
