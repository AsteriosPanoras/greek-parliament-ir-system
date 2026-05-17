#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Political Inconsistency Detection (ΜΕΡΟΣ 6)
Βρίσκει πολιτικούς με αντιφατικές ομιλίες - ΑΞΙΟΠΙΣΤΑ ΑΠΟΤΕΛΕΣΜΑΤΑ

1. TEMPORAL AWARENESS:
   - Temporal cluster diversity: μετρά αλλαγές cluster σε διαδοχικές ομιλίες
   - Temporal keyword variability: μετρά αλλαγές keywords διαδοχικά
   - Temporal ordering: όλες οι ομιλίες ταξινομημένες χρονολογικά

2. NORMALIZATION:
   - Όλα τα components κανονικοποιημένα σε 0-1
   - Αποφυγή bias από διαφορετικές κλίμακες

3. SAMPLE RELIABILITY:
   - Sigmoid weighting: τιμωρεί μέλη με λίγες ομιλίες
   - Minimum reliable speeches: 50 για πλήρη αξιοπιστία

4. BALANCED WEIGHTS:
   - LSI semantic variance: 40%
   - Temporal cluster diversity: 35%
   - Temporal keyword variability: 25%

METRICS:
1. LSI variance - διασπορά στο LSI space (semantic inconsistency)
2. Temporal cluster diversity - συχνότητα αλλαγών cluster
3. Temporal keyword variability - αλλαγή keywords σε διαδοχικές ομιλίες

OPTIMIZATIONS:
- Χρησιμοποιεί ήδη υπολογισμένα LSI vectors
- Χρησιμοποιεί ήδη υπολογισμένα clusters
- Χρησιμοποιεί ήδη υπολογισμένα keywords
- Temporal ordering via SQL ORDER BY
- Python aggregation για ταχύτητα
"""

import sqlite3
import numpy as np
import json
from tqdm import tqdm
from collections import defaultdict
import os
import sys
if sys.stdout.encoding != 'UTF-8':
    sys.stdout.reconfigure(encoding='utf-8')

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')

def load_data(conn, min_speeches=20):
    """
    Φόρτωση όλων των δεδομένων που χρειαζόμαστε
    OPTIMIZATION: Φορτώνουμε όλα μαζί για ταχύτητα
    TEMPORAL AWARENESS: Φορτώνουμε με sitting_date για temporal ordering

    Args:
        min_speeches: Minimum αριθμός ομιλιών (20-30 για αξιόπιστα αποτελέσματα)
    """
    print(f"\n🔄 Φόρτωση δεδομένων (min {min_speeches} ομιλίες/member)...")
    cursor = conn.cursor()

    # 1. Φόρτωση LSI vectors + clusters + member info + TEMPORAL DATA
    print("   Φόρτωση LSI vectors, clusters, member names και dates...")
    cursor.execute("""
    SELECT
        lsi.speech_id,
        lsi.vector_json,
        sc.cluster_id,
        m.member_name,
        sit.sitting_date
    FROM lsi_speech_vectors lsi
    JOIN speech_clusters sc ON lsi.speech_id = sc.speech_id
    JOIN speeches s ON lsi.speech_id = s.speech_id
    JOIN members m ON s.member_id = m.member_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    WHERE m.member_name IS NOT NULL
    ORDER BY m.member_name, sit.sitting_date, lsi.speech_id
    """)

    member_data = defaultdict(lambda: {'vectors': [], 'clusters': [], 'speech_ids': [], 'dates': []})

    for speech_id, vector_json, cluster_id, member_name, sitting_date in tqdm(cursor.fetchall(), desc="   Loading"):
        vector = json.loads(vector_json)
        member_data[member_name]['vectors'].append(vector)
        member_data[member_name]['clusters'].append(cluster_id)
        member_data[member_name]['speech_ids'].append(speech_id)
        member_data[member_name]['dates'].append(sitting_date)

    # Φιλτράρισμα - μόνο members με >= min_speeches
    member_data = {
        name: data for name, data in member_data.items()
        if len(data['speech_ids']) >= min_speeches
    }

    print(f"✅ Φορτώθηκαν δεδομένα για {len(member_data):,} members (με >= {min_speeches} ομιλίες, temporally ordered)")

    # 2. Φόρτωση keywords ανά ομιλία για keyword variability
    print("   Φόρτωση keywords ανά ομιλία...")
    cursor.execute("""
    SELECT speech_id, keyword
    FROM keywords_per_speech
    WHERE rank <= 5
    ORDER BY speech_id, rank
    """)

    speech_keywords = defaultdict(set)
    for speech_id, keyword in tqdm(cursor.fetchall(), desc="   Loading keywords"):
        speech_keywords[speech_id].add(keyword)

    print(f"✅ Φορτώθηκαν keywords για {len(speech_keywords):,} ομιλίες")

    return member_data, speech_keywords


def compute_lsi_variance(vectors):
    """
    Υπολογισμός διασποράς στο LSI space
    Μεγάλη variance = πιο αντιφατικός
    """
    vectors = np.array(vectors)
    # Mean variance across all dimensions
    variance = np.mean(np.var(vectors, axis=0))
    return float(variance)


def compute_cluster_diversity(clusters):
    """
    Υπολογισμός diversity clusters
    Περισσότερα unique clusters = πιο αντιφατικός
    """
    unique_clusters = len(set(clusters))
    total_clusters = len(clusters)
    # Normalized by total speeches
    diversity = unique_clusters / max(1, total_clusters)
    return diversity


def compute_keyword_variability(speech_ids, speech_keywords, sample_size=50):
    """
    Υπολογισμός keyword variability
    Χαμηλή Jaccard similarity = πιο αντιφατικός

    Args:
        sample_size: Πόσες ομιλίες να δειγματοληψουμε (50-100 για balance speed/accuracy)
    """
    # Παίρνουμε keywords για τις ομιλίες του member
    member_keyword_sets = [speech_keywords.get(sid, set()) for sid in speech_ids]
    member_keyword_sets = [kws for kws in member_keyword_sets if kws]

    if len(member_keyword_sets) < 2:
        return 0.0

    # Sample για ταχύτητα (αν πολλά)
    sample_limit = min(len(member_keyword_sets), sample_size)

    # Pairwise Jaccard similarity
    similarities = []
    for i in range(sample_limit):
        for j in range(i+1, sample_limit):
            set_i = member_keyword_sets[i]
            set_j = member_keyword_sets[j]

            intersection = len(set_i & set_j)
            union = len(set_i | set_j)

            if union > 0:
                similarity = intersection / union
                similarities.append(similarity)

    if not similarities:
        return 0.0

    # Average similarity
    avg_similarity = np.mean(similarities)

    # Variability = 1 - similarity (όσο πιο διαφορετικά τα keywords, τόσο μεγαλύτερη η variability)
    variability = 1.0 - avg_similarity

    return float(variability)


def compute_temporal_cluster_diversity(clusters):
    """
    TEMPORAL AWARENESS: Υπολογισμός πόσο συχνά αλλάζει cluster από ομιλία σε ομιλία

    Μετρά τη συχνότητα αλλαγών cluster στη χρονική σειρά ομιλιών.
    Πολλές αλλαγές = πιο αντιφατικός

    Returns:
        float: Normalized diversity (0-1), όπου 1 = αλλάζει cluster κάθε φορά
    """
    if len(clusters) < 2:
        return 0.0

    # Μέτρηση αλλαγών cluster σε διαδοχικές ομιλίες
    changes = 0
    for i in range(1, len(clusters)):
        if clusters[i] != clusters[i-1]:
            changes += 1

    # Normalize: changes / (speeches - 1)
    # Maximum changes = len(clusters) - 1 (αλλάζει κάθε φορά)
    max_changes = len(clusters) - 1
    temporal_diversity = changes / max_changes if max_changes > 0 else 0.0

    return float(temporal_diversity)


def compute_sliding_window_inconsistency(clusters, window_size=20):
    """
    SLIDING WINDOW INCONSISTENCY: Δίκαιη μετρική ανεξάρτητη από αριθμό ομιλιών

    ΙΔΕΑ: Αντί να μετράμε το συνολικό αριθμό αλλαγών, μετράμε την
    "ένταση" αλλαγών σε παράθυρα N ομιλιών.

    Παράδειγμα:
    - 20 ομιλίες, 10 διαφορετικά θέματα → ΠΟΛΥ ασυνεπής (0.5 θέματα/ομιλία)
    - 5000 ομιλίες, 20 διαφορετικά θέματα → ΠΟΛΥ συνεπής (0.004 θέματα/ομιλία)

    Args:
        clusters: List of cluster IDs (χρονολογικά ταξινομημένα)
        window_size: Μέγεθος παραθύρου (default: 20, όσα τα clusters)

    Returns:
        dict: {
            'window_diversity': Μέσος αριθμός unique clusters ανά window,
            'window_change_rate': Μέσος ρυθμός αλλαγών ανά window,
            'combined_score': Συνδυασμένο score
        }
    """
    if len(clusters) < 2:
        return {
            'window_diversity': 0.0,
            'window_change_rate': 0.0,
            'combined_score': 0.0
        }

    # Αν έχει λιγότερες ομιλίες από το window, χρησιμοποιούμε όλες
    actual_window = min(window_size, len(clusters))

    if len(clusters) <= actual_window:
        # Μόνο ένα "window" - όλες οι ομιλίες
        unique_ratio = len(set(clusters)) / len(clusters)
        changes = sum(1 for i in range(1, len(clusters)) if clusters[i] != clusters[i-1])
        change_rate = changes / max(1, len(clusters) - 1)
        return {
            'window_diversity': unique_ratio,
            'window_change_rate': change_rate,
            'combined_score': (unique_ratio + change_rate) / 2
        }

    # Sliding window analysis
    window_diversities = []
    window_change_rates = []

    # Βήμα: window_size / 2 για overlapping windows (πιο ακριβές)
    step = max(1, actual_window // 2)

    for i in range(0, len(clusters) - actual_window + 1, step):
        window = clusters[i:i + actual_window]

        # 1. Diversity: πόσα unique clusters στο window
        unique_in_window = len(set(window))
        diversity = unique_in_window / actual_window
        window_diversities.append(diversity)

        # 2. Change rate: πόσες αλλαγές στο window
        changes = sum(1 for j in range(1, len(window)) if window[j] != window[j-1])
        change_rate = changes / (actual_window - 1)
        window_change_rates.append(change_rate)

    # Μέσος όρος όλων των windows
    avg_diversity = np.mean(window_diversities)
    avg_change_rate = np.mean(window_change_rates)

    # Combined score (weighted average)
    combined = (avg_diversity * 0.4 + avg_change_rate * 0.6)

    return {
        'window_diversity': float(avg_diversity),
        'window_change_rate': float(avg_change_rate),
        'combined_score': float(combined)
    }


def compute_sliding_window_lsi_variance(vectors, window_size=20):
    """
    SLIDING WINDOW LSI VARIANCE: Δίκαιη μετρική semantic inconsistency

    Μετρά τη διασπορά LSI vectors ΑΝΑ WINDOW, όχι συνολικά.
    Έτσι κάποιος με 5000 ομιλίες δεν τιμωρείται επειδή κάλυψε πολλά θέματα
    στη διάρκεια της καριέρας του.

    Args:
        vectors: List of LSI vectors (χρονολογικά ταξινομημένα)
        window_size: Μέγεθος παραθύρου (default: 20)

    Returns:
        float: Μέση variance ανά window (normalized 0-1)
    """
    if len(vectors) < 2:
        return 0.0

    vectors = np.array(vectors)
    actual_window = min(window_size, len(vectors))

    if len(vectors) <= actual_window:
        # Μόνο ένα window
        variance = np.mean(np.var(vectors, axis=0))
        return float(variance)

    # Sliding window analysis
    window_variances = []
    step = max(1, actual_window // 2)

    for i in range(0, len(vectors) - actual_window + 1, step):
        window_vectors = vectors[i:i + actual_window]
        # Variance μέσα στο window
        window_var = np.mean(np.var(window_vectors, axis=0))
        window_variances.append(window_var)

    return float(np.mean(window_variances))


def compute_sliding_window_keyword_variability(speech_ids, speech_keywords, window_size=20):
    """
    SLIDING WINDOW KEYWORD VARIABILITY: Δίκαιη μετρική keyword changes

    Μετρά τις αλλαγές keywords ΑΝΑ WINDOW.

    Args:
        speech_ids: List of speech IDs (χρονολογικά ταξινομημένα)
        speech_keywords: Dict speech_id -> set of keywords
        window_size: Μέγεθος παραθύρου (default: 20)

    Returns:
        float: Μέση keyword variability ανά window (0-1)
    """
    # Παίρνουμε keywords για κάθε ομιλία
    keyword_sets = [speech_keywords.get(sid, set()) for sid in speech_ids]

    if len(keyword_sets) < 2:
        return 0.0

    actual_window = min(window_size, len(keyword_sets))

    def compute_window_variability(window_keywords):
        """Υπολογίζει variability μέσα σε ένα window"""
        # Φιλτράρουμε κενά sets
        valid_sets = [kws for kws in window_keywords if kws]
        if len(valid_sets) < 2:
            return 0.0

        # Jaccard similarity για διαδοχικά ζεύγη στο window
        similarities = []
        for i in range(len(valid_sets) - 1):
            set_i = valid_sets[i]
            set_j = valid_sets[i + 1]
            intersection = len(set_i & set_j)
            union = len(set_i | set_j)
            if union > 0:
                similarities.append(intersection / union)

        if not similarities:
            return 0.0

        # Variability = 1 - similarity
        return 1.0 - np.mean(similarities)

    if len(keyword_sets) <= actual_window:
        # Μόνο ένα window
        return compute_window_variability(keyword_sets)

    # Sliding window analysis
    window_variabilities = []
    step = max(1, actual_window // 2)

    for i in range(0, len(keyword_sets) - actual_window + 1, step):
        window_keywords = keyword_sets[i:i + actual_window]
        var = compute_window_variability(window_keywords)
        window_variabilities.append(var)

    return float(np.mean(window_variabilities))


def compute_temporal_keyword_variability(speech_ids, speech_keywords):
    """
    TEMPORAL AWARENESS: Υπολογισμός αλλαγής keywords σε διαδοχικές ομιλίες

    Μετρά πόσο διαφέρουν τα keywords ανάμεσα σε διαδοχικές ομιλίες.
    Μεγάλες αλλαγές = πιο αντιφατικός

    Returns:
        float: Normalized variability (0-1)
    """
    # Παίρνουμε keywords για κάθε ομιλία (στη σωστή σειρά)
    keyword_sets = [speech_keywords.get(sid, set()) for sid in speech_ids]
    keyword_sets = [kws for kws in keyword_sets if kws]

    if len(keyword_sets) < 2:
        return 0.0

    # Υπολογισμός Jaccard similarity για ΔΙΑΔΟΧΙΚΕΣ ομιλίες
    consecutive_similarities = []
    for i in range(len(keyword_sets) - 1):
        set_i = keyword_sets[i]
        set_j = keyword_sets[i + 1]

        intersection = len(set_i & set_j)
        union = len(set_i | set_j)

        if union > 0:
            similarity = intersection / union
            consecutive_similarities.append(similarity)

    if not consecutive_similarities:
        return 0.0

    # Average similarity μεταξύ διαδοχικών ομιλιών
    avg_consecutive_similarity = np.mean(consecutive_similarities)

    # Temporal variability = 1 - similarity
    # Όσο πιο διαφορετικά τα keywords διαδοχικά, τόσο μεγαλύτερη η variability
    temporal_variability = 1.0 - avg_consecutive_similarity

    return float(temporal_variability)


def compute_sample_reliability_weight(num_speeches, min_reliable=50, method='sigmoid'):
    """
    RELIABILITY WEIGHT: Τιμωρεί μέλη με λίγες ομιλίες

    Μέλη με λίγες ομιλίες (π.χ. <50) δεν πρέπει να θεωρούνται "αντιφατικά" λόγω
    τυχαίων διακυμάνσεων σε μικρό δείγμα.

    Args:
        num_speeches: Αριθμός ομιλιών του μέλους
        min_reliable: Minimum speeches για πλήρη αξιοπιστία (default: 50)
        method: 'sigmoid' ή 'log' scaling

    Returns:
        float: Weight (0-1), όπου 1 = πλήρης αξιοπιστία
    """
    if method == 'sigmoid':
        # Sigmoid scaling: smooth transition 0→1 γύρω από min_reliable
        # Στο min_reliable/2 → ~0.27, στο min_reliable → ~0.73
        x = (num_speeches - min_reliable/2) / (min_reliable/4)
        weight = 1.0 / (1.0 + np.exp(-x))
    else:  # log scaling
        # Logarithmic scaling
        weight = np.log(1 + num_speeches) / np.log(1 + min_reliable)
        weight = min(1.0, weight)

    return float(weight)


def normalize_components(member_data, speech_keywords):
    """
    NORMALIZATION: Υπολογισμός min/max για όλα τα components ώστε να κανονικοποιηθούν σε 0-1

    Χωρίς normalization, τα components έχουν διαφορετικές κλίμακες:
    - LSI variance: ~0.001-0.1
    - Cluster diversity: 0-1 (ήδη normalized)
    - Keyword variability: 0-1 (ήδη normalized)
    - Temporal cluster diversity: 0-1 (ήδη normalized)
    - Temporal keyword variability: 0-1 (ήδη normalized)

    Returns:
        dict: min/max values για κάθε component
    """
    print("   Υπολογισμός normalization bounds...")

    lsi_variances = []
    for data in member_data.values():
        lsi_var = compute_lsi_variance(data['vectors'])
        lsi_variances.append(lsi_var)

    lsi_min = np.min(lsi_variances) if lsi_variances else 0.0
    lsi_max = np.max(lsi_variances) if lsi_variances else 1.0

    # Avoid division by zero
    if lsi_max == lsi_min:
        lsi_max = lsi_min + 1e-6

    return {
        'lsi_min': lsi_min,
        'lsi_max': lsi_max
    }


def normalize_value(value, min_val, max_val):
    """
    Κανονικοποίηση τιμής σε 0-1 range

    Args:
        value: Η τιμή προς κανονικοποίηση
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        float: Normalized value (0-1)
    """
    if max_val == min_val:
        return 0.5  # Default mid-value αν όλες οι τιμές είναι ίδιες

    normalized = (value - min_val) / (max_val - min_val)
    return max(0.0, min(1.0, normalized))  # Clamp στο [0, 1]


def compute_inconsistency_scores(
    member_data,
    speech_keywords,
    lsi_weight=0.33,
    cluster_weight=0.34,
    keyword_weight=0.33,
    window_size=20
):
    """
    INCONSISTENCY SCORING - ΟΛΑ SLIDING WINDOW - 100% ΔΙΚΑΙΟ

    ΟΛΑ τα components υπολογίζονται με sliding window:
    1. LSI variance ανά window (όχι συνολικά)
    2. Cluster diversity ανά window
    3. Keyword variability ανά window

    Έτσι ένας βουλευτής με 20 ομιλίες συγκρίνεται ΔΙΚΑΙΑ
    με έναν βουλευτή με 5000 ομιλίες.

    Args:
        lsi_weight: Weight για window LSI variance (default: 0.33)
        cluster_weight: Weight για window cluster diversity (default: 0.34)
        keyword_weight: Weight για window keyword variability (default: 0.33)
        window_size: Μέγεθος παραθύρου (default: 20)

    Returns:
        dict: Scores με όλα τα components
    """
    print("\n🔄 Υπολογισμός inconsistency scores (ALL WINDOWED)...")
    print(f"   Weights: LSI={lsi_weight:.0%}, Cluster={cluster_weight:.0%}, Keyword={keyword_weight:.0%}")
    print(f"   Window size: {window_size} ομιλίες")
    print(f"   ✅ ΟΛΑ τα components είναι window-based (100% δίκαιο)")

    # Πρώτα υπολογίζουμε όλες τις window LSI variances για normalization
    print("   Υπολογισμός window LSI variances για normalization...")
    all_window_lsi = []
    for data in member_data.values():
        wlsi = compute_sliding_window_lsi_variance(data['vectors'], window_size)
        all_window_lsi.append(wlsi)

    lsi_min = min(all_window_lsi) if all_window_lsi else 0.0
    lsi_max = max(all_window_lsi) if all_window_lsi else 1.0
    if lsi_max == lsi_min:
        lsi_max = lsi_min + 1e-6

    scores = {}

    for member_name, data in tqdm(member_data.items(), desc="   Computing"):
        num_speeches = len(data['speech_ids'])

        # 1. WINDOW LSI variance (semantic inconsistency ανά window)
        window_lsi_raw = compute_sliding_window_lsi_variance(data['vectors'], window_size)
        window_lsi_norm = normalize_value(window_lsi_raw, lsi_min, lsi_max)

        # 2. WINDOW cluster analysis
        window_analysis = compute_sliding_window_inconsistency(data['clusters'], window_size=window_size)
        window_diversity = window_analysis['window_diversity']
        window_change_rate = window_analysis['window_change_rate']
        window_cluster_score = window_analysis['combined_score']

        # 3. WINDOW keyword variability
        window_keyword_var = compute_sliding_window_keyword_variability(
            data['speech_ids'], speech_keywords, window_size
        )

        # COMBINED SCORE - όλα window-based, 100% δίκαιο
        final_score = (
            lsi_weight * window_lsi_norm +
            cluster_weight * window_cluster_score +
            keyword_weight * window_keyword_var
        )

        scores[member_name] = {
            'total_score': final_score,
            # Window-based components
            'window_lsi_variance': window_lsi_norm,
            'window_diversity': window_diversity,
            'window_change_rate': window_change_rate,
            'window_cluster_combined': window_cluster_score,
            'window_keyword_variability': window_keyword_var,
            # Raw values
            'window_lsi_raw': window_lsi_raw,
            # Metadata
            'num_speeches': num_speeches,
            'num_clusters': len(set(data['clusters']))
        }

    print(f"✅ Υπολογίστηκαν scores για {len(scores):,} members (ALL WINDOWED)")
    return scores


def create_inconsistency_table(conn):
    """
    Δημιουργία πίνακα για inconsistency scores (ALL WINDOWED version)
    """
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS politician_inconsistency")

    cursor.execute("""
    CREATE TABLE politician_inconsistency (
        member_name TEXT PRIMARY KEY,
        inconsistency_score REAL NOT NULL,
        window_lsi_variance REAL,
        window_diversity REAL,
        window_change_rate REAL,
        window_cluster_combined REAL,
        window_keyword_variability REAL,
        window_lsi_raw REAL,
        num_speeches INTEGER,
        num_clusters INTEGER
    )
    """)

    # Indexes
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_inconsistency_score
    ON politician_inconsistency(inconsistency_score DESC)
    """)

    conn.commit()
    print("✅ Πίνακας politician_inconsistency δημιουργήθηκε (ALL WINDOWED - 100% δίκαιο)")


def save_inconsistency_scores(conn, scores):
    """
    Αποθήκευση scores στη βάση (ALL WINDOWED version)
    """
    print("\n🔄 Αποθήκευση scores στη βάση...")
    cursor = conn.cursor()

    batch_data = [
        (
            member_name,
            data['total_score'],
            data['window_lsi_variance'],
            data['window_diversity'],
            data['window_change_rate'],
            data['window_cluster_combined'],
            data['window_keyword_variability'],
            data['window_lsi_raw'],
            data['num_speeches'],
            data['num_clusters']
        )
        for member_name, data in scores.items()
    ]

    cursor.executemany("""
        INSERT INTO politician_inconsistency
        (member_name, inconsistency_score, window_lsi_variance, window_diversity,
         window_change_rate, window_cluster_combined, window_keyword_variability,
         window_lsi_raw, num_speeches, num_clusters)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, batch_data)

    conn.commit()
    print(f"✅ Αποθηκεύτηκαν {len(batch_data):,} scores")


def show_top_inconsistent(conn, n=20):
    """
    Εμφάνιση top-N πιο αντιφατικών πολιτικών (ALL WINDOWED version)
    """
    print(f"\n🏆 Top-{n} πιο αντιφατικοί πολιτικοί (ALL WINDOWED - 100% ΔΙΚΑΙΟ):")
    print("="*140)

    cursor = conn.cursor()
    cursor.execute("""
    SELECT
        member_name,
        inconsistency_score,
        window_lsi_variance,
        window_cluster_combined,
        window_keyword_variability,
        num_speeches,
        num_clusters
    FROM politician_inconsistency
    ORDER BY inconsistency_score DESC
    LIMIT ?
    """, (n,))

    print(f"\n{'#':<4} {'Member Name':<32} {'Score':<7} {'WinLSI':<8} {'WinClust':<9} {'WinKeywd':<9} {'Speeches':<9} {'Clusters':<8}")
    print("-"*140)

    for rank, row in enumerate(cursor.fetchall(), start=1):
        name, score, win_lsi, win_clust, win_kw, num_speeches, num_clusters = row
        print(f"{rank:<4} {name[:31]:<32} {score:.4f}  "
              f"{win_lsi:.4f}   {win_clust:.4f}    {win_kw:.4f}    "
              f"{num_speeches:<9} {num_clusters:<8}")

    print("\n" + "="*140)
    print("Legend: Score=Final score (33% LSI + 34% Cluster + 33% Keyword)")
    print("        WinLSI=Window LSI variance, WinClust=Window cluster diversity,")
    print("        WinKeywd=Window keyword variability")
    print("        ✅ ΟΛΑ μετρώνται ανά window 20 ομιλιών - ΔΙΚΑΙΟ για όλους!")


def main():
    print("="*80)
    print("POLITICAL INCONSISTENCY DETECTION - ALL WINDOWED (100% ΔΙΚΑΙΟ)")
    print("="*80)
    print("\n🎯 ΟΛΑ ΤΑ COMPONENTS ΕΙΝΑΙ WINDOW-BASED:")
    print("   ✅ Window LSI Variance - semantic inconsistency ανά 20 ομιλίες")
    print("   ✅ Window Cluster Diversity - αλλαγές θεμάτων ανά 20 ομιλίες")
    print("   ✅ Window Keyword Variability - αλλαγές keywords ανά 20 ομιλίες")
    print("\n📊 ΓΙΑΤΙ ΕΙΝΑΙ ΔΙΚΑΙΟ:")
    print("   • Βουλευτής με 20 ομιλίες → 1 window → μετριέται")
    print("   • Βουλευτής με 5000 ομιλίες → ~250 windows → μέσος όρος")
    print("   • Και οι δύο κρίνονται με την ΙΔΙΑ κλίμακα!")
    print("\n💡 WEIGHTS: LSI (33%), Cluster (34%), Keywords (33%)")
    print("💡 Window size: 20 ομιλίες")
    print("💡 Min speeches για φιλτράρισμα: 20\n")

    conn = sqlite3.connect(db_path)

    # 1. Φόρτωση δεδομένων (με temporal ordering)
    MIN_SPEECHES_FILTER = 20
    WINDOW_SIZE = 20
    member_data, speech_keywords = load_data(conn, min_speeches=MIN_SPEECHES_FILTER)

    # 2. Υπολογισμός inconsistency scores - ΟΛΑ WINDOWED
    scores = compute_inconsistency_scores(
        member_data,
        speech_keywords,
        lsi_weight=0.33,
        cluster_weight=0.34,
        keyword_weight=0.33,
        window_size=WINDOW_SIZE
    )

    # 3. Δημιουργία πίνακα
    create_inconsistency_table(conn)

    # 4. Αποθήκευση
    save_inconsistency_scores(conn, scores)

    # 5. Εμφάνιση top-20
    show_top_inconsistent(conn, n=20)

    conn.close()

    print("\n"+ "="*80)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ - ALL WINDOWED INCONSISTENCY!")
    print("="*80)
    print("\n💡 Χρήση:")
    print("   SELECT * FROM politician_inconsistency ORDER BY inconsistency_score DESC LIMIT 10")
    print("\n📖 Για να δεις όλα τα components:")
    print("   SELECT member_name, inconsistency_score, window_lsi_variance,")
    print("          window_cluster_combined, window_keyword_variability,")
    print("          num_speeches, num_clusters")
    print("   FROM politician_inconsistency ORDER BY inconsistency_score DESC LIMIT 10")


if __name__ == "__main__":
    main()
