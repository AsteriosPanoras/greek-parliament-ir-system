"""
Database service - Όλες οι database queries.
"""
import os
import sqlite3

# --- Path setup ---
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
db_path = os.path.join(project_root, 'speeches.db')


def get_speech_text_and_meta(speech_id):
    """Ανάκτηση του πλήρους κειμένου και των metadata μιας ομιλίας."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE s.speech_id = ?
    """, (speech_id,))
    result = cursor.fetchone()
    conn.close()
    return dict(result) if result else None


def search_speeches_by_keywords_batch(keywords, year_from=None, year_to=None, speaker=None, party=None,
                                       score_func=None, score_keywords=None, top_n=100, batch_size=5000):
    """
    BATCH SEARCH: Εξετάζει ΟΛΕΣ τις ομιλίες σε batches, κρατάει τις top-N.

    Αντί να φορτώνει όλα στη μνήμη:
    1. Φέρνει 1000 ομιλίες (batch)
    2. Υπολογίζει scores
    3. Κρατάει τις top-N του batch
    4. Επαναλαμβάνει μέχρι να τελειώσουν
    5. Merge όλων των top-N → τελικές top-N

    Args:
        keywords: List of keywords for SQL LIKE (original words with accents)
        score_func: Function(speech_text, keywords_set) -> (score, stems_matched, density)
        score_keywords: List of stems for scoring (if None, uses keywords)
        top_n: Πόσα αποτελέσματα να επιστρέψει (default 100)
        batch_size: Μέγεθος batch (default 1000)

    Returns:
        List of top-N speeches sorted by score
    """
    if not keywords or not score_func:
        return []

    # Αν δεν δόθηκαν score_keywords, χρησιμοποίησε τα keywords
    if score_keywords is None:
        score_keywords = keywords

    import heapq

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Δημιουργία WHERE clause
    # ΣΗΜΕΙΩΣΗ: SQLite LOWER() δεν δουλεύει με ελληνικά!
    # Ψάχνουμε για lowercase + Capitalized εκδοχές
    keyword_conditions = []
    params = []
    for keyword in keywords:
        kw_lower = keyword.lower()
        kw_cap = keyword.capitalize()  # Πρώτο γράμμα κεφαλαίο
        # Ψάχνουμε και τις δύο εκδοχές
        keyword_conditions.append("(s.speech_text LIKE ? OR s.speech_text LIKE ?)")
        params.append(f"%{kw_lower}%")
        params.append(f"%{kw_cap}%")

    query = f"""
        SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE ({" OR ".join(keyword_conditions)})
    """

    if speaker:
        # SQLite LOWER() δεν δουλεύει με ελληνικά - ψάχνουμε και τις δύο εκδοχές
        query += " AND (m.member_name LIKE ? OR m.member_name LIKE ?)"
        params.append(f"%{speaker.lower()}%")
        params.append(f"%{speaker.capitalize()}%")

    if party:
        query += " AND (p.party_name LIKE ? OR p.party_name LIKE ?)"
        params.append(f"%{party.lower()}%")
        params.append(f"%{party.capitalize()}%")

    if year_from:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))

    if year_to:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    # Χρήση cursor για streaming (δεν φορτώνει όλα στη μνήμη)
    cursor.execute(query, params)

    # Χρησιμοποιούμε τα score_keywords (stems) για scoring, όχι τα SQL keywords
    keywords_set = set(score_keywords)
    top_heap = []  # Min-heap για top-N
    total_examined = 0
    batch_num = 0

    while True:
        # Fetch batch
        batch = cursor.fetchmany(batch_size)
        if not batch:
            break

        batch_num += 1

        for row in batch:
            speech = dict(row)
            total_examined += 1

            # Υπολογισμός score
            score, stems_matched, density = score_func(speech['speech_text'], keywords_set)

            if stems_matched > 0:
                speech['_relevance_score'] = score
                speech['_stems_matched'] = stems_matched

                # Χρήση heap για efficient top-N
                if len(top_heap) < top_n:
                    heapq.heappush(top_heap, (score, total_examined, speech))
                elif score > top_heap[0][0]:
                    heapq.heapreplace(top_heap, (score, total_examined, speech))

        # Progress log κάθε 2 batches (10,000 speeches)
        if batch_num % 2 == 0:
            min_threshold = top_heap[0][0] if top_heap else 0
            print(f"[BATCH SEARCH] {total_examined:,} speeches, threshold: {min_threshold:.2f}")

    conn.close()

    # Εξαγωγή και ταξινόμηση αποτελεσμάτων
    results = [speech for (score, idx, speech) in sorted(top_heap, reverse=True)]

    print(f"[BATCH SEARCH] Examined {total_examined:,} speeches in {batch_num} batches, returning top {len(results)}")

    return results


def search_speeches_by_keywords(keywords, year_from=None, year_to=None, speaker=None, party=None, limit=500):
    """
    Simple keyword search (για backwards compatibility).
    Για full search χρησιμοποίησε search_speeches_by_keywords_batch().
    """
    if not keywords:
        return []

    if limit is None or limit > 2000:
        limit = 2000

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # ΣΗΜΕΙΩΣΗ: SQLite LOWER() δεν δουλεύει με ελληνικά!
    keyword_conditions = []
    params = []
    for keyword in keywords:
        kw_lower = keyword.lower()
        kw_cap = keyword.capitalize()
        keyword_conditions.append("(s.speech_text LIKE ? OR s.speech_text LIKE ?)")
        params.append(f"%{kw_lower}%")
        params.append(f"%{kw_cap}%")

    query = f"""
        SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE ({" OR ".join(keyword_conditions)})
    """

    if speaker:
        # Ψάχνουμε και lowercase και capitalized
        query += " AND (m.member_name LIKE ? OR m.member_name LIKE ?)"
        params.append(f"%{speaker.lower()}%")
        params.append(f"%{speaker.capitalize()}%")

    if party:
        query += " AND (p.party_name LIKE ? OR p.party_name LIKE ?)"
        params.append(f"%{party.lower()}%")
        params.append(f"%{party.capitalize()}%")

    if year_from:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))
    if year_to:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    query += " ORDER BY sit.sitting_date DESC"
    query += " LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_speeches_by_filter(speaker=None, year_from=None, year_to=None, party=None, limit=None, batch_size=2000):
    """
    Ανάκτηση ομιλιών με βάση φίλτρα.
    Χρησιμοποιεί batch fetching για memory safety.

    Args:
        speaker: Φίλτρο βουλευτή
        year_from, year_to: Χρονικά φίλτρα
        party: Φίλτρο κόμματος
        limit: None = όλες οι ομιλίες, αριθμός = max ομιλίες
        batch_size: Πόσες να φέρνει κάθε φορά (memory safety)
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    query = """
        SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE 1=1
    """
    params = []

    if speaker:
        # SQLite LOWER() δεν δουλεύει με ελληνικά
        query += " AND (m.member_name LIKE ? OR m.member_name LIKE ?)"
        params.append(f"%{speaker.lower()}%")
        params.append(f"%{speaker.capitalize()}%")

    if party:
        # SQLite LOWER() δεν δουλεύει με ελληνικά
        query += " AND (p.party_name LIKE ? OR p.party_name LIKE ?)"
        params.append(f"%{party.lower()}%")
        params.append(f"%{party.capitalize()}%")
    if year_from:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))
    if year_to:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    query += " ORDER BY sit.sitting_date DESC"

    # Αν υπάρχει limit, το προσθέτουμε στο SQL
    if limit:
        query += " LIMIT ?"
        params.append(limit)

    cursor.execute(query, params)

    # Batch fetching για memory safety
    results = []
    while True:
        batch = cursor.fetchmany(batch_size)
        if not batch:
            break
        results.extend([dict(row) for row in batch])
        # Αν έχουμε limit και το φτάσαμε, σταματάμε
        if limit and len(results) >= limit:
            results = results[:limit]
            break

    conn.close()
    return results


def get_speeches_by_party(party_name, year_from=None, year_to=None, limit=None, batch_size=2000):
    """
    Ανάκτηση ομιλιών με βάση το κόμμα.
    Χρησιμοποιεί batch fetching για memory safety.

    Args:
        limit: None = όλες οι ομιλίες, αριθμός = max ομιλίες
        batch_size: Πόσες να φέρνει κάθε φορά (memory safety)
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # SQLite LOWER() δεν δουλεύει με ελληνικά
    query = """
        SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE (p.party_name LIKE ? OR p.party_name LIKE ?)
    """
    params = [f"%{party_name.lower()}%", f"%{party_name.capitalize()}%"]

    if year_from:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))
    if year_to:
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    query += " ORDER BY sit.sitting_date DESC"

    if limit:
        query += " LIMIT ?"
        params.append(limit)

    cursor.execute(query, params)

    # Batch fetching για memory safety
    results = []
    while True:
        batch = cursor.fetchmany(batch_size)
        if not batch:
            break
        results.extend([dict(row) for row in batch])
        if limit and len(results) >= limit:
            results = results[:limit]
            break

    conn.close()
    return results


def get_all_members():
    """Επιστρέφει λίστα με όλα τα ονόματα των βουλευτών."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT member_name FROM members ORDER BY member_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]


def get_all_parties():
    """Επιστρέφει λίστα με όλα τα ονόματα των κομμάτων."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT party_name FROM parties ORDER BY party_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]


def get_parties_for_member(member_name):
    """Επιστρέφει τα κόμματα στα οποία ανήκε ένας βουλευτής."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # SQLite LOWER() δεν δουλεύει με ελληνικά
    cursor.execute("""
        SELECT DISTINCT p.party_name
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        WHERE (m.member_name LIKE ? OR m.member_name LIKE ?)
        ORDER BY p.party_name
    """, (f"%{member_name.lower()}%", f"%{member_name.capitalize()}%"))
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]


def get_members_for_party(party_name):
    """Επιστρέφει τους βουλευτές που ανήκαν σε ένα κόμμα."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # SQLite LOWER() δεν δουλεύει με ελληνικά
    cursor.execute("""
        SELECT DISTINCT m.member_name
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        WHERE (p.party_name LIKE ? OR p.party_name LIKE ?)
        ORDER BY m.member_name
    """, (f"%{party_name.lower()}%", f"%{party_name.capitalize()}%"))
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]


def get_speeches_by_member(member_name, year_from=None, year_to=None, limit=None):
    """Ανάκτηση όλων των ομιλιών ενός βουλευτή."""
    return get_speeches_by_filter(speaker=member_name, year_from=year_from, year_to=year_to, limit=limit)


# --- Advanced Insights Queries ---

def get_top_similarities(k=10):
    """Επιστρέφει top-k πιο όμοια ζεύγη βουλευτών."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT member1_name, member2_name, similarity_score, rank
    FROM member_similarities
    WHERE rank <= ?
    ORDER BY rank
    """, (k,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_similarity_stats():
    """Επιστρέφει στατιστικά για τις ομοιότητες βουλευτών."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM member_similarities")
    total = cursor.fetchone()[0]

    cursor.execute("""
    SELECT MIN(similarity_score), MAX(similarity_score), AVG(similarity_score)
    FROM member_similarities
    """)
    min_s, max_s, avg_s = cursor.fetchone()

    cursor.execute("""
    SELECT
        CASE
            WHEN similarity_score >= 0.9 THEN '0.9-1.0'
            WHEN similarity_score >= 0.8 THEN '0.8-0.9'
            WHEN similarity_score >= 0.7 THEN '0.7-0.8'
            WHEN similarity_score >= 0.6 THEN '0.6-0.7'
            WHEN similarity_score >= 0.5 THEN '0.5-0.6'
            ELSE '<0.5'
        END as range,
        COUNT(*) as count
    FROM member_similarities
    GROUP BY range
    ORDER BY range DESC
    """)

    distribution = [{'range': row[0], 'count': row[1]} for row in cursor.fetchall()]
    conn.close()

    return {
        'total_pairs': total,
        'min_score': min_s,
        'max_score': max_s,
        'avg_score': avg_s,
        'distribution': distribution
    }


def get_cluster_speeches(cluster_id, limit=10):
    """Επιστρέφει sample ομιλιών για ένα συγκεκριμένο cluster με metadata."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT
        s.speech_id,
        s.speech_text,
        m.member_name,
        p.party_name,
        sit.sitting_date
    FROM speech_clusters sc
    JOIN speeches s ON sc.speech_id = s.speech_id
    JOIN members m ON s.member_id = m.member_id
    JOIN parties p ON s.party_id = p.party_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    WHERE sc.cluster_id = ?
    LIMIT ?
    """, (cluster_id, limit))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_top_clusters(n=10):
    """Επιστρέφει top-N μεγαλύτερα clusters με sample ομιλιών."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT cluster_id, CAST(size AS INTEGER) as size, top_keywords, avg_distance
    FROM cluster_info
    ORDER BY size DESC
    LIMIT ?
    """, (n,))

    results = cursor.fetchall()
    conn.close()

    # Για κάθε cluster, πάρε sample ομιλιών
    clusters = []
    for row in results:
        cluster = dict(row)
        # Πάρε τις πρώτες 5 ομιλίες του cluster
        cluster['sample_speeches'] = get_cluster_speeches(cluster['cluster_id'], limit=5)
        clusters.append(cluster)

    return clusters


def get_cluster_stats():
    """Επιστρέφει στατιστικά για clustering."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM speech_clusters")
    total_speeches = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM cluster_info")
    total_clusters = cursor.fetchone()[0]

    cursor.execute("""
    SELECT MIN(CAST(size AS INTEGER)), MAX(CAST(size AS INTEGER)), AVG(CAST(size AS INTEGER))
    FROM cluster_info
    """)
    min_size, max_size, avg_size = cursor.fetchone()

    conn.close()

    return {
        'total_speeches': total_speeches,
        'total_clusters': total_clusters,
        'min_size': min_size,
        'max_size': max_size,
        'avg_size': int(avg_size) if avg_size else 0
    }


def get_lsi_topics(n=None):
    """Επιστρέφει θεματικές περιοχές (LSI topics). Αν n=None, επιστρέφει όλα."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if n is None:
        cursor.execute("""
        SELECT topic_id, topic_name, top_keywords, explained_variance
        FROM lsi_topics
        ORDER BY topic_id
        """)
    else:
        cursor.execute("""
        SELECT topic_id, topic_name, top_keywords, explained_variance
        FROM lsi_topics
        ORDER BY topic_id
        LIMIT ?
        """, (n,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_lsi_topics_pca(n=None):
    """Επιστρέφει LSI topics με PCA coordinates για 2D visualization."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if n is None:
        cursor.execute("""
        SELECT topic_id, topic_name, top_keywords, explained_variance, pca_x, pca_y
        FROM lsi_topics
        WHERE pca_x IS NOT NULL AND pca_y IS NOT NULL
        ORDER BY topic_id
        """)
    else:
        cursor.execute("""
        SELECT topic_id, topic_name, top_keywords, explained_variance, pca_x, pca_y
        FROM lsi_topics
        WHERE pca_x IS NOT NULL AND pca_y IS NOT NULL
        ORDER BY topic_id
        LIMIT ?
        """, (n,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_party_similarity_data():
    """Επιστρέφει party vectors και similarities για visualization."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Πάρε party vectors με PCA coordinates
    cursor.execute("""
    SELECT party_name, pca_x, pca_y, num_speeches
    FROM party_vectors
    WHERE pca_x IS NOT NULL AND pca_y IS NOT NULL
    ORDER BY num_speeches DESC
    """)
    parties = [dict(row) for row in cursor.fetchall()]

    # Πάρε similarities
    cursor.execute("""
    SELECT party1_name, party2_name, similarity_score
    FROM party_similarities
    ORDER BY similarity_score DESC
    """)
    similarities = [dict(row) for row in cursor.fetchall()]

    conn.close()

    return {
        'parties': parties,
        'similarities': similarities
    }


def get_clusters_pca():
    """Επιστρέφει clusters με PCA coordinates για visualization."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT cluster_id, CAST(size AS INTEGER) as size, top_keywords, pca_x, pca_y
    FROM cluster_info
    WHERE pca_x IS NOT NULL AND pca_y IS NOT NULL
    ORDER BY size DESC
    """)

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_temporal_evolution(entity_name, entity_type='member'):
    """
    Επιστρέφει χρονική εξέλιξη LSI components για βουλευτή ή κόμμα.
    entity_type: 'member' ή 'party'
    Βελτιστοποιημένο: φορτώνει μόνο τα πρώτα 3 components από κάθε vector.
    """
    import json
    import numpy as np
    from collections import defaultdict

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # SQLite LOWER() δεν δουλεύει με ελληνικά
    if entity_type == 'member':
        query = """
        SELECT
            lsi.vector_json,
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN CAST(substr(sit.sitting_date, 1, 4) AS INTEGER)
                WHEN sit.sitting_date LIKE '__/__/____' THEN CAST(substr(sit.sitting_date, 7, 4) AS INTEGER)
                ELSE CAST(substr(sit.sitting_date, 1, 4) AS INTEGER)
            END as year
        FROM lsi_speech_vectors lsi
        JOIN speeches s ON lsi.speech_id = s.speech_id
        JOIN members m ON s.member_id = m.member_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE (m.member_name LIKE ? OR m.member_name LIKE ?)
        """
        params = (f"%{entity_name.lower()}%", f"%{entity_name.capitalize()}%")
    else:  # party
        query = """
        SELECT
            lsi.vector_json,
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN CAST(substr(sit.sitting_date, 1, 4) AS INTEGER)
                WHEN sit.sitting_date LIKE '__/__/____' THEN CAST(substr(sit.sitting_date, 7, 4) AS INTEGER)
                ELSE CAST(substr(sit.sitting_date, 1, 4) AS INTEGER)
            END as year
        FROM lsi_speech_vectors lsi
        JOIN speeches s ON lsi.speech_id = s.speech_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE (p.party_name LIKE ? OR p.party_name LIKE ?)
        """
        params = (f"%{entity_name.lower()}%", f"%{entity_name.capitalize()}%")

    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()

    if not results:
        return None

    # Group by year and compute average LSI components (optimized)
    yearly_components = defaultdict(lambda: {'lsi_0': [], 'lsi_1': [], 'lsi_2': [], 'count': 0})

    # Parse JSON and extract only first 3 components
    for row in results:
        vector = json.loads(row['vector_json'])
        year = row['year']

        # Extract only first 3 components (optimization)
        yearly_components[year]['lsi_0'].append(vector[0])
        if len(vector) > 1:
            yearly_components[year]['lsi_1'].append(vector[1])
        if len(vector) > 2:
            yearly_components[year]['lsi_2'].append(vector[2])
        yearly_components[year]['count'] += 1

    # Compute averages per year
    temporal_data = []
    for year in sorted(yearly_components.keys()):
        data = yearly_components[year]

        temporal_data.append({
            'year': year,
            'num_speeches': data['count'],
            'lsi_0': float(np.mean(data['lsi_0'])) if data['lsi_0'] else 0,
            'lsi_1': float(np.mean(data['lsi_1'])) if data['lsi_1'] else 0,
            'lsi_2': float(np.mean(data['lsi_2'])) if data['lsi_2'] else 0
        })

    return temporal_data


def get_top_inconsistencies(k=10):
    """Επιστρέφει top-k πιο ασυνεπείς βουλευτές."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT member_name, inconsistency_score, window_lsi_variance,
           window_diversity, window_change_rate, window_cluster_combined,
           window_keyword_variability, window_lsi_raw, num_speeches, num_clusters
    FROM politician_inconsistency
    ORDER BY inconsistency_score DESC
    LIMIT ?
    """, (k,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_top_consistent(k=10):
    """Επιστρέφει top-k πιο συνεπείς βουλευτές (χαμηλότερο inconsistency score)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT member_name, inconsistency_score, window_lsi_variance,
           window_diversity, window_change_rate, window_cluster_combined,
           window_keyword_variability, window_lsi_raw, num_speeches, num_clusters
    FROM politician_inconsistency
    ORDER BY inconsistency_score ASC
    LIMIT ?
    """, (k,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]


def get_inconsistency_stats():
    """Επιστρέφει στατιστικά για την ασυνέπεια βουλευτών."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM politician_inconsistency")
    total = cursor.fetchone()[0]

    cursor.execute("""
    SELECT MIN(inconsistency_score), MAX(inconsistency_score), AVG(inconsistency_score)
    FROM politician_inconsistency
    """)
    min_s, max_s, avg_s = cursor.fetchone()

    conn.close()

    return {
        'total_politicians': total,
        'min_score': min_s,
        'max_score': max_s,
        'avg_score': avg_s
    }


def get_member_inconsistency_details(member_name):
    """Επιστρέφει λεπτομερή στοιχεία ασυνέπειας για έναν βουλευτή."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Πάρε τα inconsistency stats
    cursor.execute("""
    SELECT inconsistency_score, window_lsi_variance, window_diversity,
           window_change_rate, window_cluster_combined, window_keyword_variability,
           window_lsi_raw, num_speeches, num_clusters
    FROM politician_inconsistency
    WHERE member_name = ?
    """, (member_name,))

    inconsistency_data = cursor.fetchone()

    if not inconsistency_data:
        conn.close()
        return None

    # Πάρε τις ομιλίες του βουλευτή ομαδοποιημένες ανά cluster
    cursor.execute("""
    SELECT
        s.speech_id,
        s.speech_text,
        sc.cluster_id,
        ci.top_keywords,
        sit.sitting_date,
        p.party_name
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    JOIN speech_clusters sc ON s.speech_id = sc.speech_id
    JOIN cluster_info ci ON sc.cluster_id = ci.cluster_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    JOIN parties p ON s.party_id = p.party_id
    WHERE m.member_name = ?
    ORDER BY sc.cluster_id, sit.sitting_date
    """, (member_name,))

    speeches = cursor.fetchall()

    # Για κάθε ομιλία, πάρε τα top-5 keywords
    speech_keywords = {}
    for speech in speeches:
        cursor.execute("""
        SELECT keyword, score
        FROM keywords_per_speech
        WHERE speech_id = ?
        ORDER BY rank
        LIMIT 5
        """, (speech['speech_id'],))
        keywords = cursor.fetchall()
        speech_keywords[speech['speech_id']] = [kw['keyword'] for kw in keywords]

    conn.close()

    # Ομαδοποίηση ομιλιών ανά cluster
    clusters = {}
    all_speech_keywords = []  # Για keyword variability visualization

    for speech in speeches:
        cluster_id = speech['cluster_id']
        speech_id = speech['speech_id']
        keywords = speech_keywords.get(speech_id, [])

        if cluster_id not in clusters:
            clusters[cluster_id] = {
                'cluster_id': cluster_id,
                'top_keywords': speech['top_keywords'],
                'speeches': []
            }
        clusters[cluster_id]['speeches'].append({
            'speech_id': speech_id,
            'speech_text': speech['speech_text'],
            'sitting_date': speech['sitting_date'],
            'party_name': speech['party_name'],
            'keywords': keywords  # Προσθήκη keywords ανά ομιλία
        })

        # Κρατάμε τα keywords όλων των ομιλιών για visualization
        if keywords:
            all_speech_keywords.append({
                'speech_id': speech_id,
                'date': speech['sitting_date'],
                'keywords': keywords,
                'cluster_id': cluster_id
            })

    return {
        'member_name': member_name,
        'inconsistency_score': inconsistency_data['inconsistency_score'],
        'window_lsi_variance': inconsistency_data['window_lsi_variance'],
        'window_diversity': inconsistency_data['window_diversity'],
        'window_change_rate': inconsistency_data['window_change_rate'],
        'window_cluster_combined': inconsistency_data['window_cluster_combined'],
        'window_keyword_variability': inconsistency_data['window_keyword_variability'],
        'window_lsi_raw': inconsistency_data['window_lsi_raw'],
        'num_speeches': inconsistency_data['num_speeches'],
        'num_clusters': inconsistency_data['num_clusters'],
        'clusters': list(clusters.values()),
        'speech_keywords': all_speech_keywords  # Keywords timeline
    }
