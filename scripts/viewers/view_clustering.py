"""
Προβολή αποτελεσμάτων clustering
"""
import sqlite3
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')

def show_statistics():
    """Δείχνει γενικά στατιστικά"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print("ΣΤΑΤΙΣΤΙΚΑ CLUSTERING")
    print("="*80)

    cursor.execute("SELECT COUNT(*) FROM speech_clusters")
    total_speeches = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM cluster_info")
    total_clusters = cursor.fetchone()[0]

    print(f"\nΣυνολικές ομιλίες: {total_speeches:,}")
    print(f"Αριθμός clusters: {total_clusters}")

    # Cluster size statistics
    cursor.execute("""
    SELECT MIN(CAST(size AS INTEGER)), MAX(CAST(size AS INTEGER)), AVG(CAST(size AS INTEGER))
    FROM cluster_info
    """)
    min_size, max_size, avg_size = cursor.fetchone()
    print(f"\nΜέγεθος clusters:")
    print(f"  Min: {min_size:,} ομιλίες")
    print(f"  Max: {max_size:,} ομιλίες")
    print(f"  Avg: {int(avg_size):,} ομιλίες")

    conn.close()

def show_top_clusters(n=10):
    """Δείχνει top-N μεγαλύτερα clusters"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print(f"TOP-{n} ΜΕΓΑΛΥΤΕΡΑ CLUSTERS")
    print("="*80)

    cursor.execute("""
    SELECT cluster_id, CAST(size AS INTEGER) as size, top_keywords, avg_distance
    FROM cluster_info
    ORDER BY size DESC
    LIMIT ?
    """, (n,))

    for cluster_id, size, keywords, avg_dist in cursor.fetchall():
        print(f"\nCluster {cluster_id}:")
        print(f"  Μέγεθος: {size:,} ομιλίες")
        print(f"  Avg distance: {avg_dist:.4f}")
        print(f"  Keywords: {keywords}")

    conn.close()

def show_cluster_details(cluster_id):
    """Δείχνει λεπτομέρειες για συγκεκριμένο cluster"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print(f"CLUSTER {cluster_id} - ΛΕΠΤΟΜΕΡΕΙΕΣ")
    print("="*80)

    # Cluster info
    cursor.execute("""
    SELECT CAST(size AS INTEGER) as size, top_keywords, avg_distance
    FROM cluster_info
    WHERE cluster_id = ?
    """, (cluster_id,))

    row = cursor.fetchone()
    if not row:
        print(f"Cluster {cluster_id} δεν βρέθηκε!")
        conn.close()
        return

    size, keywords, avg_dist = row
    print(f"\nΜέγεθος: {size:,} ομιλίες")
    print(f"Avg distance: {avg_dist:.4f}")
    print(f"Keywords: {keywords}")

    # Sample speeches
    print(f"\nΠαράδειγμα ομιλιών (5 πρώτες):")
    cursor.execute("""
    SELECT sc.speech_id, m.member_name, substr(s.speech_text, 1, 100) as preview, sc.distance_to_centroid
    FROM speech_clusters sc
    JOIN speeches s ON sc.speech_id = s.speech_id
    JOIN members m ON s.member_id = m.member_id
    WHERE sc.cluster_id = ?
    ORDER BY sc.distance_to_centroid
    LIMIT 5
    """, (cluster_id,))

    for speech_id, member, preview, dist in cursor.fetchall():
        print(f"\n  Speech #{speech_id} - {member}")
        print(f"  Distance: {dist:.4f}")
        print(f"  Preview: {preview}...")

    conn.close()

def show_cluster_distribution():
    """Δείχνει κατανομή μεγεθών clusters"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print("ΚΑΤΑΝΟΜΗ ΜΕΓΕΘΟΥΣ CLUSTERS")
    print("="*80)

    cursor.execute("""
    SELECT
        CASE
            WHEN CAST(size AS INTEGER) >= 500000 THEN '500k+'
            WHEN CAST(size AS INTEGER) >= 300000 THEN '300k-500k'
            WHEN CAST(size AS INTEGER) >= 100000 THEN '100k-300k'
            WHEN CAST(size AS INTEGER) >= 50000 THEN '50k-100k'
            WHEN CAST(size AS INTEGER) >= 10000 THEN '10k-50k'
            ELSE '<10k'
        END as range,
        COUNT(*) as count
    FROM cluster_info
    GROUP BY range
    ORDER BY MIN(CAST(size AS INTEGER)) DESC
    """)

    print("\nΜέγεθος         | Αριθμός Clusters")
    print("-