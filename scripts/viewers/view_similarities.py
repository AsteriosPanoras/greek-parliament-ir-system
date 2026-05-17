"""
Προβολή top-k ομοιοτήτων βουλευτών
Query με: WHERE rank <= k
"""
import sqlite3
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')

def show_top_k_similarities(k=10):
    """Δείχνει top-k πιο όμοια ζεύγη βουλευτών"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print(f"TOP-{k} ΠΙΟ ΟΜΟΙΑ ΖΕΥΓΗ ΒΟΥΛΕΥΤΩΝ")
    print("="*80)

    cursor.execute("""
    SELECT member1_name, member2_name, similarity_score, rank
    FROM member_similarities
    WHERE rank <= ?
    ORDER BY rank
    """, (k,))

    for row in cursor.fetchall():
        name1, name2, score, rank = row
        print(f"{rank:3d}. {name1[:35]:35} ↔ {name2[:35]:35} | Score: {score:.4f}")

    conn.close()

def show_statistics():
    """Δείχνει στατιστικά"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*80)
    print("ΣΤΑΤΙΣΤΙΚΑ ΟΜΟΙΟΤΗΤΩΝ")
    print("="*80)

    cursor.execute("SELECT COUNT(*) FROM member_similarities")
    total = cursor.fetchone()[0]
    print(f"\nΣυνολικά ζεύγη: {total:,}")

    cursor.execute("SELECT MIN(similarity_score), MAX(similarity_score), AVG(similarity_score) FROM member_similarities")
    min_s, max_s, avg_s = cursor.fetchone()
    print(f"Min similarity: {min_s:.4f}")
    print(f"Max similarity: {max_s:.4f}")
    print(f"Avg similarity: {avg_s:.4f}")

    # Κατανομή
    print("\n Κατανομή similarities:")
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

    for range_val, count in cursor.fetchall():
        print(f"  {range_val}: {count:,} ζεύγη")

    conn.close()

def main():
    print("\n" + "="*80)
    print("ΠΡΟΒΟΛΗ ΟΜΟΙΟΤΗΤΩΝ ΒΟΥΛΕΥΤΩΝ")
    print("="*80)

    show_statistics()

    # Δείξε διάφορα k
    for k in [10, 20, 50]:
        show_top_k_similarities(k)

    print("\n" + "="*80)
    print("ΠΑΡΑΔΕΙΓΜΑΤΑ QUERIES")
    print("="*80)
    print("\n Για top-k ομοιότητες:")
    for k in [2, 5, 10, 20, 50, 100]:
        print(f"  - Top-{k}: SELECT * FROM member_similarities WHERE rank <= {k}")

    print("\n" + "="*80)
    print("ΤΕΛΟΣ")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
