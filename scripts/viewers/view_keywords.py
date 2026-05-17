"""
Προβολή αποτελεσμάτων keywords extraction
"""
import sqlite3
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')

def show_speech_keywords():
    """Δείχνει keywords για μια τυχαία ομιλία"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("KEYWORDS ΑΝΑ ΟΜΙΛΙΑ (Παράδειγμα)")
    print("="*60)

    cursor.execute("""
    SELECT s.speech_id, m.member_name, substr(s.speech_text, 1, 150) as preview
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    WHERE s.speech_id IN (
        SELECT DISTINCT speech_id FROM keywords_per_speech LIMIT 1
    )
    """)

    row = cursor.fetchone()
    if row:
        speech_id, member_name, preview = row
        print(f"\nΟμιλία #{speech_id} - {member_name}")
        print(f"Κείμενο: {preview}...")

        cursor.execute("""
        SELECT keyword, score, rank
        FROM keywords_per_speech
        WHERE speech_id = ?
        ORDER BY rank
        LIMIT 10
        """, (speech_id,))

        print("\nTop-10 Keywords:")
        for kw, score, rank in cursor.fetchall():
            print(f"  {rank:2d}. {kw:20s} (score: {score:.4f})")

    conn.close()

def show_member_keywords():
    """Δείχνει keywords για έναν βουλευτή"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("KEYWORDS ΑΝΑ ΒΟΥΛΕΥΤΗ (Top 10 Βουλευτές με περισσότερα keywords)")
    print("="*60)

    # Top 10 βουλευτές με περισσότερα keywords
    cursor.execute("""
    SELECT member_name, COUNT(*) as cnt
    FROM keywords_per_member
    GROUP BY member_name
    ORDER BY cnt DESC
    LIMIT 10
    """)

    for member_name, _ in cursor.fetchall():
        print(f"\n{member_name}:")

        cursor.execute("""
        SELECT keyword, score, rank
        FROM keywords_per_member
        WHERE member_name = ?
        ORDER BY rank
        LIMIT 10
        """, (member_name,))

        for kw, score, rank in cursor.fetchall():
            print(f"  {rank:2d}. {kw:20s} (score: {score:.4f})")

    conn.close()

def show_party_keywords():
    """Δείχνει keywords για κόμματα"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("KEYWORDS ΑΝΑ ΚΟΜΜΑ (Top 10 Κόμματα)")
    print("="*60)

    # Top 10 κόμματα
    cursor.execute("""
    SELECT party_name, COUNT(*) as cnt
    FROM keywords_per_party
    GROUP BY party_name
    ORDER BY cnt DESC
    LIMIT 10
    """)

    for party_name, _ in cursor.fetchall():
        print(f"\n{party_name}:")

        cursor.execute("""
        SELECT keyword, score, rank
        FROM keywords_per_party
        WHERE party_name = ?
        ORDER BY rank
        LIMIT 10
        """, (party_name,))

        for kw, score, rank in cursor.fetchall():
            print(f"  {rank:2d}. {kw:20s} (score: {score:.4f})")

    conn.close()

def show_temporal_keywords():
    """Δείχνει χρονική εξέλιξη keywords"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("ΧΡΟΝΙΚΗ ΕΞΕΛΙΞΗ KEYWORDS (Κόμμα με περισσότερα δεδομένα)")
    print("="*60)

    # Βρες το κόμμα με περισσότερα χρονικά δεδομένα
    cursor.execute("""
    SELECT party_name, COUNT(*) as cnt
    FROM keywords_temporal_party
    GROUP BY party_name
    ORDER BY cnt DESC
    LIMIT 1
    """)

    row = cursor.fetchone()
    if row:
        party_name = row[0]
        print(f"\nΚόμμα: {party_name}")

        cursor.execute("""
        SELECT DISTINCT year
        FROM keywords_temporal_party
        WHERE party_name = ?
        ORDER BY year DESC
        LIMIT 5
        """, (party_name,))

        years = [y[0] for y in cursor.fetchall()]

        for year in years:
            cursor.execute("""
            SELECT keyword
            FROM keywords_temporal_party
            WHERE party_name = ? AND year = ?
            ORDER BY rank
            LIMIT 5
            """, (party_name, year))

            keywords = [kw[0] for kw in cursor.fetchall()]
            print(f"  {year}: {', '.join(keywords)}")

    conn.close()

def show_statistics():
    """Δείχνει γενικά στατιστικά"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("ΣΤΑΤΙΣΤΙΚΑ")
    print("="*60)

    cursor.execute("SELECT COUNT(*) FROM keywords_per_speech")
    print(f"\nKeywords ανά ομιλία: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(DISTINCT speech_id) FROM keywords_per_speech")
    print(f"Μοναδικές ομιλίες: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(*) FROM keywords_per_member")
    print(f"\nKeywords ανά βουλευτή: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(DISTINCT member_name) FROM keywords_per_member")
    print(f"Μοναδικοί βουλευτές: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(*) FROM keywords_per_party")
    print(f"\nKeywords ανά κόμμα: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(DISTINCT party_name) FROM keywords_per_party")
    print(f"Μοναδικά κόμματα: {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(*) FROM keywords_temporal_member")
    print(f"\nKeywords χρονικά (βουλευτές): {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(DISTINCT member_name || '-' || year) FROM keywords_temporal_member")
    print(f"Μοναδικοί συνδυασμοί (βουλευτής, έτος): {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(*) FROM keywords_temporal_party")
    print(f"\nKeywords χρονικά (κόμματα): {cursor.fetchone()[0]:,}")

    cursor.execute("SELECT COUNT(DISTINCT party_name || '-' || year) FROM keywords_temporal_party")
    print(f"Μοναδικοί συνδυασμοί (κόμμα, έτος): {cursor.fetchone()[0]:,}")

    conn.close()

def main():
    print("\n" + "="*60)
    print("ΠΡΟΒΟΛΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ KEYWORDS EXTRACTION")
    print("="*60)

    show_statistics()
    show_speech_keywords()
    show_member_keywords()
    show_party_keywords()
    show_temporal_keywords()

    print("\n" + "="*60)
    print("ΤΕΛΟΣ")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
