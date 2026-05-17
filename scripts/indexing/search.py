"""
Έξυπνο search με BM25 ranking algorithm + Greek lemmatization.
Βρίσκει όλες τις οικογένειες λέξεων (αναζήτηση, αναζήτησης, αναζητούν...)!
"""
from rank_bm25 import BM25Okapi
import os
import pickle
import numpy as np
import sqlite3
import re
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
index_dir = os.path.join(project_root, 'search_index')
db_path = os.path.join(project_root, 'speeches.db')
sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
from stop_words import GREEK_STOPWORDS
import Stemmer

# Έλεγχος αν υπάρχει το index
if not os.path.exists(index_dir):
    print("❌ Δεν βρέθηκε το search index!")
    print("   Τρέξε πρώτα: python build_index.py")
    exit(1)

print("⚡ Φόρτωση BM25 index...")
with open(os.path.join(index_dir, 'bm25.pkl'), 'rb') as f:
    bm25 = pickle.load(f)

with open(os.path.join(index_dir, 'speech_ids.pkl'), 'rb') as f:
    speech_ids = pickle.load(f)

with open(os.path.join(index_dir, 'metadata.pkl'), 'rb') as f:
    metadata = pickle.load(f)

print(f"✅ Φορτώθηκαν {len(speech_ids):,} ομιλίες\n")

# Initialize Greek stemmer (Snowball algorithm)
stemmer = Stemmer.Stemmer('greek')


def preprocess_text(text):
    """
    Έξυπνο preprocessing με Greek lemmatization (ΓΡΗΓΟΡΟ - batch processing).
    Μετατρέπει όλες τις μορφές μιας λέξης στη βασική της (lemma).
    Π.χ.: αναζήτηση, αναζητήσεων, αναζητούν → αναζητ
    """
    # Lowercase και καθαρισμός
    text = text.lower()

    # Αφαίρεση σημείων στίξης και ειδικών χαρακτήρων
    text = re.sub(r'[^\w\s]', ' ', text)

    # Tokenization
    tokens = text.split()

    # Φιλτράρισμα stopwords και μικρών λέξεων ΠΡΙΝ το stemming
    filtered_tokens = [
        token for token in tokens
        if token not in GREEK_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    # Batch stemming - ΠΟΛΥ πιο γρήγορο!
    if filtered_tokens:
        lemmatized_tokens = stemmer.stemWords(filtered_tokens)
        return lemmatized_tokens
    else:
        return []


def get_speech_text(speech_id):
    """
    Ανάκτηση του κειμένου μιας ομιλίας από τη βάση
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT speech_text FROM speeches WHERE speech_id = ?", (speech_id,))
    result = cursor.fetchone()
    conn.close()
    return result[0] if result else ""


def search(query, top_k=10):
    """
    BM25 search με έξυπνο preprocessing - πολύ καλύτερο από TF-IDF!
    """
    print(f"🔍 Αναζήτηση: '{query}'")

    # Preprocess το query
    query_tokens = preprocess_text(query)

    if not query_tokens:
        print("⚠️  Δεν βρέθηκαν σημαντικές λέξεις στο query")
        return []

    print(f"   Tokens: {' '.join(query_tokens)}")

    # BM25 scoring - πολύ πιο έξυπνο από cosine similarity!
    scores = bm25.get_scores(query_tokens)

    # Παίρνουμε top indices
    top_indices = np.argsort(scores)[::-1]

    # Φιλτράρισμα duplicates (και κειμένων που επαναλαμβάνονται)
    seen_speech_ids = set()
    seen_texts = set()  # Για να αποφύγουμε πανομοιότυπα κείμενα
    results = []

    for idx in top_indices:
        if len(results) >= top_k:
            break

        speech_id = speech_ids[idx]
        score = scores[idx]

        # Skip αν score πολύ χαμηλό (irrelevant)
        if score < 0.01:
            continue

        # Skip duplicates
        if speech_id in seen_speech_ids:
            continue

        seen_speech_ids.add(speech_id)

        # Παίρνουμε το κείμενο
        speech_text = get_speech_text(speech_id)

        # Skip αν το κείμενο το έχουμε ξαναδεί (πανομοιότυπες ομιλίες)
        text_hash = hash(speech_text)
        if text_hash in seen_texts:
            continue

        seen_texts.add(text_hash)

        results.append({
            'speech_id': speech_id,
            'score': float(score),
            'member_name': metadata[idx]['member_name'],
            'party_name': metadata[idx]['party_name'],
            'sitting_date': metadata[idx]['sitting_date'],
            'speech_text': speech_text[:500] + '...' if len(speech_text) > 500 else speech_text
        })

    return results


from collections import Counter

def get_speech_text_and_meta(speech_id):
    """
    Ανάκτηση του πλήρους κειμένου και των metadata μιας ομιλίας.
    """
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

def get_speeches_by_filter(speaker=None, year_from=None, year_to=None):
    """
    Ανάκτηση ομιλιών με βάση φίλτρα (ομιλητής, χρονικό εύρος).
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
        query += " AND m.member_name LIKE ?"
        params.append(f"%{speaker}%")
    if year_from:
        query += " AND substr(sit.sitting_date, 1, 4) >= ?"
        params.append(year_from)
    if year_to:
        query += " AND substr(sit.sitting_date, 1, 4) <= ?"
        params.append(year_to)
        
    query += " ORDER BY sit.sitting_date DESC"
        
    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

def extract_keywords(text, top_n=10):
    """
    Εξαγωγή keywords με βάση το TF, επιστρέφοντας ΟΛΕΣ τις αρχικές λέξεις.
    Χρησιμοποιεί stemming για ομαδοποίηση και επιστρέφει όλες τις λέξεις που
    αντιστοιχούν στο ίδιο stem (π.χ. "είναι, είστε, είσαστε").
    Επιστρέφει μια λίστα από [words, count] ζεύγη.
    """
    # Καθαρισμός κειμένου
    text_lower = text.lower()
    text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
    tokens = text_clean.split()

    # Φιλτράρισμα stopwords και μικρών λέξεων
    filtered_tokens = [
        token for token in tokens
        if token not in GREEK_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    if not filtered_tokens:
        return []

    # Ομαδοποίηση με βάση stems και καταμέτρηση
    stem_to_words = {}  # stem -> {word: count}
    stem_counts = Counter()  # stem -> total_count

    for word in filtered_tokens:
        stem = stemmer.stemWord(word)
        if len(stem) >= 3:  # Μόνο stems με τουλάχιστον 3 χαρακτήρες
            stem_counts[stem] += 1
            if stem not in stem_to_words:
                stem_to_words[stem] = Counter()
            stem_to_words[stem][word] += 1

    # Για κάθε stem, δείχνουμε το stem με τις 3 πιο συχνές λέξεις σε παρένθεση
    keywords = []
    for stem, total_count in stem_counts.most_common(top_n):
        # Βρίσκουμε τις 3 πιο συχνές λέξεις για αυτό το stem
        top_3_words = [word for word, _ in stem_to_words[stem].most_common(3)]
        # Δημιουργούμε το format: "stem (word1, word2, word3)"
        examples = ", ".join(top_3_words)
        keyword_text = f"{stem} ({examples})"
        keywords.append([keyword_text, total_count])

    return keywords

def get_all_members():
    """Επιστρέφει λίστα με όλα τα ονόματα των βουλευτών."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT member_name FROM members ORDER BY member_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]

def get_speeches_by_member(member_name, year_from=None, year_to=None):
    """
    Ανάκτηση όλων των ομιλιών ενός βουλευτή, με προαιρετικό φίλτρο ημερομηνίας.
    """
    return get_speeches_by_filter(speaker=member_name, year_from=year_from, year_to=year_to)

def get_all_parties():
    """Επιστρέφει λίστα με όλα τα ονόματα των κομμάτων."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT party_name FROM parties ORDER BY party_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]

def get_speeches_by_party(party_name, year_from=None, year_to=None):
    """
    Ανάκτηση ομιλιών με βάση το κόμμα και προαιρετικά το χρονικό εύρος.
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
        WHERE p.party_name = ?
    """
    params = [party_name]
    
    if year_from:
        query += " AND substr(sit.sitting_date, 1, 4) >= ?"
        params.append(year_from)
    if year_to:
        query += " AND substr(sit.sitting_date, 1, 4) <= ?"
        params.append(year_to)
        
    query += " ORDER BY sit.sitting_date DESC"
        
    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

# Παράδειγμα αναζήτησης
if __name__ == "__main__":
    query = "οικονομία και ανάπτυξη"
    results = search(query, top_k=10)

    print(f"📊 Αποτελέσματα για: '{query}'\n")
    for i, res in enumerate(results, start=1):
        print(f"{i}. Speech ID: {res['speech_id']} (Score: {res['score']:.4f})")
        print(f"   Βουλευτής: {res['member_name']}")
        print(f"   Κόμμα: {res['party_name']}")
        print(f"   Ημερομηνία: {res['sitting_date']}")
        print(f"   Κείμενο: {res['speech_text']}\n")
