from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
import pandas as pd
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
stopwords_path = os.path.join(project_root, 'greek_stopwords.txt')
vocab_output_path = os.path.join(project_root, 'vocabulary.csv')

# --- 1. Φόρτωση Stopwords από Αρχείο ---
def load_stopwords(filename=stopwords_path):
    """Φορτώνει stopwords από αρχείο"""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            stopwords = [line.strip() for line in f if line.strip()]
        print(f"✓ Φορτώθηκαν {len(stopwords)} stopwords")
        return stopwords
    except FileNotFoundError:
        print(f"⚠ Αρχείο {filename} δεν βρέθηκε. Χρήση βασικών stopwords.")
        return ['ο', 'η', 'το', 'και', 'να', 'σε', 'του', 'της', 'των', 'με', 'για']

# --- 2. Σύνδεση με τη Βάση ---
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("""
SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
FROM speeches s
JOIN members m ON s.member_id = m.member_id
JOIN parties p ON s.party_id = p.party_id
JOIN sittings sit ON s.sitting_id = sit.sitting_id
""")

rows = cursor.fetchall()
conn.close()

print(f"✓ Φορτώθηκαν {len(rows):,} ομιλίες")

# --- 3. Προεπεξεργασία Δεδομένων ---
speech_ids = [row[0] for row in rows]
documents = [row[1] for row in rows]
metadata = [
    {
        'member_name': row[2], 
        'party_name': row[3], 
        'sitting_date': row[4]
    }
    for row in rows
]

# --- 4. Δημιουργία TF-IDF Vectorizer ---
greek_stopwords = load_stopwords()

vectorizer = TfidfVectorizer(
    max_features=100000,
    stop_words=greek_stopwords,
    min_df=2,              # Αγνόησε λέξεις που εμφανίζονται σε < 2 documents
    max_df=0.8,            # Αγνόησε λέξεις που εμφανίζονται σε > 80% των documents
    ngram_range=(1, 2),    # Unigrams + Bigrams (προαιρετικό)
    sublinear_tf=True      # Χρήση log scaling για TF
)

print("\n🔄 Δημιουργία TF-IDF matrix...")
tfidf_matrix = vectorizer.fit_transform(documents)
print(f"✓ TF-IDF matrix shape: {tfidf_matrix.shape}")
print(f"✓ Vocabulary size: {len(vectorizer.vocabulary_):,} λέξεις")

# --- 5. Αποθήκευση του Vocabulary (προαιρετικό) ---
vocab_df = pd.DataFrame({
    'term': vectorizer.get_feature_names_out(),
    'index': range(len(vectorizer.vocabulary_))
})
vocab_df.to_csv(vocab_output_path, index=False, encoding='utf-8-sig')
print(f"✓ Αποθηκεύτηκε το vocabulary στο '{vocab_output_path}'")

# --- 6. Συνάρτηση Αναζήτησης ---
def search(query, top_k=5, min_score=0.0):
    """
    Αναζήτηση ομιλιών με βάση το query
    
    Args:
        query: Το κείμενο αναζήτησης
        top_k: Αριθμός αποτελεσμάτων
        min_score: Ελάχιστο score για να εμφανιστεί αποτέλεσμα
    """
    # Μετατροπή query σε vector
    query_vec = vectorizer.transform([query])
    
    # Υπολογισμός cosine similarity
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # Ταξινόμηση και φιλτράρισμα
    top_indices = similarity_scores.argsort()[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        score = similarity_scores[idx]
        
        # Φιλτράρισμα με min_score
        if score < min_score:
            continue
            
        results.append({
            'speech_id': speech_ids[idx],
            'score': score,
            'member_name': metadata[idx]['member_name'],
            'party_name': metadata[idx]['party_name'],
            'sitting_date': metadata[idx]['sitting_date'],
            'speech_preview': documents[idx][:300]
        })
    
    return results

# --- 7. Παράδειγμα Αναζήτησης ---
query = "οικονομία και ανάπτυξη"
results = search(query, top_k=5, min_score=0.01)

print(f"\n{'='*80}")
print(f"Αποτελέσματα για: '{query}'")
print(f"{'='*80}")

if not results:
    print(" Δεν βρέθηκαν σχετικά αποτελέσματα")
else:
    for i, res in enumerate(results, start=1):
        print(f"\n{i}. Speech ID: {res['speech_id']} (Score: {res['score']:.4f})")
        print(f"   Βουλευτής: {res['member_name']}")
        print(f"   Κόμμα: {res['party_name']}")
        print(f"   Ημερομηνία: {res['sitting_date']}")
        print(f"   Απόσπασμα: {res['speech_preview']}...")

# --- 8. Ανάλυση Λέξεων του Query ---
def analyze_query(query):
    """Δείχνει ποιες λέξεις του query βρέθηκαν στο vocabulary"""
    query_vec = vectorizer.transform([query])
    feature_names = vectorizer.get_feature_names_out()
    
    # Βρες τις λέξεις με non-zero weights
    nonzero_indices = query_vec.nonzero()[1]
    
    print(f"\n--- Ανάλυση Query: '{query}' ---")
    if len(nonzero_indices) == 0:
        print("⚠ Καμία λέξη του query δεν βρέθηκε στο vocabulary!")
    else:
        for idx in nonzero_indices:
            term = feature_names[idx]
            weight = query_vec[0, idx]
            print(f"  - '{term}': {weight:.4f}")

analyze_query(query)
