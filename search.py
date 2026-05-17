"""
Database-based search utilities + optional BM25 loading
Προσπαθεί να φορτώσει BM25 index στη μνήμη, αλλά αν δεν υπάρχει αρκετή μνήμη,
χρησιμοποιεί μόνο database-based λειτουργίες.
"""
import os
import sqlite3
import re
import sys
if sys.stdout.encoding != 'UTF-8':
    sys.stdout.reconfigure(encoding='utf-8')
from collections import Counter
import pickle
import unicodedata
from markupsafe import Markup

# --- Path setup ---
project_root = os.path.dirname(os.path.abspath(__file__))
index_dir = os.path.join(project_root, 'search_index')
db_path = os.path.join(project_root, 'speeches.db')

# --- Import from utils ---
from stop_words import GREEK_STOPWORDS
try:
    import Stemmer
    stemmer = Stemmer.Stemmer('greek')
    STEMMER_AVAILABLE = True
except ImportError:
    STEMMER_AVAILABLE = False
    print("⚠️  PyStemmer δεν είναι διαθέσιμο. Η εξαγωγή keywords θα είναι απλοποιημένη.")

# --- BM25 index variables (NOT auto-loaded to save memory) ---
# Για να χρησιμοποιήσεις BM25, πρέπει να καλέσεις την load_bm25_index() manually
bm25 = None
metadata = None
speech_ids = None
BM25_AVAILABLE = False

# ΣΗΜΕΙΩΣΗ: Η αυτόματη φόρτωση του BM25 είναι ΑΠΕΝΕΡΓΟΠΟΙΗΜΕΝΗ
# γιατί καταναλώνει πάρα πολλή μνήμη και κρασάρει την εφαρμογή.
# Η εφαρμογή τώρα χρησιμοποιεί database-only mode (πιο αργό αλλά σταθερό).
#
# Αν θέλεις να ενεργοποιήσεις BM25, uncomment το παρακάτω:
#
# if os.path.exists(index_dir):
#     try:
#         print("--- ⚙️  Προσπάθεια φόρτωσης BM25 index... ---")
#         print(" [1/3] Φόρτωση BM25 index (bm25.pkl)...")
#         with open(os.path.join(index_dir, 'bm25.pkl'), 'rb') as f:
#             bm25 = pickle.load(f)
#         print(" [2/3] Φόρτωση IDs ομιλιών (speech_ids.pkl)...")
#         with open(os.path.join(index_dir, 'speech_ids.pkl'), 'rb') as f:
#             speech_ids = pickle.load(f)
#         print(" [3/3] Φόρτωση metadata ομιλιών (metadata.pkl)...")
#         with open(os.path.join(index_dir, 'metadata.pkl'), 'rb') as f:
#             metadata = pickle.load(f)
#         BM25_AVAILABLE = True
#         print(f"✅ BM25 index φορτώθηκε επιτυχώς! ({len(speech_ids):,} ομιλίες)\n")
#     except MemoryError:
#         print("⚠️  ΜΝΗΜΗ ΑΝΕΠΑΡΚΗΣ - Δεν μπορεί να φορτωθεί το BM25 index")
#         print("   Χρήση: database-only mode (βραδύτερη αναζήτηση)\n")
#         bm25 = None
#         metadata = None
#         speech_ids = None
#         BM25_AVAILABLE = False
#     except Exception as e:
#         print(f"⚠️  Σφάλμα κατά τη φόρτωση BM25: {e}")
#         print("   Χρήση: database-only mode\n")
#         bm25 = None
#         metadata = None
#         speech_ids = None
#         BM25_AVAILABLE = False
# else:
#     print("⚠️  Δεν βρέθηκε το search_index directory")
#     print("   Χρήση: database-only mode\n")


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

    # Φιλτράρισμα stopwords και μικρών λέξεων (PRE-stemming)
    filtered_tokens = [
        token for token in tokens
        if token not in GREEK_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    # Batch stemming αν διαθέσιμο
    if STEMMER_AVAILABLE and filtered_tokens:
        lemmatized_tokens = stemmer.stemWords(filtered_tokens)
        # ΚΡΙΣΙΜΟ: Φιλτράρισμα stemmed tokens για αφαίρεση πολύ μικρών stems (άρθρα, μόρια)
        # Stems όπως "τ", "κα", "π", "γ" είναι άχρηστα για keywords
        lemmatized_tokens = [
            token for token in lemmatized_tokens
            if len(token) >= 3  # Ελάχιστο 3 χαρακτήρες μετά το stemming
        ]
        return lemmatized_tokens
    else:
        return filtered_tokens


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


def get_metadata_by_speech_id(speech_id):
    """
    Ανάκτηση metadata για μια ομιλία από τη βάση δεδομένων.
    Επιστρέφει dict με member_name, party_name, sitting_date.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT m.member_name, p.party_name, sit.sitting_date
        FROM speeches s
        JOIN members m ON s.member_id = m.member_id
        JOIN parties p ON s.party_id = p.party_id
        JOIN sittings sit ON s.sitting_id = sit.sitting_id
        WHERE s.speech_id = ?
    """, (speech_id,))
    result = cursor.fetchone()
    conn.close()
    if result:
        return {
            'member_name': result['member_name'],
            'party_name': result['party_name'],
            'sitting_date': result['sitting_date']
        }
    return None


def search(query, top_k=10):
    """
    ΣΗΜΕΙΩΣΗ: Η BM25 αναζήτηση δεν είναι διαθέσιμη σε database-only mode.
    Χρησιμοποιήστε το search_engine.core.hybrid_searcher για advanced search.
    """
    print("⚠️  BM25 search δεν είναι διαθέσιμο σε database-only mode.")
    print("   Χρησιμοποιήστε: from search_engine.core.hybrid_searcher import get_hybrid_searcher")
    print("   Παράδειγμα: searcher = get_hybrid_searcher(); results = searcher.search(query)")
    return []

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

def get_speeches_by_filter(speaker=None, year_from=None, year_to=None, limit=None):
    """
    Ανάκτηση ομιλιών με βάση φίλτρα (ομιλητής, χρονικό εύρος).

    Args:
        speaker: Όνομα ομιλητή (substring matching)
        year_from: Έτος από
        year_to: Έτος έως
        limit: Μέγιστος αριθμός αποτελεσμάτων (None για όλα)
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
        # Case-insensitive matching για ελληνικά: χρησιμοποιούμε LOWER σε αμφότερα
        query += " AND LOWER(m.member_name) LIKE LOWER(?)"
        params.append(f"%{speaker}%")
    if year_from:
        # Υποστηρίζουμε και τα δύο formats: YYYY-MM-DD (έτος στην αρχή) και DD/MM/YYYY (έτος στο τέλος)
        # Χρησιμοποιούμε CASE για να ελέγξουμε ποιο format έχει η κάθε ημερομηνία
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))
    if year_to:
        # Υποστηρίζουμε και τα δύο formats: YYYY-MM-DD (έτος στην αρχή) και DD/MM/YYYY (έτος στο τέλος)
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    query += " ORDER BY sit.sitting_date DESC"

    if limit is not None:  # Προσοχή: αλλάξαμε από "if limit" σε "if limit is not None"
        query += " LIMIT ?"
        params.append(limit)

    print(f"[DEBUG get_speeches_by_filter] SQL: {query}")
    print(f"[DEBUG get_speeches_by_filter] Params: {params}")
    cursor.execute(query, params)
    results = cursor.fetchall()

    # Debug: δες ένα sample date format
    if not results and year_from:
        # Αν δεν βρήκε αποτελέσματα, ελέγξε το date format
        cursor.execute("SELECT sitting_date FROM sittings LIMIT 5")
        sample_dates = cursor.fetchall()
        print(f"[DEBUG] Sample sitting_date formats in DB: {[d[0] for d in sample_dates]}")

        # Δοκίμασε χωρίς year filter να δεις αν υπάρχουν speeches
        if speaker:
            test_query = "SELECT COUNT(*), MIN(sit.sitting_date), MAX(sit.sitting_date) FROM speeches s JOIN members m ON s.member_id = m.member_id JOIN sittings sit ON s.sitting_id = sit.sitting_id WHERE LOWER(m.member_name) LIKE LOWER(?)"
            cursor.execute(test_query, [f"%{speaker}%"])
            count_result = cursor.fetchone()
            print(f"[DEBUG] Total speeches for speaker (no year filter): {count_result[0]}, date range: {count_result[1]} to {count_result[2]}")

    conn.close()
    return [dict(row) for row in results]

def extract_keywords(text, top_n=10):
    """
    Εξαγωγή keywords με βάση το TF, επιστρέφοντας το stem και ΟΛΕΣ τις λέξεις.
    Επιστρέφει μια λίστα από [stem, [all_words_sorted_by_frequency], count] τριάδες.
    Οι λέξεις είναι ταξινομημένες από την πιο συχνή στην πιο σπάνια.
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
    if STEMMER_AVAILABLE:
        stem_to_words = {}  # stem -> {word: count}
        stem_counts = Counter()  # stem -> total_count

        for word in filtered_tokens:
            stem = stemmer.stemWord(word)
            if len(stem) >= 3:  # Μόνο stems με τουλάχιστον 3 χαρακτήρες
                stem_counts[stem] += 1
                if stem not in stem_to_words:
                    stem_to_words[stem] = Counter()
                stem_to_words[stem][word] += 1

        # Για κάθε stem, παίρνουμε ΟΛΕΣ τις λέξεις ταξινομημένες κατά συχνότητα
        keywords = []
        for stem, total_count in stem_counts.most_common(top_n):
            # Βρίσκουμε ΟΛΕΣ τις λέξεις για αυτό το stem, ταξινομημένες κατά συχνότητα
            # Για σταθερότητα: αν δύο λέξεις έχουν ίδια συχνότητα, ταξινομούμε αλφαβητικά
            word_counts = stem_to_words[stem].most_common()
            # Secondary sort: πρώτα κατά συχνότητα (φθίνουσα), μετά αλφαβητικά (αύξουσα)
            all_words = [word for word, count in sorted(word_counts, key=lambda x: (-x[1], x[0]))]
            keywords.append([stem, all_words, total_count])

        return keywords
    else:
        # Fallback χωρίς stemming - επιστρέφουμε τη λέξη μόνη της
        word_counts = Counter(filtered_tokens)
        return [[word, [word], count] for word, count in word_counts.most_common(top_n)]

def text_contains_stem(text, stem_query):
    """
    Ελέγχει αν το κείμενο περιέχει λέξεις με το συγκεκριμένο stem.

    Args:
        text: Το κείμενο προς έλεγχο
        stem_query: Το stem που ψάχνουμε

    Returns:
        True αν υπάρχει τουλάχιστον μία λέξη με αυτό το stem
    """
    if not STEMMER_AVAILABLE or not text or not stem_query:
        # Fallback σε substring matching
        return stem_query.lower() in text.lower()

    # Tokenize το κείμενο
    text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = text_clean.split()

    # Κάνουμε stem κάθε token και ελέγχουμε αν ταιριάζει
    for token in tokens:
        if len(token) > 2:
            token_stem = stemmer.stemWord(token)
            if token_stem == stem_query:
                return True

    return False

def highlight_text_with_stemming(text, query_words):
    """
    Επισημαίνει λέξεις στο κείμενο που έχουν το ίδιο stem με τις query_words.
    Χρησιμοποιεί stemming για να βρει παραλλαγές (π.χ. λέξεις με ς/σ).
    """
    if not query_words or not text:
        return text

    # Κάνουμε stem τις query words
    query_stems = set()
    for word in query_words:
        if word.strip():
            # Καθαρισμός και stemming της query word
            clean_word = re.sub(r'[^\w\s]', '', word.lower())
            if STEMMER_AVAILABLE and clean_word:
                stem = stemmer.stemWord(clean_word)
                if len(stem) >= 3:  # Μόνο stems με τουλάχιστον 3 χαρακτήρες
                    query_stems.add(stem)
            else:
                query_stems.add(clean_word)

    if not query_stems:
        return text

    # Tokenize το κείμενο και κρατάμε θέσεις
    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        # Κάνουμε stem τη λέξη από το κείμενο
        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        # Αν το stem ταιριάζει με κάποιο query stem, το επισημαίνουμε
        if word_stem in query_stems:
            highlighted_positions.append((match.start(), match.end(), word))

    # Κατασκευάζουμε το highlighted κείμενο από το τέλος προς την αρχή
    # για να μην χαλάσουμε τις θέσεις
    result = text
    for start, end, word in reversed(highlighted_positions):
        result = result[:start] + '<mark>' + result[start:end] + '</mark>' + result[end:]

    return Markup(result)

def remove_accents(text):
    """
    Αφαιρεί τόνους από ελληνικό κείμενο για accent-insensitive matching.
    """
    if not text:
        return text
    # Normalize σε NFD (decomposed form), αφαιρώ combining accents, και επιστρέφω σε NFC
    nfd = unicodedata.normalize('NFD', text)
    without_accents = ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')
    return unicodedata.normalize('NFC', without_accents)

def highlight_text_with_ranked_words(text, words_ranked):
    """
    Επισημαίνει λέξεις στο κείμενο με βάση ranked words (exact matching).
    - Words με rank 0-2 (top-3): κάθε μία με το δικό της χρώμα
    - Words με rank 3+ (υπόλοιπες): όλες με το ίδιο χρώμα

    Args:
        text: Το κείμενο προς highlighting
        words_ranked: String με format "word1:0,word2:1,word3:2,word4:3,..."

    Returns:
        Το κείμενο με HTML highlighting
    """
    if not words_ranked or not text:
        return text

    # Χρώματα για κάθε ομάδα - ΕΝΤΟΝΑ για να φαίνονται
    colors = [
        '#FFD700',  # Χρυσό για την 1η πιο συχνή λέξη
        '#FFA500',  # Πορτοκαλί για την 2η
        '#FF6347',  # Ντοματί για την 3η
        '#87CEEB'   # Γαλάζιο για τις υπόλοιπες
    ]

    # Parse το words_ranked string
    word_to_color = {}
    for pair in words_ranked.split(','):
        if ':' not in pair:
            continue
        word, rank_str = pair.split(':', 1)
        word = word.strip().lower()
        word_normalized = remove_accents(word)  # Αφαιρώ τόνους για matching
        try:
            rank = int(rank_str)
            # Words με rank 0-2 παίρνουν το δικό τους χρώμα, τα υπόλοιπα το 4ο
            color_index = rank if rank < 3 else 3
            word_to_color[word_normalized] = colors[color_index]
        except ValueError:
            continue

    if not word_to_color:
        return text

    # Tokenize το κείμενο και κρατάμε θέσεις
    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()
        word_normalized = remove_accents(word_lower)  # Αφαιρώ τόνους για matching

        # Accent-insensitive matching
        if word_normalized in word_to_color:
            color = word_to_color[word_normalized]
            highlighted_positions.append((match.start(), match.end(), word, color))

    # Κατασκευάζουμε το highlighted κείμενο από το τέλος προς την αρχή
    result = text
    for start, end, word, color in reversed(highlighted_positions):
        # Χρησιμοποιούμε !important για να υπερισχύσει των default styles
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    return Markup(result)

def highlight_text_with_ranked_stems(text, stems_ranked):
    """
    Επισημαίνει λέξεις στο κείμενο με βάση ranked stems.
    - Stems με rank 0-2 (top-3): κάθε ένα με το δικό του χρώμα
    - Stems με rank 3+ (υπόλοιπα): όλα με το ίδιο χρώμα

    Args:
        text: Το κείμενο προς highlighting
        stems_ranked: String με format "stem1:0,stem2:1,stem3:2,stem4:3,..."

    Returns:
        Το κείμενο με HTML highlighting
    """
    # Debug logging - comment out for production
    # print(f"[DEBUG highlight_text_with_ranked_stems] Called with stems_ranked: '{stems_ranked}'")
    # print(f"[DEBUG highlight_text_with_ranked_stems] Text length: {len(text) if text else 0}")

    if not stems_ranked or not text:
        # print(f"[DEBUG highlight_text_with_ranked_stems] Returning early - stems_ranked={stems_ranked}, text_len={len(text) if text else 0}")
        return text

    # Χρώματα για κάθε ομάδα - ΕΝΤΟΝΑ για να φαίνονται
    colors = [
        '#FFD700',  # Χρυσό για το 1ο πιο συχνό stem
        '#FFA500',  # Πορτοκαλί για το 2ο
        '#FF6347',  # Ντοματί για το 3ο
        '#87CEEB'   # Γαλάζιο για τα υπόλοιπα stems
    ]

    # Parse το stems_ranked string
    stem_to_color = {}
    for pair in stems_ranked.split(','):
        if ':' not in pair:
            continue
        stem, rank_str = pair.split(':', 1)
        stem = stem.strip()
        try:
            rank = int(rank_str)
            # Stems με rank 0-2 παίρνουν το δικό τους χρώμα, τα υπόλοιπα το 4ο
            color_index = rank if rank < 3 else 3
            stem_to_color[stem] = colors[color_index]
            # print(f"[DEBUG] Mapped stem '{stem}' (rank {rank}) -> color {colors[color_index]}")
        except ValueError:
            # print(f"[DEBUG] Failed to parse pair: '{pair}'")
            continue

    # print(f"[DEBUG] Total stems mapped: {len(stem_to_color)}")
    # print(f"[DEBUG] stem_to_color: {stem_to_color}")

    if not stem_to_color:
        # print(f"[DEBUG] No stems to highlight, returning original text")
        return text

    # Tokenize το κείμενο και κρατάμε θέσεις
    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        # Κάνουμε stem τη λέξη από το κείμενο
        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        # Αν το stem ταιριάζει, το επισημαίνουμε με το αντίστοιχο χρώμα
        if word_stem in stem_to_color:
            color = stem_to_color[word_stem]
            highlighted_positions.append((match.start(), match.end(), word, color))

    # print(f"[DEBUG] Found {len(highlighted_positions)} positions to highlight")
    # if highlighted_positions:
    #     print(f"[DEBUG] Sample highlights: {highlighted_positions[:3]}")

    # Κατασκευάζουμε το highlighted κείμενο από το τέλος προς την αρχή
    result = text
    for start, end, word, color in reversed(highlighted_positions):
        # Χρησιμοποιούμε !important για να υπερισχύσει των default styles
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    # print(f"[DEBUG] Highlighting complete. Result has {result.count('<mark>')} <mark> tags")
    return Markup(result)

def highlight_text_with_colors(text, words_list):
    """
    Επισημαίνει λέξεις στο κείμενο με 4 διαφορετικά χρώματα.
    - Οι 3 πρώτες λέξεις (πιο συχνές): κάθε μία με το δικό της χρώμα
    - Όλες οι υπόλοιπες: με ένα 4ο χρώμα

    Args:
        text: Το κείμενο προς highlighting
        words_list: Λίστα λέξεων ταξινομημένη κατά συχνότητα

    Returns:
        Το κείμενο με HTML highlighting
    """
    if not words_list or not text:
        return text

    # Χρώματα για κάθε ομάδα - ΕΝΤΟΝΑ για να φαίνονται
    colors = [
        '#FFD700',  # Χρυσό για την 1η πιο συχνή
        '#FFA500',  # Πορτοκαλί για την 2η
        '#FF6347',  # Ντοματί για την 3η
        '#87CEEB'   # Γαλάζιο για τις υπόλοιπες
    ]

    print(f"[DEBUG highlight_text_with_colors] words_list: {words_list[:5]}")  # Debug

    # Κάνουμε stem για ΟΛΕΣ τις λέξεις της λίστας και κρατάμε το mapping stem -> χρώμα
    stem_to_color = {}
    stem_to_words = {}  # Για debug

    if STEMMER_AVAILABLE:
        for i, word in enumerate(words_list):
            clean_word = word.strip().lower()
            if not clean_word:
                continue

            stem = stemmer.stemWord(clean_word)
            if len(stem) >= 3:
                # Κρατάμε το πρώτο (πιο συχνό) χρώμα για κάθε stem
                if stem not in stem_to_color:
                    color_index = min(i, 3)  # 0, 1, 2, ή 3+
                    if i < 3:
                        stem_to_color[stem] = colors[i]
                    else:
                        stem_to_color[stem] = colors[3]
                    stem_to_words[stem] = [clean_word]
                else:
                    stem_to_words[stem].append(clean_word)
    else:
        # Fallback χωρίς stemming
        for i, word in enumerate(words_list):
            clean_word = word.strip().lower()
            if clean_word:
                color_index = min(i, 3)
                stem_to_color[clean_word] = colors[color_index if i < 3 else 3]

    print(f"[DEBUG] stem_to_color keys: {list(stem_to_color.keys())[:10]}")  # Debug
    print(f"[DEBUG] stem_to_words sample: {dict(list(stem_to_words.items())[:3])}")  # Debug

    if not stem_to_color:
        return text

    # Tokenize το κείμενο και κρατάμε θέσεις
    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        # Κάνουμε stem τη λέξη από το κείμενο
        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        # Αν το stem ταιριάζει, το επισημαίνουμε με το αντίστοιχο χρώμα
        if word_stem in stem_to_color:
            color = stem_to_color[word_stem]
            highlighted_positions.append((match.start(), match.end(), word, color))

    print(f"[DEBUG] Found {len(highlighted_positions)} positions to highlight")  # Debug

    # Κατασκευάζουμε το highlighted κείμενο από το τέλος προς την αρχή
    result = text
    for start, end, word, color in reversed(highlighted_positions):
        # Χρησιμοποιούμε !important για να υπερισχύσει των default styles
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    print(f"[DEBUG] Sample highlights: {highlighted_positions[:3]}")  # Debug

    return Markup(result)

def get_all_members():
    """Επιστρέφει λίστα με όλα τα ονόματα των βουλευτών."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT member_name FROM members ORDER BY member_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]

def get_speeches_by_member(member_name, year_from=None, year_to=None, limit=None):
    """
    Ανάκτηση όλων των ομιλιών ενός βουλευτή, με προαιρετικό φίλτρο ημερομηνίας.
    """
    return get_speeches_by_filter(speaker=member_name, year_from=year_from, year_to=year_to, limit=limit)

def get_all_parties():
    """Επιστρέφει λίστα με όλα τα ονόματα των κομμάτων."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT party_name FROM parties ORDER BY party_name")
    results = cursor.fetchall()
    conn.close()
    return [row[0] for row in results]

def get_speeches_by_party(party_name, year_from=None, year_to=None, limit=None):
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
        WHERE LOWER(p.party_name) = LOWER(?)
    """
    params = [party_name]

    if year_from:
        # Υποστηρίζουμε και τα δύο formats: YYYY-MM-DD και DD/MM/YYYY
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END >= ?
        )"""
        params.append(str(year_from))
    if year_to:
        # Υποστηρίζουμε και τα δύο formats: YYYY-MM-DD και DD/MM/YYYY
        query += """ AND (
            CASE
                WHEN sit.sitting_date LIKE '____-__-__' THEN substr(sit.sitting_date, 1, 4)
                WHEN sit.sitting_date LIKE '__/__/____' THEN substr(sit.sitting_date, 7, 4)
                ELSE substr(sit.sitting_date, 1, 4)
            END <= ?
        )"""
        params.append(str(year_to))

    query += " ORDER BY sit.sitting_date DESC"

    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

def get_top_similarities(k=10):
    """
    Επιστρέφει top-k πιο όμοια ζεύγη βουλευτών.

    Returns:
        List of dicts με: member1_name, member2_name, similarity_score, rank
    """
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
    """
    Επιστρέφει στατιστικά για τις ομοιότητες βουλευτών.

    Returns:
        Dict με: total_pairs, min_score, max_score, avg_score, distribution
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Βασικά στατιστικά
    cursor.execute("SELECT COUNT(*) FROM member_similarities")
    total = cursor.fetchone()[0]

    cursor.execute("""
    SELECT MIN(similarity_score), MAX(similarity_score), AVG(similarity_score)
    FROM member_similarities
    """)
    min_s, max_s, avg_s = cursor.fetchone()

    # Κατανομή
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

def get_top_clusters(n=10):
    """
    Επιστρέφει top-N μεγαλύτερα clusters.

    Returns:
        List of dicts με: cluster_id, size, top_keywords, avg_distance
    """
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
    return [dict(row) for row in results]

def get_cluster_stats():
    """
    Επιστρέφει στατιστικά για clustering.

    Returns:
        Dict με: total_speeches, total_clusters, min_size, max_size, avg_size
    """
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

def get_lsi_topics(n=10):
    """
    Επιστρέφει top-N θεματικές περιοχές (LSI topics).

    Returns:
        List of dicts με: topic_id, top_keywords, explained_variance
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT topic_id, top_keywords, explained_variance
    FROM lsi_topics
    ORDER BY topic_id
    LIMIT ?
    """, (n,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

def get_top_inconsistencies(k=10):
    """
    Επιστρέφει top-k πιο ασυνεπείς βουλευτές.

    Returns:
        List of dicts με: member_name, inconsistency_score, lsi_variance,
                         cluster_diversity, keyword_variability, num_speeches, num_clusters
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT member_name, inconsistency_score, lsi_variance, cluster_diversity,
           keyword_variability, num_speeches, num_clusters
    FROM politician_inconsistency
    ORDER BY inconsistency_score DESC
    LIMIT ?
    """, (k,))

    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

def get_inconsistency_stats():
    """
    Επιστρέφει στατιστικά για την ασυνέπεια βουλευτών.

    Returns:
        Dict με: total_politicians, min_score, max_score, avg_score
    """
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

# Παράδειγμα χρήσης
if __name__ == "__main__":
    print("=" * 60)
    print("DATABASE UTILITIES - Δοκιμή λειτουργιών")
    print("=" * 60)

    # Δοκιμή ανάκτησης όλων των βουλευτών
    print("\n1. Ανάκτηση λίστας βουλευτών...")
    members = get_all_members()
    print(f"   ✓ Βρέθηκαν {len(members)} βουλευτές")

    # Δοκιμή ανάκτησης όλων των κομμάτων
    print("\n2. Ανάκτηση λίστας κομμάτων...")
    parties = get_all_parties()
    print(f"   ✓ Βρέθηκαν {len(parties)} κόμματα")

    # Δοκιμή εξαγωγής keywords
    print("\n3. Εξαγωγή keywords από δείγμα κειμένου...")
    sample_text = "η οικονομία και η ανάπτυξη της χώρας είναι σημαντικές για το μέλλον"
    keywords = extract_keywords(sample_text, top_n=5)
    print(f"   ✓ Top keywords: {keywords}")

    print("\n" + "=" * 60)
    print("Για advanced search, χρησιμοποιήστε:")
    print("  from search_engine.core.hybrid_searcher import get_hybrid_searcher")
    print("=" * 60)
