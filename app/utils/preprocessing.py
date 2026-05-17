"""
Text preprocessing utilities.
"""
import re
import unicodedata
from collections import Counter

# Import from root-level stop_words module
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from stop_words import GREEK_STOPWORDS

try:
    import Stemmer
    stemmer = Stemmer.Stemmer('greek')
    STEMMER_AVAILABLE = True
except ImportError:
    STEMMER_AVAILABLE = False
    print("⚠️  PyStemmer δεν είναι διαθέσιμο.")


def remove_accents(text):
    """Αφαιρεί τόνους από ελληνικό κείμενο."""
    if not text:
        return text
    nfd = unicodedata.normalize('NFD', text)
    without_accents = ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')
    return unicodedata.normalize('NFC', without_accents)


# Επιπλέον κοινοβουλευτικές λέξεις που εμφανίζονται πολύ συχνά
PARLIAMENTARY_STOPWORDS = {
    'κυριε', 'κυρια', 'κυριοι', 'κυριες', 'προεδρε', 'προεδρος',
    'ευχαριστω', 'ευχαριστουμε', 'παρακαλω', 'παρακαλουμε',
    'βουλευτης', 'βουλευτες', 'υπουργε', 'υπουργος',
    'συναδελφε', 'συναδελφοι', 'συναδελφος',
    'λεω', 'λεει', 'λεμε', 'λενε', 'λεγω', 'ειπα', 'ειπε',
    'θελω', 'θελει', 'θελουμε', 'θελουν',
    'κανω', 'κανει', 'κανουμε', 'κανουν', 'εκανε', 'εκανα',
    'πρεπει', 'μπορει', 'μπορω', 'μπορουμε', 'μπορουν',
    'ξερω', 'ξερει', 'ξερουμε', 'ξερουν',
    'εχω', 'εχει', 'εχουμε', 'εχουν', 'ειχα', 'ειχε',
    'ημουν', 'ηταν', 'ειμαι', 'ειναι', 'ειμαστε',
    'γινεται', 'γινει', 'εγινε', 'γινουν',
    'πρωτον', 'δευτερον', 'τριτον', 'τεταρτον',
}

# Συνδυασμός όλων των stop words (χωρίς τόνους για matching)
ALL_STOPWORDS = GREEK_STOPWORDS | PARLIAMENTARY_STOPWORDS


def preprocess_text(text):
    """Preprocessing με Greek lemmatization (batch processing)."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()

    # Αφαιρούμε τόνους πριν τον έλεγχο stop words
    filtered_tokens = [
        token for token in tokens
        if remove_accents(token) not in ALL_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    if STEMMER_AVAILABLE and filtered_tokens:
        lemmatized_tokens = stemmer.stemWords(filtered_tokens)
        lemmatized_tokens = [
            token for token in lemmatized_tokens
            if len(token) >= 3
        ]
        return lemmatized_tokens
    else:
        return filtered_tokens


def extract_keywords(text, top_n=10):
    """
    Εξαγωγή keywords με βάση το TF.
    Επιστρέφει: [[stem, [all_words_sorted_by_frequency], count], ...]
    """
    text_lower = text.lower()
    text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
    tokens = text_clean.split()

    # Αφαιρούμε τόνους πριν τον έλεγχο stop words
    filtered_tokens = [
        token for token in tokens
        if remove_accents(token) not in ALL_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    if not filtered_tokens:
        return []

    if STEMMER_AVAILABLE:
        stem_to_words = {}
        stem_counts = Counter()

        for word in filtered_tokens:
            stem = stemmer.stemWord(word)
            if len(stem) >= 3:
                stem_counts[stem] += 1
                if stem not in stem_to_words:
                    stem_to_words[stem] = Counter()
                stem_to_words[stem][word] += 1

        keywords = []
        for stem, total_count in stem_counts.most_common(top_n):
            word_counts = stem_to_words[stem].most_common()
            all_words = [word for word, count in sorted(word_counts, key=lambda x: (-x[1], x[0]))]
            keywords.append([stem, all_words, total_count])

        return keywords
    else:
        word_counts = Counter(filtered_tokens)
        return [[word, [word], count] for word, count in word_counts.most_common(top_n)]


def extract_keywords_from_texts(texts, top_n=10, batch_size=1000):
    """
    Εξαγωγή keywords από λίστα κειμένων με batch processing για αποφυγή MemoryError.
    Επεξεργάζεται τα κείμενα σε batches και συνδυάζει τα αποτελέσματα.

    Args:
        texts: Λίστα από κείμενα (strings)
        top_n: Πόσα top keywords να επιστρέψει
        batch_size: Πόσα κείμενα να επεξεργάζεται κάθε φορά

    Returns:
        [[stem, [all_words_sorted_by_frequency], count], ...]
    """
    if not texts:
        return []

    # Συγκεντρωτικοί counters για όλα τα batches
    total_stem_counts = Counter()
    total_stem_to_words = {}

    # Επεξεργασία σε batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"[DEBUG] Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1} ({len(batch)} texts)")

        # Ενώνουμε το batch σε ένα κείμενο
        batch_text = " ".join(batch)

        # Preprocessing
        text_lower = batch_text.lower()
        text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
        tokens = text_clean.split()

        # Αφαιρούμε τόνους πριν τον έλεγχο stop words
        filtered_tokens = [
            token for token in tokens
            if remove_accents(token) not in ALL_STOPWORDS
            and len(token) > 2
            and not token.isdigit()
        ]

        if not filtered_tokens:
            continue

        # Stemming και counting για αυτό το batch
        if STEMMER_AVAILABLE:
            for word in filtered_tokens:
                stem = stemmer.stemWord(word)
                if len(stem) >= 3:
                    total_stem_counts[stem] += 1
                    if stem not in total_stem_to_words:
                        total_stem_to_words[stem] = Counter()
                    total_stem_to_words[stem][word] += 1
        else:
            for word in filtered_tokens:
                total_stem_counts[word] += 1
                if word not in total_stem_to_words:
                    total_stem_to_words[word] = Counter()
                total_stem_to_words[word][word] += 1

        # Καθαρισμός του batch για να απελευθερωθεί μνήμη
        del batch_text
        del tokens
        del filtered_tokens

    # Δημιουργία τελικής λίστας keywords
    keywords = []
    for stem, total_count in total_stem_counts.most_common(top_n):
        word_counts = total_stem_to_words[stem].most_common()
        all_words = [word for word, count in sorted(word_counts, key=lambda x: (-x[1], x[0]))]
        keywords.append([stem, all_words, total_count])

    print(f"[DEBUG] Extracted {len(keywords)} keywords from {len(texts)} texts")
    return keywords


def text_contains_stem(text, stem_query):
    """Ελέγχει αν το κείμενο περιέχει λέξεις με το συγκεκριμένο stem."""
    if not STEMMER_AVAILABLE or not text or not stem_query:
        return stem_query.lower() in text.lower()

    text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = text_clean.split()

    for token in tokens:
        if len(token) > 2:
            token_stem = stemmer.stemWord(token)
            if token_stem == stem_query:
                return True

    return False


def calculate_relevance_score(text, query_stems, avg_doc_len=500):
    """
    FAST relevance score με BM25-style normalization.

    Χρησιμοποιεί word-prefix matching: η λέξη πρέπει να ΞΕΚΙΝΑΕΙ με το stem.
    Έτσι "λογ" ταιριάζει με "λόγος" αλλά ΟΧΙ με "διάλογος".

    Args:
        text: Το κείμενο
        query_stems: Set με τα stems του query
        avg_doc_len: Μέσο μήκος εγγράφων (default 500 tokens)

    Returns:
        tuple: (score, stems_matched, density)
    """
    if not text or not query_stems:
        return (0, 0, 0.0)

    # BM25 parameters
    k1 = 1.2
    b = 0.75

    # Tokenize - αφαίρεση σημείων στίξης και split
    text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = text_clean.split()
    doc_len = len(tokens)

    if doc_len == 0:
        return (0, 0, 0.0)

    # Normalize stems (χωρίς τόνους)
    normalized_stems = {remove_accents(s) for s in query_stems}

    # Word-prefix matching: μετράμε λέξεις που ΞΕΚΙΝΟΥΝ με το stem
    stem_counts = {}
    for token in tokens:
        token_normalized = remove_accents(token)
        for stem in normalized_stems:
            if token_normalized.startswith(stem):
                stem_counts[stem] = stem_counts.get(stem, 0) + 1
                break  # Μια λέξη μετράει μόνο για ένα stem

    stems_matched = len(stem_counts)

    if stems_matched == 0:
        return (0, 0, 0.0)

    # Length normalization (BM25-style)
    length_norm = 1 - b + b * (doc_len / avg_doc_len)

    # Term scores με TF saturation
    term_scores = 0.0
    for stem, tf in stem_counts.items():
        tf_saturated = tf / (tf + k1)
        term_scores += tf_saturated / length_norm

    # Query coverage bonus
    query_coverage = stems_matched / len(query_stems)
    score = (query_coverage ** 2) * 100 + term_scores

    density = stems_matched / doc_len if doc_len > 0 else 0.0

    return (score, stems_matched, density)
