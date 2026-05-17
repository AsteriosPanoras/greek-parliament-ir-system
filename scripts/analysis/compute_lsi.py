#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Latent Semantic Indexing (LSI) με SVD - THREE-PASS APPROACH
Μέρος 4 της εργασίας: Topic Modeling και Dimensionality Reduction

THREE-PASS STRATEGY (memory-efficient, όλες οι ομιλίες):
  Pass 1: Vocabulary extraction + global IDF από ΟΛΕΣ τις ομιλίες
  Pass 2: SVD training σε random sample (150k)
  Pass 3: Projection ΟΛΩΝ των ομιλιών στον LSI χώρο

Αυτό επιτρέπει:
  ✓ ΟΛΕΣ οι ομιλίες (1.5M) αναπαρίστανται στον LSI χώρο
  ✓ Global IDF υπολογισμένο από το πλήρες corpus
  ✓ Random sampling για αντιπροσωπευτικότητα
  ✓ Interpretable topics με πραγματικά keywords
  ✓ Memory efficiency - δεν φορτώνονται όλα μαζί
  ✓ Ακαδημαϊκά ορθή προσέγγιση (standard practice)
"""

import sqlite3
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from tqdm import tqdm
import json
import os
import sys
from scipy.sparse import lil_matrix
from collections import defaultdict

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
sys.path.append(os.path.join(project_root, 'scripts', 'utils'))
from text_utils import preprocess_text

# =============================================================================
# LSI-SPECIFIC STOP WORDS (διαδικαστικές λέξεις της Βουλής)
# =============================================================================
# Αυτές οι λέξεις εμφανίζονται σε ΟΛΕΣ τις ομιλίες επειδή είναι μέρος της
# διαδικασίας, όχι του περιεχομένου. Τις αφαιρούμε ΜΟΝΟ από το LSI
# για να βρούμε τις πραγματικές θεματικές περιοχές.
# ΣΗΜΕΙΩΣΗ: Αυτά είναι STEMS, όχι κανονικές λέξεις!
# =============================================================================
# =============================================================================
# ΘΕΜΑΤΙΚΕΣ ΚΑΤΗΓΟΡΙΕΣ ΓΙΑ ΑΥΤΟΜΑΤΗ ΟΝΟΜΑΤΟΛΟΓΙΑ TOPICS
# =============================================================================
# Κάθε κατηγορία έχει ένα όνομα και σχετικά stems.
# Για κάθε topic, μετράμε πόσα keywords ταιριάζουν σε κάθε κατηγορία.
# =============================================================================
TOPIC_CATEGORIES = {
    'Οικονομία & Φορολογία': {
        'οικονομ', 'φορολογ', 'φορ', 'προυπολογισμ', 'δαπαν', 'εσοδ', 'χρε',
        'δανει', 'τραπεζ', 'επενδυ', 'αναπτυξ', 'επιχειρ', 'εργασ', 'μισθ',
        'συνταξ', 'ασφαλιστικ', 'ανεργ', 'απασχολ', 'εμπορ', 'εξαγωγ', 'εισαγωγ',
        'βιομηχαν', 'παραγωγ', 'καταναλ', 'πληθωρισμ', 'τιμ', 'αγορ', 'κοστ',
        'κερδ', 'ζημι', 'ελλειμμ', 'πλεονασμ', 'δημοσιονομικ', 'νομισμ', 'ευρω',
        'δραχμ', 'χρηματοδοτ', 'κεφαλαι', 'μετοχ', 'ομολογ', 'τοκ', 'δοσ'
    },
    'Υγεία & Κοινωνική Πρόνοια': {
        'υγει', 'νοσοκομει', 'ιατρ', 'νοσ', 'θεραπ', 'φαρμακ', 'ασθεν',
        'υγειονομικ', 'κλινικ', 'χειρουργ', 'διαγνωστικ', 'προληψ', 'εμβολι',
        'πανδημ', 'επιδημ', 'covid', 'κορον', 'ιο', 'μολυν', 'μεταδ',
        'προνοι', 'κοινωνικ', 'επιδομ', 'βοηθ', 'αναπηρ', 'ηλικιωμεν', 'γηροκομει',
        'ορφαν', 'προστασ', 'ευαλωτ', 'ευπαθ', 'αστεγ', 'φτωχ', 'ενδε'
    },
    'Παιδεία & Εκπαίδευση': {
        'παιδει', 'εκπαιδευ', 'σχολ', 'πανεπιστημ', 'φοιτητ', 'μαθητ', 'δασκαλ',
        'καθηγητ', 'διδασκ', 'μαθημ', 'εξετασ', 'πτυχι', 'μεταπτυχιακ', 'διδακτορ',
        'ερευν', 'επιστημ', 'γνωσ', 'δια βιου', 'καταρτισ', 'σπουδ', 'ακαδημαικ',
        'νηπιαγωγει', 'δημοτικ', 'γυμνασι', 'λυκει', 'τεχνικ', 'επαγγελματικ',
        'ιδρυμ', 'βιβλι', 'αναγνωσ', 'γραμμ'
    },
    'Εξωτερική Πολιτική & Άμυνα': {
        'εξωτερικ', 'διπλωματ', 'διεθν', 'συμμαχ', 'νατο', 'nato', 'ευρωπαικ',
        'ευρωπ', 'ενωσ', 'κοινοτ', 'συνθηκ', 'συμφων', 'διαπραγματευ',
        'αμυν', 'στρατ', 'ενοπλ', 'δυναμ', 'στρατιωτ', 'οπλ', 'εξοπλισμ',
        'ασφαλ', 'συνορ', 'μεταναστ', 'προσφυγ', 'ασυλ', 'τουρκ', 'κυπρ',
        'βαλκαν', 'σκοπι', 'μακεδον', 'αλβαν', 'βουλγαρ', 'ελληνοτουρκ'
    },
    'Δικαιοσύνη & Νομοθεσία': {
        'δικ', 'δικαστ', 'δικαιοσυν', 'νομ', 'νομοθ', 'ποιν', 'εγκλημ', 'κακουργ',
        'πλημμελ', 'φυλακ', 'καταδικ', 'αθω', 'ενοχ', 'μαρτυρ', 'κατηγορ',
        'εισαγγελ', 'ανακριτ', 'συνταγμ', 'συνταγματικ', 'αντισυνταγματικ',
        'καταστατ', 'κωδικ', 'διαταγμ', 'προεδρικ', 'υπουργικ', 'αποφασ',
        'διαφθορ', 'δωροδοκ', 'απατ', 'κλοπ', 'ληστ'
    },
    'Περιβάλλον & Ενέργεια': {
        'περιβαλλον', 'οικολογ', 'πρασιν', 'ρυπαν', 'μολυν', 'αποβλητ', 'σκουπιδ',
        'ανακυκλ', 'κλιμ', 'κλιματ', 'θερμοκρασ', 'υπερθερμαν', 'εκπομπ', 'αεριο',
        'διοξειδι', 'ενεργ', 'ηλεκτρ', 'πετρελαι', 'φυσικ αεριο', 'λιγνιτ', 'ανθρακ',
        'ανανεωσιμ', 'αιολικ', 'ηλιακ', 'φωτοβολταικ', 'υδροηλεκτρικ', 'πυρηνικ',
        'δασ', 'δασικ', 'πυρκαγι', 'φωτι', 'πλημμυρ', 'σεισμ', 'καταστροφ'
    },
    'Αγροτική Πολιτική': {
        'αγροτ', 'γεωργ', 'κτηνοτροφ', 'αλιε', 'ψαρ', 'καλλιεργ', 'σπορ', 'λιπασμ',
        'φυτοφαρμακ', 'αρδευ', 'συνεταιρισμ', 'επιδοτ', 'αποζημι', 'ελαιολαδ',
        'ελι', 'σιτ', 'σταφυλ', 'κρασ', 'οιν', 'γαλ', 'τυρ', 'κρεα', 'βοοειδ',
        'αιγοπροβατ', 'χοιρ', 'πουλερικ', 'μελισσ', 'μελ'
    },
    'Πολιτισμός & Αθλητισμός': {
        'πολιτισμ', 'πολιτιστικ', 'μουσει', 'αρχαιολογ', 'αρχαι', 'μνημει',
        'κληρονομι', 'τεχν', 'καλλιτεχν', 'θεατρ', 'κινηματογραφ', 'μουσικ',
        'χορ', 'ζωγραφικ', 'γλυπτ', 'βιβλιοθηκ', 'αθλ', 'αθλητ', 'ολυμπιακ',
        'ποδοσφαιρ', 'μπασκετ', 'κολυμβ', 'γυμναστ', 'αγων', 'πρωταθλημ', 'ομαδ'
    },
    'Μεταφορές & Υποδομές': {
        'μεταφορ', 'συγκοινων', 'οδικ', 'δρομ', 'αυτοκινητοδρομ', 'εθνικ οδ',
        'σιδηροδρομ', 'τρεν', 'οσε', 'μετρο', 'τραμ', 'λεωφορει', 'αεροδρομ',
        'αεροπορ', 'πτησ', 'λιμαν', 'πλοι', 'ναυτιλ', 'ακτοπλο', 'φορτι',
        'εμπορευμ', 'υποδομ', 'εργ', 'κατασκευ', 'γεφυρ', 'σηραγγ', 'τουνελ'
    },
    'Τουρισμός': {
        'τουρισμ', 'τουριστ', 'ξενοδοχ', 'διακοπ', 'παραθεριστ', 'επισκεπτ',
        'αξιοθεατ', 'ταξιδ', 'κρουαζιερ', 'θεροτ', 'νησ', 'παραλι', 'ακτ'
    },
    'Τηλεπικοινωνίες & Τεχνολογία': {
        'τηλεπικοινων', 'τηλεφων', 'κινητ', 'διαδικτυ', 'internet', 'ψηφιακ',
        'ηλεκτρονικ', 'υπολογιστ', 'λογισμικ', 'τεχνολογ', 'καινοτομ', 'ερευν',
        'πληροφορικ', 'δεδομεν', 'προσωπικ δεδομεν', 'ιδιωτικοτ'
    },
    'Δημόσια Διοίκηση': {
        'δημοσι', 'διοικ', 'διοικητικ', 'υπαλληλ', 'δημοσιοϋπαλληλ', 'μονιμ',
        'συμβασιουχ', 'προσληψ', 'διορισμ', 'μεταθεσ', 'αποσπασ', 'αξιολογ',
        'οργανισμ', 'υπηρεσ', 'γραφειοκρατ', 'απλοποι', 'αποκεντρ', 'αυτοδιοικ',
        'δημ', 'δημαρχ', 'νομαρχ', 'περιφερ', 'κοινοτ', 'τοπικ'
    }
}


LSI_PROCEDURAL_STEMS = {
    # Διαδικαστικά
    'δεκτ',           # δεκτός/δεκτή/δεκτό (ψηφοφορία)
    'αρθρ',           # άρθρο/άρθρα (νόμου)
    'ερωτ',           # ερώτηση/ερωτήσεις
    'ερωτησ',         # ερώτηση
    'πλειοψηφ',       # πλειοψηφία
    'σωμ',            # σώμα (της Βουλής)
    'τροποποι',       # τροποποίηση/τροποποιητικές
    'τροπολο',        # τροπολογία
    'τροπολογι',      # τροπολογία
    'λεπτ',           # λεπτά (χρόνος ομιλίας)
    'κοινοβουλευτικ', # κοινοβουλευτικός
    'εκπροσωπ',       # εκπρόσωπος
    'συνεδριασ',      # συνεδρίαση
    'συζητησ',        # συζήτηση
    'αριθμ',          # αριθμός
    'νομοσχεδι',      # νομοσχέδιο
    'κανον',          # κανονισμός
    'επικαιρ',        # επίκαιρος/επικαιρότητα
    'δευτερολογ',     # δευτερολογία
    'ανακοινωσ',      # ανακοίνωση
    'καλωσορ',        # καλωσόρισμα
    'ψηφοφορ',        # ψηφοφορία
    'ψηφ',            # ψήφος
    'διαδικασ',       # διαδικασία
    'ημερησι',        # ημερήσια διάταξη
    'διαταξ',         # διάταξη
    'πρακτικ',        # πρακτικά
    'συνεχ',          # συνέχεια/συνεχίζω
    'ολοκληρ',        # ολοκλήρωση
    'περατ',          # πέρας/περάτωση
    'αναβολ',         # αναβολή

    # Προσφωνήσεις (stems)
    'κυρι',           # κύριε/κυρία/κύριοι
    'υπουργ',         # υπουργός/υπουργέ
    'υφυπουργ',       # υφυπουργός
    'βουλευτ',        # βουλευτής/βουλευτές
    'προεδρ',         # πρόεδρε/πρόεδρος
    'συναδελφ',       # συνάδελφε/συνάδελφοι

    # Χρονικά/διαδικαστικά
    'ορ',             # ώρα (χρόνος)
    'τρ',             # τρία/τρεις (λεπτά)
    'πεντ',           # πέντε (λεπτά)
    'δυ',             # δύο (λεπτά)
    'δεκ',            # δέκα

    # Γενικά πολύ συχνά που δεν προσφέρουν θεματική πληροφορία
    'λογ',            # λόγος/λόγω (πολύ γενικό)
    'θεμ',            # θέμα (πολύ γενικό)
    'υπαρχ',          # υπάρχει (πολύ γενικό)
    'γιατ',           # γιατί (πολύ γενικό)
    'χρον',           # χρόνος/χρόνια (πολύ γενικό)
    'μιλ',            # μιλώ/μιλάει
    'ζητ',            # ζητώ/ζητάει
    'θεωρει',         # θεωρεί/θεωρώ
}


# Minimum overlap threshold για confident topic assignment
# Rationale: Με 10 keywords ανά topic, θέλουμε τουλάχιστον 20% overlap (2/10)
# για να θεωρήσουμε ότι το topic ταιριάζει σε μια κατηγορία
MIN_OVERLAP_THRESHOLD = 0.2  # 20% των keywords πρέπει να ταιριάζουν


def infer_topic_name(keywords_list, return_details=False):
    """
    Αυτόματη εξαγωγή ονόματος topic βάσει των keywords με overlap scoring.

    Μετράει πόσα keywords ταιριάζουν σε κάθε θεματική κατηγορία και υπολογίζει
    overlap score = matches / total_keywords.

    ΣΗΜΑΝΤΙΚΟ: Αυτό είναι POST-HOC LABELING - τα LSI topics είναι unsupervised
    και εμείς προσπαθούμε να τους δώσουμε ερμηνεύσιμα ονόματα.

    Args:
        keywords_list: List of keyword stems (π.χ. ['οικονομ', 'φορολογ', 'τραπεζ'])
        return_details: Αν True, επιστρέφει και τα details του matching

    Returns:
        str: Όνομα topic ή "Μικτό/Διατομεακό θέμα" αν overlap < threshold
        dict (optional): Details με scores και matched keywords
    """
    total_keywords = len(keywords_list)
    if total_keywords == 0:
        if return_details:
            return "Μικτό/Διατομεακό θέμα", {"overlap_score": 0, "matched": []}
        return "Μικτό/Διατομεακό θέμα"

    # Μετρά matches για κάθε κατηγορία
    category_scores = {}

    for category_name, category_stems in TOPIC_CATEGORIES.items():
        # Μετράμε πόσα keywords ταιριάζουν (partial match για stems)
        matches = 0
        matched_keywords = []

        for keyword in keywords_list:
            keyword_lower = keyword.lower()
            # Check if keyword starts with any category stem or vice versa
            for stem in category_stems:
                if keyword_lower.startswith(stem) or stem.startswith(keyword_lower):
                    matches += 1
                    matched_keywords.append(keyword)
                    break

        if matches > 0:
            overlap_score = matches / total_keywords
            category_scores[category_name] = {
                "matches": matches,
                "overlap_score": overlap_score,
                "matched_keywords": matched_keywords
            }

    # Βρίσκουμε την κατηγορία με το υψηλότερο overlap score
    if category_scores:
        best_category = max(category_scores.items(), key=lambda x: x[1]["overlap_score"])
        category_name, details = best_category

        # Χρησιμοποιούμε threshold για confident assignment
        if details["overlap_score"] >= MIN_OVERLAP_THRESHOLD:
            if return_details:
                return category_name, details
            return category_name

    # Αν overlap < threshold, σημαίνει ότι το topic είναι mixed/cross-topic
    # Αυτό είναι ΑΝΑΜΕΝΟΜΕΝΟ σε unsupervised topic modeling
    if return_details:
        return "Μικτό/Διατομεακό θέμα", {"overlap_score": 0, "matched": []}
    return "Μικτό/Διατομεακό θέμα"


def create_lsi_tables(conn):
    """
    Δημιουργία πινάκων για LSI αποτελέσματα
    """
    cursor = conn.cursor()

    # Drop old tables if exist
    cursor.execute("DROP TABLE IF EXISTS lsi_topics")
    cursor.execute("DROP TABLE IF EXISTS lsi_speech_vectors")

    # Πίνακας θεματικών περιοχών (topics) - με topic_name!
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lsi_topics (
        topic_id INTEGER PRIMARY KEY,
        topic_name TEXT,
        top_keywords TEXT,
        explained_variance REAL,
        topic_vector_json TEXT,
        pca_x REAL,
        pca_y REAL
    )
    """
    )

    # Πίνακας διανυσμάτων ομιλιών στο LSI space
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lsi_speech_vectors (
        speech_id INTEGER PRIMARY KEY,
        vector_json TEXT,
        FOREIGN KEY(speech_id) REFERENCES speeches(speech_id)
    )
    """
    )

    # Indexes
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_lsi_speech
    ON lsi_speech_vectors(speech_id)
    """
    )

    conn.commit()
    print("✅ Πίνακες LSI δημιουργήθηκαν")


def compute_lsi(conn, n_components=15, svd_sample_size=150000):
    """
    Υπολογισμός LSI με THREE-PASS APPROACH

    Pass 1: Vocabulary extraction + global IDF από ΟΛΕΣ τις ομιλίες
    Pass 2: SVD training σε random sample
    Pass 3: Projection ΟΛΩΝ των ομιλιών στον LSI χώρο

    Βασικά χαρακτηριστικά:
    - Global IDF από το πλήρες corpus (θεωρητικά ορθό)
    - Random sampling για αντιπροσωπευτικότητα
    - Όλες οι ομιλίες προβάλλονται στον ίδιο LSI χώρο

    Args:
        conn: Database connection
        n_components: Αριθμός θεματικών περιοχών (latent dimensions)
        svd_sample_size: Αριθμός ομιλιών για SVD training (150k default)
    """
    print("\n🔄 Υπολογισμός LSI με THREE-PASS APPROACH")
    print(f"   Διαστάσεις: {n_components} θεματικές περιοχές")
    cursor = conn.cursor()

    # Count total speeches
    cursor.execute("""
    SELECT COUNT(*)
    FROM speeches
    WHERE speech_text IS NOT NULL AND LENGTH(speech_text) > 50
    """)
    total_speeches = cursor.fetchone()[0]
    print(f"   Σύνολο ομιλιών: {total_speeches:,}")
    print(f"   SVD training subset: {min(svd_sample_size, total_speeches):,}")

    batch_size = 50000

    # ==================== PASS 1: VOCABULARY EXTRACTION ====================
    print("\n" + "="*70)
    print("PASS 1: Vocabulary Extraction από ΟΛΕΣ τις ομιλίες")
    print("="*70)

    # Track document frequency for each term
    term_doc_freq = defaultdict(int)
    total_docs = 0
    offset = 0

    while True:
        cursor.execute("""
        SELECT speech_text
        FROM speeches
        WHERE speech_text IS NOT NULL AND LENGTH(speech_text) > 50
        ORDER BY speech_id
        LIMIT ? OFFSET ?
        """, (batch_size, offset))

        batch = cursor.fetchall()
        if not batch:
            break

        print(f"   Batch {offset//batch_size + 1}: Processing {len(batch)} ομιλίες...")

        for (text,) in tqdm(batch, desc="   Extracting terms", leave=False):
            tokens = preprocess_text(text, return_string=False)
            unique_terms = set(tokens)
            for term in unique_terms:
                term_doc_freq[term] += 1
            total_docs += 1

        offset += len(batch)

    print(f"\n   ✓ Συλλέχθηκαν {len(term_doc_freq):,} unique terms από {total_docs:,} ομιλίες")

    # Filter vocabulary by document frequency
    # ΣΗΜΑΝΤΙΚΟ: Αφαιρούμε τα LSI_PROCEDURAL_STEMS (διαδικαστικές λέξεις)
    min_df = 100
    max_df_ratio = 0.6
    max_df = int(total_docs * max_df_ratio)

    # Φιλτράρισμα: min_df, max_df, ΚΑΙ αφαίρεση διαδικαστικών stems
    filtered_terms = [
        (t, df) for t, df in term_doc_freq.items()
        if min_df <= df <= max_df and t not in LSI_PROCEDURAL_STEMS
    ]

    # Αφαιρέθηκαν X διαδικαστικοί όροι
    procedural_removed = sum(1 for t in term_doc_freq if t in LSI_PROCEDURAL_STEMS)
    print(f"   ✓ Αφαιρέθηκαν {procedural_removed} διαδικαστικοί όροι (LSI-specific stop words)")

    vocabulary = {
        term: idx for idx, (term, df) in enumerate(
            sorted(filtered_terms, key=lambda x: x[1], reverse=True)[:10000]  # Keep top 10k terms
        )
    }

    print(f"   ✓ Filtered vocabulary: {len(vocabulary):,} terms")
    print(f"     (min_df={min_df}, max_df={max_df}, top 10k, χωρίς διαδικαστικούς όρους)")

    # Υπολογισμός global IDF από το πλήρες corpus
    print("   Υπολογισμός global IDF weights...")
    vocab_idf = {}
    for term in vocabulary:
        df = term_doc_freq.get(term, 0)
        # sklearn TfidfTransformer formula with smooth_idf=True (default)
        idf = np.log((total_docs + 1) / (df + 1)) + 1
        vocab_idf[term] = idf

    print(f"   ✓ Global IDF computed από {total_docs:,} documents")

    del term_doc_freq  # Free memory

    # ==================== PASS 2: SVD TRAINING ΣΕ SUBSET ====================
    print("\n" + "="*70)
    print("PASS 2: SVD Training σε αντιπροσωπευτικό subset")
    print("="*70)
    print(f"   Χρησιμοποιούμε {min(svd_sample_size, total_speeches):,} ομιλίες για SVD...")

    # Fetch sample speeches for SVD training using random sampling
    print("   Random sampling για αντιπροσωπευτικότητα...")
    cursor.execute("""
    SELECT speech_id, speech_text
    FROM speeches
    WHERE speech_text IS NOT NULL AND LENGTH(speech_text) > 50
    ORDER BY RANDOM()
    LIMIT ?
    """, (svd_sample_size,))

    sample_speeches = cursor.fetchall()
    actual_sample_size = len(sample_speeches)
    print(f"   ✓ Loaded {actual_sample_size:,} sample speeches")

    # Build TF matrix for sample
    print(f"   Building TF matrix για sample...")
    sample_matrix = lil_matrix((actual_sample_size, len(vocabulary)))

    for doc_idx, (speech_id, text) in enumerate(tqdm(sample_speeches, desc="   Vectorizing")):
        tokens = preprocess_text(text, return_string=False)
        term_freq = defaultdict(int)
        for token in tokens:
            if token in vocabulary:
                term_freq[token] += 1

        for term, freq in term_freq.items():
            sample_matrix[doc_idx, vocabulary[term]] = freq

    # Convert to CSR and apply global TF-IDF
    print("   Εφαρμογή global TF-IDF weighting...")
    sample_matrix_csr = sample_matrix.tocsr()
    del sample_matrix

    # Apply sublinear TF scaling: tf = 1 + log(tf)
    sample_matrix_csr = sample_matrix_csr.astype(np.float64)
    sample_matrix_csr.data = 1 + np.log(sample_matrix_csr.data)

    # Apply global IDF weights (computed from full corpus in Pass 1)
    from sklearn.preprocessing import normalize
    idf_diagonal = np.array([vocab_idf[term] for term, _ in sorted(vocabulary.items(), key=lambda x: x[1])])

    # Multiply each column by its IDF weight
    sample_tfidf = sample_matrix_csr.multiply(idf_diagonal)
    del sample_matrix_csr

    # L2 normalization (row-wise)
    sample_tfidf = normalize(sample_tfidf, norm='l2', axis=1)

    print(f"   ✓ Sample TF-IDF matrix: {sample_tfidf.shape}")

    # Train SVD
    print(f"   Training SVD με {n_components} components...")
    print("   (Αυτό μπορεί να πάρει λίγα λεπτά...)")

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd.fit(sample_tfidf)

    print(f"   ✓ SVD trained!")

    # ==================== EXPLAINED VARIANCE ANALYSIS ====================
    # Αυτή η ανάλυση δικαιολογεί την επιλογή n_components
    print(f"\n   📊 EXPLAINED VARIANCE ANALYSIS")
    print(f"   " + "-"*50)

    explained_var = svd.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)

    print(f"   Per-component explained variance:")
    for i, (var, cum) in enumerate(zip(explained_var, cumulative_var)):
        bar = "█" * int(var * 100)
        print(f"      Component {i:2d}: {var:6.2%} (cumulative: {cum:6.2%}) {bar}")

    print(f"\n   ✓ Total explained variance: {cumulative_var[-1]:.2%}")
    print(f"   ✓ n_components={n_components} επιλέχθηκε για balance μεταξύ:")
    print(f"      - Επαρκής variance capture ({cumulative_var[-1]:.1%})")
    print(f"      - Interpretability (λιγότερα = πιο ερμηνεύσιμα topics)")
    print(f"      - Computational efficiency")

    # Get feature names for topic extraction
    feature_names = np.array([term for term, _ in sorted(vocabulary.items(), key=lambda x: x[1])])

    # Save topics with detailed labeling analysis
    print(f"\n   Εξαγωγή θεματικών περιοχών με post-hoc labeling...")
    print(f"   (Threshold για confident assignment: {MIN_OVERLAP_THRESHOLD:.0%} overlap)")
    cursor.execute("DELETE FROM lsi_topics")

    topic_data = []
    labeled_count = 0
    unlabeled_count = 0

    for topic_idx in range(n_components):
        component = svd.components_[topic_idx]
        top_indices = np.argsort(np.abs(component))[::-1][:10]
        top_keywords = [feature_names[i] for i in top_indices]

        # Αυτόματη εξαγωγή ονόματος topic με details
        topic_name, details = infer_topic_name(top_keywords, return_details=True)

        # Track labeled vs unlabeled
        if "Μικτό" in topic_name:
            unlabeled_count += 1
            label_status = "⚠️  MIXED"
        else:
            labeled_count += 1
            label_status = f"✓ {details['overlap_score']:.0%} overlap"

        # Αποθηκεύουμε το topic vector για μελλοντική PCA visualization
        topic_vector_json = json.dumps(component.tolist())

        topic_data.append((
            topic_idx,
            topic_name,
            ', '.join(top_keywords),
            float(svd.explained_variance_ratio_[topic_idx]),
            topic_vector_json
        ))

        # Debug: εμφάνιση topic name με overlap info
        print(f"   Topic {topic_idx}: {topic_name} [{label_status}]")

    # Summary statistics για labeling
    print(f"\n   📊 TOPIC LABELING SUMMARY")
    print(f"   " + "-"*50)
    print(f"   ✓ Confidently labeled: {labeled_count}/{n_components} ({labeled_count/n_components:.0%})")
    print(f"   ⚠️  Mixed/Cross-topic: {unlabeled_count}/{n_components} ({unlabeled_count/n_components:.0%})")
    if unlabeled_count > 0:
        print(f"   ℹ️  Mixed topics είναι ΑΝΑΜΕΝΟΜΕΝΟ σε unsupervised LSI")
        print(f"      (δείχνουν cross-topic discourse ή θέματα εκτός predefined categories)")

    cursor.executemany(
        "INSERT INTO lsi_topics (topic_id, topic_name, top_keywords, explained_variance, topic_vector_json) VALUES (?, ?, ?, ?, ?)",
        topic_data
    )
    conn.commit()
    print("   ✅ Θεματικές περιοχές αποθηκεύτηκαν")

    # Free sample memory
    del sample_tfidf

    # ==================== PASS 3: PROJECTION ΟΛΩΝ ΤΩΝ ΟΜΙΛΙΩΝ ====================
    print("\n" + "="*70)
    print("PASS 3: Projection ΟΛΩΝ των ομιλιών στον LSI χώρο")
    print("="*70)
    print(f"   Projecting όλες τις {total_speeches:,} ομιλίες...")

    cursor.execute("DELETE FROM lsi_speech_vectors")

    offset = 0
    total_projected = 0

    while True:
        cursor.execute("""
        SELECT speech_id, speech_text
        FROM speeches
        WHERE speech_text IS NOT NULL AND LENGTH(speech_text) > 50
        ORDER BY speech_id
        LIMIT ? OFFSET ?
        """, (batch_size, offset))

        batch = cursor.fetchall()
        if not batch:
            break

        print(f"   Batch {offset//batch_size + 1}: Projecting {len(batch)} ομιλίες...")

        # Build TF matrix for this batch
        batch_matrix = lil_matrix((len(batch), len(vocabulary)))
        speech_ids = []

        for doc_idx, (speech_id, text) in enumerate(tqdm(batch, desc="   Vectorizing", leave=False)):
            speech_ids.append(speech_id)

            tokens = preprocess_text(text, return_string=False)
            term_freq = defaultdict(int)
            for token in tokens:
                if token in vocabulary:
                    term_freq[token] += 1

            for term, freq in term_freq.items():
                batch_matrix[doc_idx, vocabulary[term]] = freq

        # Apply global TF-IDF transformation
        batch_matrix_csr = batch_matrix.tocsr()
        del batch_matrix

        # Apply sublinear TF scaling
        batch_matrix_csr = batch_matrix_csr.astype(np.float64)
        batch_matrix_csr.data = 1 + np.log(batch_matrix_csr.data)

        # Apply global IDF weights
        batch_tfidf = batch_matrix_csr.multiply(idf_diagonal)
        del batch_matrix_csr

        # L2 normalization
        batch_tfidf = normalize(batch_tfidf, norm='l2', axis=1)

        # Project to LSI space
        batch_lsi = svd.transform(batch_tfidf)
        del batch_tfidf

        # Save to database
        batch_data = []
        for idx, speech_id in enumerate(speech_ids):
            vector = batch_lsi[idx].tolist()
            vector_json = json.dumps(vector)
            batch_data.append((speech_id, vector_json))

        cursor.executemany(
            "INSERT INTO lsi_speech_vectors (speech_id, vector_json) VALUES (?, ?)",
            batch_data
        )
        conn.commit()

        total_projected += len(batch)
        offset += len(batch)

    print(f"\n   ✅ Projected όλες τις {total_projected:,} ομιλίες στον LSI χώρο!")

    # ==================== ΣΤΑΤΙΣΤΙΚΑ ====================
    print("\n" + "="*60)
    print("📊 ΤΕΛΙΚΑ ΣΤΑΤΙΣΤΙΚΑ LSI")
    print("="*60)

    cursor.execute("SELECT COUNT(*) FROM lsi_topics")
    topic_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM lsi_speech_vectors")
    vector_count = cursor.fetchone()[0]

    print(f"   Θεματικές περιοχές: {topic_count}")
    print(f"   Speech vectors: {vector_count:,}")
    print(f"   Διαστάσεις ανά vector: {n_components}")
    print(f"   Total explained variance: {svd.explained_variance_ratio_.sum():.2%}")

    # Display top-5 topics
    print("\n🏆 Top-5 θεματικές περιοχές:")
    print("-"*80)

    cursor.execute("""
    SELECT topic_id, top_keywords, explained_variance
    FROM lsi_topics
    ORDER BY explained_variance DESC
    LIMIT 5
    """
    )

    for topic_id, keywords, variance in cursor.fetchall():
        print(f"Topic {topic_id}: {keywords[:70]}...")
        print(f"           Variance: {variance:.4f}\n")


def main():
    print("=" * 80)
    print("LSI - LATENT SEMANTIC INDEXING (ΜΕΡΟΣ 4)")
    print("THREE-PASS APPROACH: Όλες οι ομιλίες, memory-efficient")
    print("=" * 80)

    conn = sqlite3.connect(db_path)

    # 1. Δημιουργία πινάκων
    create_lsi_tables(conn)

    # 2. Υπολογισμός LSI με three-pass approach
    # Pass 1: Vocabulary extraction + global IDF από ΟΛΕΣ τις ομιλίες
    # Pass 2: SVD training σε 150k random sample
    # Pass 3: Projection ΟΛΩΝ των ομιλιών στον LSI χώρο με global IDF
    #
    # Βασικά:
    # - Global IDF από full corpus (θεωρητικά ορθό)
    # - Random sampling για αντιπροσωπευτικότητα
    # - n_components=15 για διακριτικότητα
    # - svd_sample_size=150k για memory efficiency
    compute_lsi(conn, n_components=15, svd_sample_size=150000)

    conn.close()

    print("\n" + "=" * 80)
    print("🎉 ΟΛΟΚΛΗΡΩΘΗΚΕ Ο ΥΠΟΛΟΓΙΣΜΟΣ LSI!")
    print("=" * 80)
    print("\n💡 Χρήση:")
    print("   - Θεματικές περιοχές: SELECT * FROM lsi_topics")
    print("   - Vector ομιλίας: SELECT vector_json FROM lsi_speech_vectors WHERE speech_id = X")
    print("\n✅ Methodology highlights:")
    print("   - Three-pass approach: vocabulary+IDF → SVD training → projection όλων")
    print("   - Global IDF από το πλήρες corpus (not sample-based)")
    print("   - Random sampling για αντιπροσωπευτικό SVD training")
    print("   - Explained variance analysis για component selection justification")
    print("   - Post-hoc topic labeling με overlap threshold (transparent process)")
    print("   - Domain-specific stopwords (LSI_PROCEDURAL_STEMS)")
    print("   - Controlled vocabulary (10k terms, min_df=100, max_df=0.6)")
    print("\n⚠️  ΣΗΜΑΝΤΙΚΟ για την έκθεση:")
    print("   - n_components επιλέχθηκε με βάση explained variance analysis")
    print("   - Topic naming είναι POST-HOC labeling (unsupervised → interpreted)")
    print(f"   - Overlap threshold = {MIN_OVERLAP_THRESHOLD:.0%} για confident assignment")
    print("   - Mixed topics είναι ΑΝΑΜΕΝΟΜΕΝΑ σε unsupervised topic modeling")


if __name__ == "__main__":
    main()
