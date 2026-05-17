#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared text preprocessing utilities
Χρησιμοποιείται από όλα τα modules για consistency
"""

import re
import unicodedata
import Stemmer
from stop_words import GREEK_STOPWORDS

# Initialize Greek stemmer (Snowball algorithm)
stemmer = Stemmer.Stemmer('greek')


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


def preprocess_text(text, return_string=True):
    """
    Έξυπνο preprocessing με Greek **stemming** (Snowball algorithm).

    IMPORTANT: Χρησιμοποιούμε STEMMING, όχι lemmatization:
    - Stemming: rule-based suffix removal (γρήγορο, ελαφρύ)
    - Lemmatization: morphological analysis → dictionary form (αργό, ακριβές)

    Για IR tasks, stemming αρκεί και είναι state-of-the-art.

    Π.χ.: αναζήτηση, αναζητήσεων, αναζητούν → αναζητ (stem, όχι lemma)

    Args:
        text: Το κείμενο προς επεξεργασία
        return_string: True για string (TfidfVectorizer), False για list (BM25)

    Returns:
        string ή list: Preprocessed text με stemming
    """
    # Lowercase και καθαρισμός
    text = text.lower()

    # Αφαίρεση σημείων στίξης και ειδικών χαρακτήρων
    text = re.sub(r'[^\w\s]', ' ', text)

    # Tokenization
    tokens = text.split()

    # Φιλτράρισμα stopwords και μικρών λέξεων ΠΡΙΝ το stemming
    # Αφαιρούμε τόνους πριν τον έλεγχο stop words
    filtered_tokens = [
        token for token in tokens
        if remove_accents(token) not in ALL_STOPWORDS
        and len(token) > 2
        and not token.isdigit()
    ]

    # Batch stemming (ΠΟΛΥ πιο γρήγορο! - NOT lemmatization)
    if filtered_tokens:
        stemmed_tokens = stemmer.stemWords(filtered_tokens)  # ✅ Correct variable name
        if return_string:
            return ' '.join(stemmed_tokens)
        else:
            return stemmed_tokens
    else:
        return '' if return_string else []


def tokens_to_string(tokens):
    """
    Μετατρέπει tokens σε string (για TfidfVectorizer)
    """
    if isinstance(tokens, list):
        return ' '.join(tokens)
    return tokens
