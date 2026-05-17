"""
Text highlighting utilities.
"""
import re
import unicodedata
from markupsafe import Markup

try:
    import Stemmer
    stemmer = Stemmer.Stemmer('greek')
    STEMMER_AVAILABLE = True
except ImportError:
    STEMMER_AVAILABLE = False


def remove_accents(text):
    """Αφαιρεί τόνους από ελληνικό κείμενο."""
    if not text:
        return text
    nfd = unicodedata.normalize('NFD', text)
    without_accents = ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')
    return unicodedata.normalize('NFC', without_accents)


def highlight_text_with_stemming(text, query_words):
    """Επισημαίνει λέξεις που έχουν το ίδιο stem με τις query_words."""
    if not query_words or not text:
        return text

    query_stems = set()
    for word in query_words:
        if word.strip():
            clean_word = re.sub(r'[^\w\s]', '', word.lower())
            if STEMMER_AVAILABLE and clean_word:
                stem = stemmer.stemWord(clean_word)
                if len(stem) >= 3:
                    query_stems.add(stem)
            else:
                query_stems.add(clean_word)

    if not query_stems:
        return text

    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        if word_stem in query_stems:
            highlighted_positions.append((match.start(), match.end(), word))

    result = text
    for start, end, word in reversed(highlighted_positions):
        result = result[:start] + '<mark>' + result[start:end] + '</mark>' + result[end:]

    return Markup(result)


def highlight_text_with_ranked_words(text, words_ranked):
    """
    Επισημαίνει λέξεις με βάση ranked words (exact matching).
    Format: "word1:0,word2:1,word3:2,word4:3,..."
    """
    if not words_ranked or not text:
        return text

    colors = [
        '#FFD700',  # Χρυσό για την 1η
        '#FFA500',  # Πορτοκαλί για την 2η
        '#FF6347',  # Ντοματί για την 3η
        '#87CEEB'   # Γαλάζιο για τις υπόλοιπες
    ]

    word_to_color = {}
    for pair in words_ranked.split(','):
        if ':' not in pair:
            continue
        word, rank_str = pair.split(':', 1)
        word = word.strip().lower()
        word_normalized = remove_accents(word)
        try:
            rank = int(rank_str)
            color_index = rank if rank < 3 else 3
            word_to_color[word_normalized] = colors[color_index]
        except ValueError:
            continue

    if not word_to_color:
        return text

    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()
        word_normalized = remove_accents(word_lower)

        if word_normalized in word_to_color:
            color = word_to_color[word_normalized]
            highlighted_positions.append((match.start(), match.end(), word, color))

    result = text
    for start, end, word, color in reversed(highlighted_positions):
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    return Markup(result)


def highlight_text_with_ranked_stems(text, stems_ranked):
    """
    Επισημαίνει λέξεις με βάση ranked stems.
    Format: "stem1:0,stem2:1,stem3:2,stem4:3,..."
    """
    if not stems_ranked or not text:
        return text

    colors = [
        '#FFD700',  # Χρυσό για το 1ο stem
        '#FFA500',  # Πορτοκαλί για το 2ο
        '#FF6347',  # Ντοματί για το 3ο
        '#87CEEB'   # Γαλάζιο για τα υπόλοιπα
    ]

    stem_to_color = {}
    for pair in stems_ranked.split(','):
        if ':' not in pair:
            continue
        stem, rank_str = pair.split(':', 1)
        stem = stem.strip().lower()  # Μόνο lowercase, ΟΧΙ re-stemming
        try:
            rank = int(rank_str)
            color_index = rank if rank < 3 else 3
            # Αποφεύγουμε κενά stems
            if stem and len(stem) >= 2:
                stem_to_color[stem] = colors[color_index]
        except ValueError:
            continue

    if not stem_to_color:
        return text

    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        if word_stem in stem_to_color:
            color = stem_to_color[word_stem]
            highlighted_positions.append((match.start(), match.end(), word, color))

    result = text
    for start, end, word, color in reversed(highlighted_positions):
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    return Markup(result)


def highlight_text_with_colors(text, words_list):
    """
    Επισημαίνει λέξεις με 4 διαφορετικά χρώματα.
    - Οι 3 πρώτες: κάθε μία με το δικό της χρώμα
    - Οι υπόλοιπες: με ένα 4ο χρώμα
    """
    if not words_list or not text:
        return text

    colors = [
        '#FFD700',  # Χρυσό
        '#FFA500',  # Πορτοκαλί
        '#FF6347',  # Ντοματί
        '#87CEEB'   # Γαλάζιο
    ]

    stem_to_color = {}

    if STEMMER_AVAILABLE:
        for i, word in enumerate(words_list):
            clean_word = word.strip().lower()
            if not clean_word:
                continue

            stem = stemmer.stemWord(clean_word)
            if len(stem) >= 3:
                if stem not in stem_to_color:
                    if i < 3:
                        stem_to_color[stem] = colors[i]
                    else:
                        stem_to_color[stem] = colors[3]
    else:
        for i, word in enumerate(words_list):
            clean_word = word.strip().lower()
            if clean_word:
                color_index = min(i, 3)
                stem_to_color[clean_word] = colors[color_index if i < 3 else 3]

    if not stem_to_color:
        return text

    words = re.finditer(r'\b\w+\b', text)
    highlighted_positions = []

    for match in words:
        word = match.group()
        word_lower = word.lower()

        if STEMMER_AVAILABLE:
            word_stem = stemmer.stemWord(word_lower)
        else:
            word_stem = word_lower

        if word_stem in stem_to_color:
            color = stem_to_color[word_stem]
            highlighted_positions.append((match.start(), match.end(), word, color))

    result = text
    for start, end, word, color in reversed(highlighted_positions):
        highlight_html = f'<mark style="background-color: {color} !important; padding: 2px 4px !important; border-radius: 3px; font-weight: 600 !important;">{result[start:end]}</mark>'
        result = result[:start] + highlight_html + result[end:]

    return Markup(result)
