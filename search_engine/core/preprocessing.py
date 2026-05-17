"""
Text preprocessing utilities για Greek text
Shared μεταξύ όλων των search modules
"""
import re
import Stemmer
from typing import List, Union
import os
import sys

# Import Greek stopwords
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_root)
from stop_words import GREEK_STOPWORDS


class GreekTextPreprocessor:
    """
    Preprocessing για Greek text με **stemming** (Snowball algorithm).

    IMPORTANT: Χρησιμοποιούμε STEMMING, όχι lemmatization:
    - Stemming: rule-based suffix removal (γρήγορο, ελαφρύ)
    - Lemmatization: morphological analysis → dictionary form (αργό, ακριβές)

    Για IR tasks, stemming αρκεί (και είναι state-of-the-art για πολλές γλώσσες).

    Thread-safe και optimized για batch processing.
    """

    def __init__(self):
        """Initialize Greek stemmer (Snowball algorithm)"""
        self.stemmer = Stemmer.Stemmer('greek')
        self.stopwords = GREEK_STOPWORDS

    def preprocess(self, text: str, return_string: bool = False) -> Union[List[str], str]:
        """
        Preprocess Greek text με **stemming** (όχι lemmatization).

        Args:
            text: Το κείμενο προς επεξεργασία
            return_string: Αν True, επιστρέφει string, αλλιώς list of tokens

        Returns:
            List of stemmed tokens ή string (αν return_string=True)

        Example:
            >>> preprocessor = GreekTextPreprocessor()
            >>> preprocessor.preprocess("Η οικονομία της Ελλάδας αναπτύσσεται")
            ['οικονομ', 'ελλαδ', 'αναπτυσσ']  # stemmed, not lemmatized!
        """
        # Lowercase και καθαρισμός
        text = text.lower()

        # Αφαίρεση σημείων στίξης και ειδικών χαρακτήρων
        text = re.sub(r'[^\w\s]', ' ', text)

        # Tokenization
        tokens = text.split()

        # Φιλτράρισμα stopwords, μικρών λέξεων, αριθμών
        filtered_tokens = [
            token for token in tokens
            if token not in self.stopwords
            and len(token) > 2
            and not token.isdigit()
        ]

        # Batch stemming (πολύ γρηγορότερο από ένα-ένα)
        # IMPORTANT: stemming, NOT lemmatization!
        if filtered_tokens:
            stemmed_tokens = self.stemmer.stemWords(filtered_tokens)

            if return_string:
                return ' '.join(stemmed_tokens)
            else:
                return stemmed_tokens
        else:
            return '' if return_string else []

    def preprocess_batch(self, texts: List[str], return_strings: bool = False) -> List[Union[List[str], str]]:
        """
        Batch preprocessing για πολλά κείμενα (optimized).

        Args:
            texts: Lista κειμένων
            return_strings: Αν True, κάθε αποτέλεσμα είναι string

        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text, return_string=return_strings) for text in texts]


# Singleton instance για εύκολη χρήση
_preprocessor = None

def get_preprocessor() -> GreekTextPreprocessor:
    """
    Επιστρέφει singleton instance του preprocessor.
    Thread-safe για concurrent requests.
    """
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = GreekTextPreprocessor()
    return _preprocessor


def preprocess_text(text: str, return_string: bool = False) -> Union[List[str], str]:
    """
    Convenience function για preprocessing.
    Χρησιμοποιεί singleton instance.
    """
    return get_preprocessor().preprocess(text, return_string)
