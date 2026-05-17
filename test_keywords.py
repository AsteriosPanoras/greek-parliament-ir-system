#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test για να δούμε τι επιστρέφει το extract_keywords
"""
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Import από το search module
from search import extract_keywords, STEMMER_AVAILABLE

print("=" * 60)
print("TEST EXTRACT_KEYWORDS")
print("=" * 60)
print(f"STEMMER_AVAILABLE: {STEMMER_AVAILABLE}\n")

# Test text με "είναι" πολλές φορές
test_text = """
Αυτό είναι ένα κείμενο δοκιμής. Το κείμενο είναι σημαντικό.
Είναι πολύ σημαντικό να δούμε τι θα βγει. Είναι κρίσιμο.
Η λέξη είναι εμφανίζεται πολλές φορές. Είναι το test μας.
"""

print("Test text:")
print(test_text)
print("\nExtracting keywords...")

keywords = extract_keywords(test_text, top_n=10)

print("\nKeywords extracted:")
for i, (word, count) in enumerate(keywords, 1):
    print(f"  {i}. '{word}' -> {count} φορές")

    # Αν έχουμε stemmer, δείξε και το stem
    if STEMMER_AVAILABLE:
        import Stemmer
        stemmer = Stemmer.Stemmer('greek')
        stem = stemmer.stemWord(word.lower())
        print(f"     (stem: '{stem}')")

print("\n" + "=" * 60)
