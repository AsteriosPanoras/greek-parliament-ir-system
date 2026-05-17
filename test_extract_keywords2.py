#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Δοκιμή της νέας λειτουργίας extract_keywords με πολλές παραλλαγές
"""
from search import extract_keywords

# Δοκιμαστικό κείμενο με πολλές παραλλαγές της ίδιας λέξης
test_text = """
Ο υπουργός μίλησε για το υπουργείο. Οι υπουργοί συμφώνησαν.
Ο πρωθυπουργός και οι υπουργούς συζήτησαν. Τα υπουργεία συντονίζονται.
Στο υπουργείο υπάρχουν προβλήματα. Οι υπουργοί και ο υπουργός συνεργάζονται.
Η υπουργική απόφαση είναι σημαντική.
"""

print("Δοκιμή με πολλές παραλλαγές της ίδιας λέξης:")
print("=" * 70)

keywords = extract_keywords(test_text, top_n=3)

print(f"Επιστράφηκαν {len(keywords)} keywords\n")

for i, (stem, words, count) in enumerate(keywords, 1):
    words_str = ', '.join(words)
    print(f"{i}. Stem: '{stem}'")
    print(f"   Λέξεις: {words_str}")
    print(f"   Συχνότητα: {count}")
    print(f"   Αριθμός διαφορετικών λέξεων: {len(words)}\n")

print("=" * 70)
