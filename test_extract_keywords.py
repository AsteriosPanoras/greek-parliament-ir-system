#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Δοκιμή της νέας λειτουργίας extract_keywords
"""
from search import extract_keywords

# Δοκιμαστικό κείμενο
test_text = """
Η οικονομία και η οικονομική ανάπτυξη της χώρας είναι σημαντικές για το μέλλον.
Η ανάπτυξη και η αναπτυξιακή πολιτική πρέπει να είναι προτεραιότητα.
Οι πολιτικές αποφάσεις και η πολιτική βούληση είναι καθοριστικές.
"""

print("Δοκιμή της extract_keywords με νέο format:")
print("=" * 70)

keywords = extract_keywords(test_text, top_n=5)

print(f"Επιστράφηκαν {len(keywords)} keywords\n")

for i, (stem, words, count) in enumerate(keywords, 1):
    print(f"{i}. {stem} ({', '.join(words)}) - {count}")

print("\n" + "=" * 70)
print("Το format είναι: [stem, [word1, word2, word3], count]")
