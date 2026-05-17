#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sqlite3

conn = sqlite3.connect('speeches.db')
cursor = conn.cursor()

member_name = 'αβραμακης αντωνιου ελευθεριος'

# Ελέγχουμε πόσες ομιλίες έχει αυτός ο βουλευτής
cursor.execute("""
    SELECT COUNT(*)
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    WHERE m.member_name = ?
""", (member_name,))
total_speeches = cursor.fetchone()[0]

print(f"Ο βουλευτής '{member_name}' έχει {total_speeches} ομιλίες συνολικά")

# Ελέγχουμε πόσες περιέχουν τη λέξη "κυβέρνηση" ή παραλλαγές
cursor.execute("""
    SELECT COUNT(*)
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    WHERE m.member_name = ?
    AND (s.speech_text LIKE '%κυβέρνηση%'
         OR s.speech_text LIKE '%κυβέρνησης%'
         OR s.speech_text LIKE '%κυβερνήσ%')
""", (member_name,))
count_with_keyword = cursor.fetchone()[0]

print(f"Από αυτές, {count_with_keyword} περιέχουν τη λέξη 'κυβέρνηση' ή παραλλαγές")

conn.close()
