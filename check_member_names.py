#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sqlite3

conn = sqlite3.connect('speeches.db')
cursor = conn.cursor()

print("Ψάχνω για μέλη με όνομα που περιέχει 'αβραμακης' ή 'αβδελας':")
print("=" * 70)

cursor.execute("""
    SELECT DISTINCT member_name
    FROM members
    WHERE member_name LIKE '%αβραμακης%' OR member_name LIKE '%αβδελας%'
    LIMIT 20
""")

results = cursor.fetchall()
for i, (name,) in enumerate(results, 1):
    print(f"{i}. '{name}'")

conn.close()
print("\n" + "=" * 70)
print(f"Συνολικά: {len(results)} μέλη")
