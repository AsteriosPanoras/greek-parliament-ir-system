import sqlite3
from collections import Counter
import re
import unicodedata
import json
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
json_output_path = os.path.join(project_root, 'most_common_words.json')

# Συνάρτηση για αφαίρεση τόνων / διακριτικών
def remove_diacritics(text):
    normalized = unicodedata.normalize('NFD', text)
    filtered = ''.join(ch for ch in normalized if not unicodedata.combining(ch))
    return unicodedata.normalize('NFC', filtered)

# Σύνδεση με βάση
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute("SELECT speech_text FROM speeches")
rows = cursor.fetchall()
conn.close()

most_common_words = {}

# Επεξεργασία κειμένων
for row in rows:
    text = row[0].lower() if row[0] else ""  # lowercase + έλεγχος για None
    tokens = re.findall(r'\b[\w\u0370-\u03ff]+\b', text)
    tokens = [remove_diacritics(token) for token in tokens]
    word_counts = Counter(tokens)
    
    # Συγχώνευση με το συνολικό λεξικό
    for word, count in word_counts.items():
        most_common_words[word] = most_common_words.get(word, 0) + count

# Ταξινόμηση για εμφάνιση
sorted_common_words = sorted(most_common_words.items(), key=lambda x: x[1], reverse=True)

# Εμφάνιση 50 πιο συχνών λέξεων
for word, count in sorted_common_words[:50]:
    print(f"{word}: {count}")

# Αποθήκευση σε JSON
with open(json_output_path, "w", encoding="utf-8") as f:
    json.dump(most_common_words, f, ensure_ascii=False, indent=2)

print(f"✅ Το λεξικό των συχνών λέξεων αποθηκεύτηκε σε '{json_output_path}'")
