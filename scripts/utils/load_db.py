import os
import pandas as pd
import sqlite3

# --- Ρυθμίσεις ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))  # root του project
data_dir = os.path.join(project_root, "data")             # φάκελος data
csv_path = os.path.join(data_dir, "Greek_Parliament_Proceedings_1989_2020.csv")

# --- Έλεγχος αν υπάρχει CSV ---
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Το αρχείο CSV δεν βρέθηκε στο folder data: {csv_path}")

# --- Δημιουργία SQLite βάσης ---
db_path = os.path.join(project_root, "speeches.db")
conn = sqlite3.connect(db_path)
cur = conn.cursor()

# --- Δημιουργία πινάκων ---
cur.execute("""
CREATE TABLE IF NOT EXISTS members (
    member_id INTEGER PRIMARY KEY AUTOINCREMENT,
    member_name TEXT,
    member_region TEXT,
    member_gender TEXT,
    roles TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS parties (
    party_id INTEGER PRIMARY KEY AUTOINCREMENT,
    party_name TEXT,
    government TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS sittings (
    sitting_id INTEGER PRIMARY KEY AUTOINCREMENT,
    parliamentary_period TEXT,
    parliamentary_session TEXT,
    parliamentary_sitting TEXT,
    sitting_date TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS speeches (
    speech_id INTEGER PRIMARY KEY AUTOINCREMENT,
    member_id INTEGER,
    sitting_id INTEGER,
    party_id INTEGER,
    speech_text TEXT,
    FOREIGN KEY(member_id) REFERENCES members(member_id),
    FOREIGN KEY(sitting_id) REFERENCES sittings(sitting_id),
    FOREIGN KEY(party_id) REFERENCES parties(party_id)
)
""")
conn.commit()

# --- Φόρτωση CSV σε chunks ---
chunksize = 5000
reader = pd.read_csv(
    csv_path,
    encoding="utf-8",
    chunksize=chunksize,
    dtype=str,
    usecols=[
        "member_name", "political_party", "government", "member_region",
        "roles", "member_gender", "parliamentary_period", "parliamentary_session",
        "parliamentary_sitting", "sitting_date", "speech"
    ]
)

# --- Dictionaries για αποφυγή διπλοτύπων ---
member_map = {}
party_map = {}
sitting_map = {}

for i, chunk in enumerate(reader, start=1):
    for idx, row in chunk.iterrows():
        # Members
        m_key = (row["member_name"], row["member_region"], row["member_gender"], row["roles"])
        if m_key not in member_map:
            cur.execute(
                "INSERT INTO members (member_name, member_region, member_gender, roles) VALUES (?, ?, ?, ?)",
                m_key
            )
            member_map[m_key] = cur.lastrowid
        member_id = member_map[m_key]

        # Parties
        p_key = (row["political_party"], row["government"])
        if p_key not in party_map:
            cur.execute(
                "INSERT INTO parties (party_name, government) VALUES (?, ?)",
                p_key
            )
            party_map[p_key] = cur.lastrowid
        party_id = party_map[p_key]

        # Sittings
        s_key = (row["parliamentary_period"], row["parliamentary_session"],
                 row["parliamentary_sitting"], row["sitting_date"])
        if s_key not in sitting_map:
            cur.execute(
                "INSERT INTO sittings (parliamentary_period, parliamentary_session, parliamentary_sitting, sitting_date) VALUES (?, ?, ?, ?)",
                s_key
            )
            sitting_map[s_key] = cur.lastrowid
        sitting_id = sitting_map[s_key]

        # Speeches
        cur.execute(
            "INSERT INTO speeches (member_id, sitting_id, party_id, speech_text) VALUES (?, ?, ?, ?)",
            (member_id, sitting_id, party_id, row["speech"])
        )

    conn.commit()
    print(f"✅ Φορτώθηκε chunk {i} ({len(chunk)} γραμμές)")

conn.close()
print("🎉 Η βάση δεδομένων speeches.db δημιουργήθηκε επιτυχώς με normalized πίνακες!")