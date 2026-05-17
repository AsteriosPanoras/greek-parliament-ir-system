# import spacy
# from spacy.lang.el.examples import sentences 
# import sqlite3
# import pandas as pd

# conn = sqlite3.connect('speeches.db') # συνδεομαι με την βαση δεδομενων
# cursor = conn.cursor()

# cursor.execute(""" SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
# FROM speeches s
# JOIN members m ON s.member_id = m.member_id
# JOIN parties p ON m.party_id = p.party_id
# JOIN sittings sit ON s.sitting_id = sit.sitting_id")



# rows = cursor.fetchall() # φοτωνω ολες τις ομιλιες με τα μεταδεδομενα τους
# conn.close()

# df = pd.DataFrame(rows, columns=['speech_id', 'speech_text', 'member_name', 'party_name', 'sitting_date'])


# nlp = spacy.load("el_core_news_sm")
# doc = nlp(sentences[0])
# print(doc.text)
# for token in doc:
#     # token.text ειναι η λέξη
#     # token.pos_ ειναι το μέρος του λόγου (π.χ. NOUN, VERB)
#     # token.dep_ ειναι η συντακτική εξάρτηση (π.χ. nsubj, obj)
#     print(token.text, token.pos_, token.dep_)


import spacy
import sqlite3
import pandas as pd
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'speeches.db')
csv_output_path = os.path.join(project_root, 'spacy_results.csv')

def process_batch(args):
    """Επεξεργάζεται ένα batch ομιλιών"""
    batch_data, batch_id = args
    
    # Κάθε process φορτώνει το δικό του spaCy model
    nlp = spacy.load("el_core_news_sm", disable=['ner', 'parser'])
    
    results = []
    for row in batch_data:
        speech_id, speech_text, member_name, party_name, sitting_date = row
        
        doc = nlp(speech_text)
        
        for token in doc:
            if (token.is_alpha and not token.is_stop and 
                len(token.text) > 2 and token.pos_ in ['NOUN', 'VERB', 'ADJ']):
                
                results.append({
                    'speech_id': speech_id,
                    'member_name': member_name,
                    'party_name': party_name,
                    'sitting_date': sitting_date,
                    'lemma': token.lemma_,
                    'pos': token.pos_
                })
    
    return results, batch_id

if __name__ == '__main__':
    # --- Φόρτωση δεδομένων ---
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
    SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    JOIN parties p ON s.party_id = p.party_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    """)
    
    # Χωρισμός σε batches
    BATCH_SIZE = 1000
    batches = []
    current_batch = []
    batch_id = 0
    
    for row in cursor:
        current_batch.append(row)
        if len(current_batch) >= BATCH_SIZE:
            batches.append((current_batch, batch_id))
            current_batch = []
            batch_id += 1
    
    if current_batch:
        batches.append((current_batch, batch_id))
    
    conn.close()
    
    print(f"Σύνολο batches: {len(batches)}")
    
    # --- Παράλληλη επεξεργασία ---
    num_processes = cpu_count() - 1
    print(f"Χρήση {num_processes} processes")
    
    all_results = []
    
    with Pool(processes=num_processes) as pool:
        for results, bid in tqdm(pool.imap_unordered(process_batch, batches), 
                                  total=len(batches), 
                                  desc="Processing batches"):
            
            # Αποθήκευση κάθε batch αμέσως
            df = pd.DataFrame(results)
            df.to_csv(csv_output_path, 
                     mode='a', 
                     header=(bid == 0),
                     index=False,
                     encoding='utf-8-sig')
            
            # Καθαρισμός
            del results, df
    
    print("\n✓✓✓ Ολοκληρώθηκε!")
