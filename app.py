from flask import Flask, render_template, request
import time
from search import search as bm25_search, get_speech_text_and_meta, get_speeches_by_filter, extract_keywords, get_all_members, get_speeches_by_member, get_all_parties, get_speeches_by_party
from datetime import datetime
import pickle
import os
import sqlite3
import re
from markupsafe import Markup, escape

app = Flask(__name__)

# --- Custom Jinja2 Filter ---
@app.template_filter('nl2br')
def nl2br(value):
    """Converts newlines in a string to HTML <br> tags."""
    # Χρησιμοποιούμε το escape για ασφάλεια και το Markup για να επιτρέψουμε το <br>
    return Markup(escape(value).replace('\n', '<br>\n'))

@app.context_processor
def inject_party_logos():
    """Κάνει τα λογότυπα διαθέσιμα σε όλα τα templates."""
    PARTY_LOGOS = {
        'ΝΕΑ ΔΗΜΟΚΡΑΤΙΑ': 'nd.png',
        'ΠΑΝΕΛΛΗΝΙΟ ΣΟΣΙΑΛΙΣΤΙΚΟ ΚΙΝΗΜΑ': 'pasok.png',
        'ΣΥΝΑΣΠΙΣΜΟΣ ΤΗΣ ΑΡΙΣΤΕΡΑΣ ΤΩΝ ΚΙΝΗΜΑΤΩΝ ΚΑΙ ΤΗΣ ΟΙΚΟΛΟΓΙΑΣ': 'syn.png',
        'ΚΟΜΜΟΥΝΙΣΤΙΚΟ ΚΟΜΜΑ ΕΛΛΑΔΑΣ': 'kke.png',
        'ΣΥΡΙΖΑ - ΕΝΩΤΙΚΟ ΚΟΙΝΩΝΙΚΟ ΜΕΤΩΠΟ': 'syriza.png',
        'ΛΑΪΚΟΣ ΟΡΘΟΔΟΞΟΣ ΣΥΝΑΓΕΡΜΟΣ': 'laos.png',
        'ΠΟΛΙΤΙΚΗ ΑΝΟΙΞΗ': 'polan.png',
        'ΔΗΜΟΚΡΑΤΙΚΗ ΑΝΑΝΕΩΣΗ': 'diana.png',
        'ΑΝΕΞΑΡΤΗΤΟΙ ΔΗΜΟΚΡΑΤΙΚΟΙ ΒΟΥΛΕΥΤΕΣ': 'independent.png',
        'ΑΝΕΞΑΡΤΗΤΟΙ': 'independent.png'
    }
    return dict(PARTY_LOGOS=PARTY_LOGOS)

# Φόρτωση των metadata για να μπορούμε να φιλτράρουμε χωρίς query
project_root = os.path.dirname(os.path.abspath(__file__))
index_dir = os.path.join(project_root, 'search_index')
with open(os.path.join(index_dir, 'metadata.pkl'), 'rb') as f:
    all_metadata = pickle.load(f)
with open(os.path.join(index_dir, 'speech_ids.pkl'), 'rb') as f:
    all_speech_ids = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search')
def search_route():
    query = request.args.get('q', '')
    speaker = request.args.get('speaker', '')
    year_from = request.args.get('year_from')
    year_to = request.args.get('year_to')
    sort_order = request.args.get('sort')
    
    start_time = time.time()
    
    # Αν υπάρχει query, εκτελούμε αναζήτηση BM25.
    # Αλλιώς, παίρνουμε όλα τα metadata για να τα φιλτράρουμε.
    if query:
        initial_results = bm25_search(query, top_k=500)
    else:
        # Αν δεν υπάρχει query, παίρνουμε τα αποτελέσματα απευθείας από τη βάση με βάση τα φίλτρα
        initial_results = get_speeches_by_filter(speaker, year_from, year_to)
    
    # Εφαρμόζουμε τα φίλτρα στα αποτελέσματα (είτε από search είτε από όλα τα metadata)
    filtered_results = []
    if initial_results:
        # Αν η αρχική αναζήτηση έγινε χωρίς query, τα φίλτρα έχουν ήδη εφαρμοστεί.
        if not query:
            filtered_results = initial_results
        else:
            # Αλλιώς, εφαρμόζουμε τα φίλτρα στα αποτελέσματα του BM25
            for res in initial_results:
                # Φίλτρο ομιλητή (case-insensitive)
                if speaker and speaker.lower() not in res['member_name'].lower():
                    continue
                
                # Φίλτρα ημερομηνίας
                try:
                    sitting_date = datetime.strptime(res['sitting_date'], '%Y-%m-%d')
                    if year_from and sitting_date.year < int(year_from):
                        continue
                    if year_to and sitting_date.year > int(year_to):
                        continue
                except (ValueError, TypeError):
                    pass # Αγνοούμε αν η ημερομηνία είναι άκυρη ή το έτος δεν είναι αριθμός
                
                filtered_results.append(res)

    # Ταξινόμηση αν έχει ζητηθεί
    if sort_order == 'latest':
        filtered_results.sort(key=lambda x: x['sitting_date'], reverse=True)

    end_time = time.time()
    search_time = round(end_time - start_time, 2)

    return render_template('results.html', results=filtered_results, query=query, result_count=len(filtered_results), search_time=search_time)

@app.route('/speech/<int:speech_id>')
def speech_detail(speech_id):
    """Εμφανίζει ολόκληρη την ομιλία και τα metadata της."""
    query = request.args.get('q', '') # Παίρνουμε το query για highlighting
    speech_data = get_speech_text_and_meta(speech_id)
    
    if speech_data:
        # Αν υπάρχει query, κάνουμε highlighting
        highlighted_text = speech_data['speech_text']
        if query:
            # Χωρίζουμε το query σε λέξεις και κάνουμε highlight κάθε μία
            query_words = query.split()
            for word in query_words:
                # Χρησιμοποιούμε regex για case-insensitive αντικατάσταση
                highlighted_text = re.sub(f'({re.escape(word)})', r'<mark>\1</mark>', highlighted_text, flags=re.IGNORECASE)
        
        speech_data['speech_text'] = highlighted_text

        # Υπολογισμός νέων πληροφοριών
        word_count = len(speech_data['speech_text'].split())
        reading_time = round(word_count / 200) # Μέσος όρος 200 λέξεις/λεπτό
        if reading_time < 1:
            reading_time = 1 # Ελάχιστος χρόνος 1 λεπτό

        # Εξαγωγή keywords από το original (non-highlighted) κείμενο
        keywords = extract_keywords(speech_data['speech_text'])

        # Περνάμε τα πάντα στο template
        return render_template('speech.html', speech=speech_data, query=query, word_count=word_count, reading_time=reading_time, keywords=keywords)
    else:
        return "Speech not found", 404

@app.route('/analytics', methods=['GET', 'POST'])
def analytics():
    """Σελίδα για ανάλυση keywords ανά βουλευτή/κόμμα."""
    all_members = get_all_members() # Παίρνουμε λίστα βουλευτών
    all_parties = get_all_parties() # Παίρνουμε λίστα κομμάτων
    results = None
    
    if request.method == 'POST':
        # Παίρνουμε τα κοινά πεδία
        year_from = request.form.get('year_from')
        year_to = request.form.get('year_to')
        
        # Ελέγχουμε ποιο κουμπί πατήθηκε για να ξέρουμε τι ανάλυση να κάνουμε
        if 'analyze_member' in request.form:
            member_name = request.form.get('member_name') # Παίρνουμε το όνομα
            if member_name: # Εκτελούμε μόνο αν έχει επιλεγεί όνομα
                speeches = get_speeches_by_member(member_name, year_from, year_to)
                entity_name = member_name
        elif 'analyze_party' in request.form:
            party_name = request.form.get('party_name') # Παίρνουμε το όνομα
            if party_name: # Εκτελούμε μόνο αν έχει επιλεγεί κόμμα
                speeches = get_speeches_by_party(party_name, year_from, year_to)
                entity_name = party_name
        else:
            speeches = []
            entity_name = None

        if speeches:
            full_text = " ".join([s['speech_text'] for s in speeches])
            keywords = extract_keywords(full_text, top_n=10)
            results = {
                'entity_name': entity_name, 
                'keywords': keywords,
                'year_from': year_from,
                'year_to': year_to
            }

    # Για GET request, απλά εμφανίζουμε τη σελίδα
    return render_template('analytics.html', members=all_members, parties=all_parties, results=results)


if __name__ == '__main__':
    app.run(debug=True)