print("[DEBUG app.py] Προσπάθεια εισαγωγής βιβλιοθηκών...")
import sys
import os
print("[DEBUG app.py] ...sys, os")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
print("[DEBUG app.py] ...sys.path updated")
from flask import Flask, render_template, request, jsonify
print("[DEBUG app.py] ...Flask")
import time
print("[DEBUG app.py] ...time")
from app.services.database import (
    get_speech_text_and_meta, get_speeches_by_filter, get_all_members,
    get_speeches_by_party, get_all_parties, get_speeches_by_member,
    get_parties_for_member, get_members_for_party,
    get_top_similarities, get_similarity_stats, get_top_clusters,
    get_cluster_stats, get_lsi_topics, get_lsi_topics_pca,
    get_party_similarity_data, get_clusters_pca, get_temporal_evolution,
    get_top_inconsistencies, get_top_consistent, get_inconsistency_stats,
    get_member_inconsistency_details
)
from app.services.search_service import search_bm25, get_query_stems
from app.utils.preprocessing import extract_keywords, extract_keywords_from_texts, text_contains_stem, calculate_relevance_score
from app.utils.highlighting import (
    highlight_text_with_stemming, highlight_text_with_colors,
    highlight_text_with_ranked_stems, highlight_text_with_ranked_words
)
print("[DEBUG app.py] ...search")
# DEFERRED IMPORT: from search_engine.core.hybrid_searcher import get_hybrid_searcher
from datetime import datetime
print("[DEBUG app.py] ...datetime")
import pickle
print("[DEBUG app.py] ...pickle")
import sqlite3
print("[DEBUG app.py] ...sqlite3")
import re
print("[DEBUG app.py] ...re")
from markupsafe import Markup, escape
print("[DEBUG app.py] ...markupsafe")
print("[DEBUG app.py] Όλες οι εισαγωγές ολοκληρώθηκαν.")

app = Flask(__name__)
print("[DEBUG app.py] Η εφαρμογή Flask δημιουργήθηκε.")

# ΣΗΜΕΙΩΣΗ: Χρησιμοποιούμε BM25 index για γρήγορη αναζήτηση
# Το BM25 index φορτώνεται μία φορά και χρησιμοποιείται για όλες τις αναζητήσεις
# Πολύ πιο γρήγορο από SQL LIKE queries!

# --- Custom Jinja2 Filters ---
@app.template_filter('nl2br')
def nl2br(value):
    """Converts newlines in a string to HTML <br> tags."""
    if isinstance(value, Markup):
        # Το value είναι ήδη HTML markup (από highlighting), μόνο replace τα newlines
        return Markup(value.replace('\n', '<br>\n'))
    else:
        # Escape για ασφάλεια και μετά replace
        return Markup(escape(value).replace('\n', '<br>\n'))

@app.template_filter('format_number')
def format_number(value):
    """Formats a number with thousand separators."""
    try:
        return "{:,}".format(int(value))
    except (ValueError, TypeError):
        return value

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

@app.route('/')
def home():
    # Παίρνουμε τις λίστες members και parties για τα φίλτρα
    all_members = get_all_members()
    all_parties = get_all_parties()
    return render_template('index.html', all_members=all_members, all_parties=all_parties)

@app.route('/search')
def search_route():
    query = request.args.get('q', '')
    speaker = request.args.get('speaker', '')
    party = request.args.get('party', '')
    year_from = request.args.get('year_from')
    year_to = request.args.get('year_to')

    # Fix: Μετατροπή string "None" σε κενό (από buggy URL construction)
    if speaker == 'None':
        speaker = ''
    if party == 'None':
        party = ''
    sort_order = request.args.get('sort')
    keyword_words = request.args.get('keyword_words', '')  # Legacy: λίστα λέξεων για colorful highlighting
    keyword_words_ranked = request.args.get('keyword_words_ranked', '')  # Νέο: ranked words (top-3 από το stem)
    keyword_stems_ranked = request.args.get('keyword_stems_ranked', '')  # Νέο: ranked stems (top-30 stems)

    print(f"[DEBUG SEARCH] query='{query}', speaker='{speaker}', party='{party}', year_from={year_from}, year_to={year_to}")

    start_time = time.time()

    # Μεταβλητή για τα stems που θα χρησιμοποιήσουμε στο highlighting
    keyword_stems_for_highlighting = None

    # BM25 SEARCH: Χρησιμοποιεί pre-built index - ΠΟΛΥ γρήγορο!
    if query:
        # Παίρνουμε τα stems για highlighting
        keyword_stems_for_highlighting = get_query_stems(query)
        print(f"[DEBUG SEARCH] Query stems: {keyword_stems_for_highlighting[:5] if keyword_stems_for_highlighting else []}...")

        # BM25 search - ΠΟΛΥ πιο γρήγορο από SQL LIKE!
        initial_results = search_bm25(
            query=query,
            top_k=100,
            year_from=year_from,
            year_to=year_to,
            speaker=speaker if speaker else None,
            party=party if party else None
        )
        print(f"[DEBUG SEARCH] BM25 search returned {len(initial_results) if initial_results else 0} results")

        if initial_results:
            print(f"[DEBUG SEARCH] Top result score: {initial_results[0].get('_relevance_score', 0):.2f}")

    elif speaker or party or year_from or year_to:
        # Μόνο φίλτρα χωρίς query - φέρνουμε με limit
        initial_results = get_speeches_by_filter(speaker, year_from, year_to, party=party, limit=500)
        print(f"[DEBUG SEARCH] Filter-only search: {len(initial_results)} results")
    else:
        # Κανένα query ή φίλτρο - άδεια σελίδα
        initial_results = []
        print(f"[DEBUG SEARCH] No query or filters - showing empty search page")

    # Τα φίλτρα έχουν ήδη εφαρμοστεί από το BM25 search
    # Απλά κάνουμε highlighting στα αποτελέσματα
    filtered_results = []
    if initial_results:
        for res in initial_results:
            # Highlighting των λέξεων αναζήτησης
            # ΠΡΟΤΕΡΑΙΟΤΗΤΑ: 1) ranked words 2) ranked stems 3) stems από search 4) query words
            if 'speech_text' in res:
                if keyword_words_ranked:
                    # ΥΨΗΛΗ ΠΡΟΤΕΡΑΙΟΤΗΤΑ: ranked words - δείχνει top-3 λέξεις από το συγκεκριμένο stem
                    res['speech_text'] = highlight_text_with_ranked_words(res['speech_text'], keyword_words_ranked)
                elif keyword_stems_ranked:
                    # ΜΕΣΑΙΑ ΠΡΟΤΕΡΑΙΟΤΗΤΑ: ranked stems - δείχνει όλα τα top-30 stems
                    res['speech_text'] = highlight_text_with_ranked_stems(res['speech_text'], keyword_stems_ranked)
                elif keyword_words:
                    # Legacy: χρησιμοποιούμε colorful highlighting
                    words_list = [w.strip() for w in keyword_words.split(',') if w.strip()]
                    res['speech_text'] = highlight_text_with_colors(res['speech_text'], words_list)
                elif keyword_stems_for_highlighting:
                    # Χρησιμοποιούμε τα stems από το search για colorful highlighting
                    stems_with_ranks = ','.join([f"{stem}:{i}" for i, stem in enumerate(keyword_stems_for_highlighting)])
                    res['speech_text'] = highlight_text_with_ranked_stems(res['speech_text'], stems_with_ranks)
                elif query:
                    # Fallback: colorful highlighting με stemming για ΟΛΕΣ τις λέξεις του query
                    query_words = query.split()
                    res['speech_text'] = highlight_text_with_colors(res['speech_text'], query_words)

            filtered_results.append(res)

    print(f"[DEBUG SEARCH] After filtering: {len(filtered_results)} results")
    if len(filtered_results) > 0:
        print(f"[DEBUG SEARCH] Sample result: member={filtered_results[0].get('member_name')}, party={filtered_results[0].get('party_name')}")

    # Ταξινόμηση αν έχει ζητηθεί
    if sort_order == 'latest':
        filtered_results.sort(key=lambda x: x['sitting_date'], reverse=True)

    end_time = time.time()
    search_time = round(end_time - start_time, 2)

    # Παίρνουμε τις λίστες βουλευτών και κομμάτων για τα φίλτρα
    # Αν υπάρχει επιλεγμένος βουλευτής/κόμμα, φιλτράρουμε το άλλο dropdown
    all_members = get_all_members()
    all_parties = get_all_parties()

    # Filtered lists για τα dropdowns
    # Αν υπάρχει επιλεγμένος βουλευτής → φιλτράρουμε τα κόμματα
    if speaker:
        display_parties = get_parties_for_member(speaker)
    else:
        display_parties = all_parties

    # Αν υπάρχει επιλεγμένο κόμμα → φιλτράρουμε τους βουλευτές
    if party:
        display_members = get_members_for_party(party)
    else:
        display_members = all_members

    return render_template('results.html', results=filtered_results, query=query, keyword_words=keyword_words, keyword_words_ranked=keyword_words_ranked, keyword_stems_ranked=keyword_stems_ranked, speaker=speaker, party=party, year_from=year_from, year_to=year_to, result_count=len(filtered_results), search_time=search_time, all_members=all_members, all_parties=all_parties, display_members=display_members, display_parties=display_parties)

@app.route('/speech/<int:speech_id>')
def speech_detail(speech_id):
    """Εμφανίζει ολόκληρη την ομιλία και τα metadata της."""
    query = request.args.get('q', '') # Παίρνουμε το query για highlighting
    keyword_words = request.args.get('keyword_words', '')  # Legacy: λίστα λέξεων για colorful highlighting
    keyword_words_ranked = request.args.get('keyword_words_ranked', '')  # Νέο: ranked words (top-3 από το stem)
    keyword_stems_ranked = request.args.get('keyword_stems_ranked', '')  # Νέο: ranked stems (top-30 stems)
    speech_data = get_speech_text_and_meta(speech_id)

    if speech_data:
        # ΚΡΙΣΙΜΟ: Κρατάμε το original κείμενο ΠΡΙΝ το highlighting για keyword extraction
        original_text = speech_data['speech_text']

        # Υπολογισμός νέων πληροφοριών από το ORIGINAL κείμενο
        word_count = len(original_text.split())
        reading_time = round(word_count / 200) # Μέσος όρος 200 λέξεις/λεπτό
        if reading_time < 1:
            reading_time = 1 # Ελάχιστος χρόνος 1 λεπτό

        # Εξαγωγή keywords από το ORIGINAL (non-highlighted) κείμενο
        keywords = extract_keywords(original_text)

        # Highlighting (μετά το keyword extraction)
        # ΠΡΟΤΕΡΑΙΟΤΗΤΑ: 1) ranked words (top-3 από stem) 2) ranked stems (all stems) 3) query stems 4) legacy
        if keyword_words_ranked:
            # ΥΨΗΛΗ ΠΡΟΤΕΡΑΙΟΤΗΤΑ: ranked words - δείχνει top-3 λέξεις από το συγκεκριμένο stem
            speech_data['speech_text'] = highlight_text_with_ranked_words(speech_data['speech_text'], keyword_words_ranked)
        elif keyword_stems_ranked:
            # ΜΕΣΑΙΑ ΠΡΟΤΕΡΑΙΟΤΗΤΑ: ranked stems - δείχνει όλα τα top-30 stems
            speech_data['speech_text'] = highlight_text_with_ranked_stems(speech_data['speech_text'], keyword_stems_ranked)
        elif keyword_words:
            # Legacy: χρησιμοποιούμε colorful highlighting
            words_list = [w.strip() for w in keyword_words.split(',') if w.strip()]
            speech_data['speech_text'] = highlight_text_with_colors(speech_data['speech_text'], words_list)
        elif query:
            # Fallback: υπολογίζουμε τα stems από το query και χρησιμοποιούμε ranked stems
            # Αυτό είναι ίδιο με τη λογική του search route για συνέπεια
            query_stems = get_query_stems(query)
            if query_stems:
                stems_with_ranks = ','.join([f"{stem}:{i}" for i, stem in enumerate(query_stems)])
                speech_data['speech_text'] = highlight_text_with_ranked_stems(speech_data['speech_text'], stems_with_ranks)
            else:
                # Ultimate fallback αν δεν βρεθούν stems
                query_words = query.split()
                speech_data['speech_text'] = highlight_text_with_stemming(speech_data['speech_text'], query_words)

        # Περνάμε τα πάντα στο template
        return render_template('speech.html', speech=speech_data, query=query, keyword_words=keyword_words, keyword_words_ranked=keyword_words_ranked, keyword_stems_ranked=keyword_stems_ranked, word_count=word_count, reading_time=reading_time, keywords=keywords)
    else:
        return "Speech not found", 404

@app.route('/analytics', methods=['GET'])
def analytics():
    """Σελίδα για ανάλυση τάσεων keywords και advanced insights."""
    all_members = get_all_members()
    all_parties = get_all_parties()
    results = None

    # Determine which tab is active
    tab = request.args.get('tab', 'trends')  # Default to trends tab

    # Χρησιμοποιούμε GET parameters αντί για POST
    # Μετατροπή empty strings σε None για τα year fields
    year_from = request.args.get('year_from')
    year_to = request.args.get('year_to')
    year_from = year_from if year_from and year_from.strip() else None
    year_to = year_to if year_to and year_to.strip() else None

    speeches = []
    entity_name = None
    analysis_type = None

    # Determine analysis type
    analyze_type = request.args.get('analyze_type')  # 'member' ή 'party'

    if analyze_type == 'member':
        member_name = request.args.get('member_name')
        if member_name and member_name.strip():
            speeches = get_speeches_by_member(member_name, year_from, year_to)
            entity_name = member_name
            analysis_type = "Βουλευτή"
    elif analyze_type == 'party':
        party_name = request.args.get('party_name')
        if party_name and party_name.strip():
            speeches = get_speeches_by_party(party_name, year_from, year_to)
            entity_name = party_name
            analysis_type = "Κόμματος"

    # Επεξεργασία speeches (για και τα δύο: member και party)
    print(f"[DEBUG] Speeches found: {len(speeches)}")

    if speeches:
        # Group speeches by year
        speeches_by_year = {}
        for speech in speeches:
            try:
                # Δοκιμή πολλαπλών date formats
                date_str = speech['sitting_date']
                year = None

                # Format 1: YYYY-MM-DD
                try:
                    year = datetime.strptime(date_str, '%Y-%m-%d').year
                except ValueError:
                    pass

                # Format 2: DD/MM/YYYY
                if year is None:
                    try:
                        year = datetime.strptime(date_str, '%d/%m/%Y').year
                    except ValueError:
                        pass

                # Format 3: MM/DD/YYYY
                if year is None:
                    try:
                        year = datetime.strptime(date_str, '%m/%d/%Y').year
                    except ValueError:
                        pass

                if year:
                    if year not in speeches_by_year:
                        speeches_by_year[year] = []
                    speeches_by_year[year].append(speech['speech_text'])
                else:
                    print(f"[DEBUG] Could not parse date: {date_str}")

            except (TypeError, AttributeError) as e:
                print(f"[DEBUG] Error processing speech: {e}")
                continue

        print(f"[DEBUG] Speeches grouped by year: {list(speeches_by_year.keys())}")

        # Φιλτράρουμε τα έτη βάσει των ορίων (αν υπάρχουν)
        year_from_int = int(year_from) if year_from else None
        year_to_int = int(year_to) if year_to else None

        filtered_speeches_by_year = {}
        for year, texts in speeches_by_year.items():
            # Ελέγχουμε αν το έτος είναι μέσα στα όρια
            if year_from_int and year < year_from_int:
                continue
            if year_to_int and year > year_to_int:
                continue
            filtered_speeches_by_year[year] = texts

        print(f"[DEBUG] Years after filtering: {list(filtered_speeches_by_year.keys())}")

        # Extract keywords for OVERALL period (filtered years only)
        # Χρησιμοποιούμε batch processing για να αποφύγουμε MemoryError
        all_texts = []
        for texts in filtered_speeches_by_year.values():
            all_texts.extend(texts)
        print(f"[DEBUG] Total texts to process: {len(all_texts)}")
        overall_keywords = extract_keywords_from_texts(all_texts, top_n=30, batch_size=1000)
        print(f"[DEBUG] Overall keywords: {len(overall_keywords)} extracted")

        # Extract keywords for each year (only filtered years)
        trends = {}
        for year, texts in sorted(filtered_speeches_by_year.items()):
            print(f"[DEBUG] Processing year {year} with {len(texts)} texts")
            # Χρησιμοποιούμε batch processing και για τα yearly trends
            keywords = extract_keywords_from_texts(texts, top_n=20, batch_size=1000)
            print(f"[DEBUG] Year {year}: {len(keywords)} keywords extracted")
            if keywords:
                # Νέο format: [stem, [words], count]
                trends[year] = keywords
                print(f"[DEBUG] Year {year} keywords sample: {trends[year][:3]}")

        print(f"[DEBUG] Total trends years: {len(trends)}")

        if trends or overall_keywords:
            results = {
                'entity_name': entity_name,
                'analysis_type': analysis_type,
                'overall_keywords': overall_keywords,  # Νέο format: [stem, [words], count]
                'trends': trends, # Dict[year, list_of_keywords]
                'year_from': year_from,
                'year_to': year_to,
                'total_speeches': len(speeches)
            }
        else:
            print("[DEBUG] No trends generated despite having speeches")
    else:
        print(f"[DEBUG] No speeches found for {entity_name}")

    # Fetch insights data for the other tabs
    k = request.args.get('k', 10, type=int)  # Top-k για similarities
    n_clusters = request.args.get('n_clusters', 100, type=int)  # Δείχνει όλα τα clusters (default 100)
    n_topics = request.args.get('n_topics', 10, type=int)  # Top-N LSI topics
    k_inconsistency = request.args.get('k_inconsistency', 10, type=int)  # Top-k inconsistencies

    # Initialize default values for insights
    similarities = []
    similarity_stats = {}
    clusters = []
    cluster_stats = {}
    lsi_topics = []
    inconsistencies = []
    consistencies = []
    inconsistency_stats = {}

    # Only fetch insights data if we're not on the trends tab (to improve performance)
    # Or fetch always if you want the data to be available immediately
    try:
        # Member similarities
        similarities = get_top_similarities(k=k)
        similarity_stats = get_similarity_stats()

        # Clustering
        clusters = get_top_clusters(n=n_clusters)
        cluster_stats = get_cluster_stats()

        # LSI topics
        lsi_topics = get_lsi_topics(n=n_topics)

        # Inconsistency analysis
        inconsistencies = get_top_inconsistencies(k=k_inconsistency)
        consistencies = get_top_consistent(k=k_inconsistency)
        inconsistency_stats = get_inconsistency_stats()
    except Exception as e:
        print(f"[ERROR] Failed to fetch insights data: {e}")
        import traceback
        traceback.print_exc()

    return render_template('analytics.html',
                         members=all_members,
                         parties=all_parties,
                         results=results,
                         tab=tab,
                         similarities=similarities,
                         similarity_stats=similarity_stats,
                         clusters=clusters,
                         cluster_stats=cluster_stats,
                         lsi_topics=lsi_topics,
                         inconsistencies=inconsistencies,
                         consistencies=consistencies,
                         inconsistency_stats=inconsistency_stats)

@app.route('/insights')
def insights():
    """Redirect to analytics page (insights are now integrated into analytics)."""
    from flask import redirect, url_for
    # Get the tab parameter if provided, default to similarities
    tab = request.args.get('tab', 'similarities')
    return redirect(url_for('analytics', tab=tab))

@app.route('/member-inconsistency/<path:member_name>')
def member_inconsistency(member_name):
    """Σελίδα λεπτομερειών ασυνέπειας για έναν βουλευτή."""
    try:
        data = get_member_inconsistency_details(member_name)

        if not data:
            return render_template('member_inconsistency.html',
                                 error=f"Δεν βρέθηκαν δεδομένα για τον βουλευτή '{member_name}'")

        return render_template('member_inconsistency.html', data=data)
    except Exception as e:
        print(f"[ERROR] Member inconsistency route error: {e}")
        import traceback
        traceback.print_exc()
        return render_template('member_inconsistency.html',
                             error=str(e))

@app.route('/api/search')
def api_search_route():
    query = request.args.get('q', '')
    speaker = request.args.get('speaker', '')
    party = request.args.get('party', '')
    year_from = request.args.get('year_from')
    year_to = request.args.get('year_to')
    sort_order = request.args.get('sort')

    start_time = time.time()

    if query:
        # Χρησιμοποιούμε BM25 search - πολύ γρήγορο!
        results = search_bm25(
            query=query,
            top_k=100,
            year_from=year_from,
            year_to=year_to,
            speaker=speaker if speaker else None,
            party=party if party else None
        )
        if results is None:
            results = []
    else:
        results = get_speeches_by_filter(speaker, year_from, year_to, party=party, limit=500)

    if sort_order == 'latest':
        results.sort(key=lambda x: x['sitting_date'], reverse=True)

    end_time = time.time()
    search_time = round(end_time - start_time, 2)

    return jsonify({
        'results': results,
        'query': query,
        'result_count': len(results),
        'search_time': search_time
    })


@app.route('/api/lsi-topics-pca')
def api_lsi_topics_pca():
    """
    API endpoint για LSI topics με PCA coordinates.
    Επιστρέφει JSON data για 2D scatter plot visualization.
    """
    try:
        n = request.args.get('n', 10, type=int)
        topics = get_lsi_topics_pca(n=n)
        return jsonify({
            'topics': topics,
            'count': len(topics)
        })
    except Exception as e:
        print(f"[ERROR] LSI topics PCA API error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'topics': [],
            'count': 0
        }), 500


@app.route('/api/party-similarity')
def api_party_similarity():
    """
    API endpoint για party similarity data.
    Επιστρέφει JSON με parties (PCA coordinates) και similarities.
    """
    try:
        data = get_party_similarity_data()
        return jsonify(data)
    except Exception as e:
        print(f"[ERROR] Party similarity API error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'parties': [],
            'similarities': []
        }), 500


@app.route('/api/clusters-pca')
def api_clusters_pca():
    """
    API endpoint για clusters με PCA coordinates.
    Επιστρέφει JSON data για 2D scatter plot visualization.
    """
    try:
        clusters = get_clusters_pca()
        return jsonify({
            'clusters': clusters,
            'count': len(clusters)
        })
    except Exception as e:
        print(f"[ERROR] Clusters PCA API error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'clusters': [],
            'count': 0
        }), 500


@app.route('/api/temporal-evolution')
def api_temporal_evolution():
    """
    API endpoint για temporal evolution data.
    Επιστρέφει χρονική εξέλιξη LSI components για βουλευτή ή κόμμα.

    Query params:
        - name: Όνομα βουλευτή ή κόμματος
        - type: 'member' ή 'party' (default: 'member')
    """
    entity_name = request.args.get('name')
    entity_type = request.args.get('type', 'member')  # 'member' or 'party'

    if not entity_name:
        return jsonify({
            'error': 'Missing required parameter: name',
            'data': []
        }), 400

    try:
        data = get_temporal_evolution(entity_name, entity_type)

        if data is None or len(data) == 0:
            return jsonify({
                'error': 'No temporal data found',
                'data': [],
                'entity': entity_name,
                'type': entity_type
            }), 404

        return jsonify({
            'data': data,
            'entity': entity_name,
            'type': entity_type,
            'count': len(data)
        })
    except Exception as e:
        print(f"[ERROR] Temporal evolution API error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'data': []
        }), 500


@app.route('/api/parties-for-member')
def api_parties_for_member():
    """Επιστρέφει τα κόμματα στα οποία ανήκε ένας βουλευτής."""
    member_name = request.args.get('member')
    if not member_name:
        return jsonify({'parties': get_all_parties()})
    parties = get_parties_for_member(member_name)
    return jsonify({'parties': parties})


@app.route('/api/members-for-party')
def api_members_for_party():
    """Επιστρέφει τους βουλευτές που ανήκαν σε ένα κόμμα."""
    party_name = request.args.get('party')
    if not party_name:
        return jsonify({'members': get_all_members()})
    members = get_members_for_party(party_name)
    return jsonify({'members': members})


if __name__ == '__main__':
    # Debug mode: Auto-reload όταν αλλάζεις Python αρχεία
    app.run(debug=True, use_reloader=True)

