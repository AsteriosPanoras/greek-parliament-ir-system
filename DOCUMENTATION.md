# Τεχνική Αναφορά - Ομιλίες Ελληνικού Κοινοβουλίου

**Μέλη Ομάδας:**
- Αστέριος Πανώρας, 4345
- Γρηγόρης Κωστίλης, 4408

**Εργασία Ανάκτησης Πληροφορίας - Χειμερινό Εξάμηνο 2025-2026**

---

## Περιεχόμενα

1. [Γενικά για την Εφαρμογή](#1-γενικά-για-την-εφαρμογή)
2. [Πώς τρέχει](#2-πώς-τρέχει)
3. [Ερώτημα 1 - Αναζήτηση](#3-ερώτημα-1---αναζήτηση)
4. [Ερώτημα 2 - Keywords](#4-ερώτημα-2---keywords)
5. [Ερώτημα 3 - Ομοιότητες](#5-ερώτημα-3---ομοιότητες)
6. [Ερώτημα 4 - LSI](#6-ερώτημα-4---lsi)
7. [Ερώτημα 5 - Clustering](#7-ερώτημα-5---clustering)
8. [Ερώτημα 6 - Ανάλυση Ασυνέπειας](#8-ερώτημα-6---ανάλυση-ασυνέπειας)
9. [Τεχνικά Στοιχεία](#9-τεχνικά-στοιχεία)

---

## 1. Γενικά για την Εφαρμογή

Φτιάξαμε μια web εφαρμογή που επιτρέπει αναζήτηση και ανάλυση στις ομιλίες της Βουλής. Το dataset είναι αρκετά μεγάλο - περίπου 1.3 εκατομμύρια ομιλίες από το 1989 μέχρι το 2020.

**Dataset:** https://github.com/iMEdD-Lab/Greek_Parliament_Proceedings

Βασικά νούμερα:
- 1.280.918 ομιλίες
- 5.355 συνεδριάσεις
- ~2.3 GB text
- Περίοδος: Ιούλιος 1989 - Ιούλιος 2020

Η εφαρμογή είναι σε Flask (Python) με SQLite database. Για το frontend χρησιμοποιήσαμε Bootstrap και Chart.js για τα γραφήματα.

---

## 2. Πώς τρέχει

Για να ξεκινήσει η εφαρμογή:

```bash
python main.py
```

Αυτό κάνει τα εξής:
1. Φορτώνει τα CSV στη βάση (αν είναι η πρώτη φορά)
2. Τρέχει τα analysis scripts
3. Ανοίγει τον server στο http://127.0.0.1:5000

Αν θες να ανοίξεις μόνο το web app χωρίς να ξανατρέξουν τα analysis:
```bash
python start_webapp.py
```

---

## 3. Ερώτημα 1 - Αναζήτηση

### Τι βλέπεις στην Αρχική Σελίδα

Όταν ανοίγεις την εφαρμογή (`/`) βλέπεις:

**Hero Section:**
- **Tech badges:** BM25, LSI, Clustering - οι τεχνολογίες που χρησιμοποιούνται
- **Τίτλος** και σύντομη περιγραφή του dataset
- **Στατιστικά:** 31 χρόνια δεδομένων, 2.3 GB κειμένου, 5.355 συνεδριάσεις

**Search Box:**
- **Search bar** - εκεί γράφεις τι θες να ψάξεις
- **Dropdown "Ομιλητής"** - επιλέγεις συγκεκριμένο βουλευτή (προαιρετικό)
- **Dropdown "Κόμμα"** - επιλέγεις κόμμα (προαιρετικό)
- **Πεδία "Από έτος" / "Έως έτος"** - για χρονικό φιλτράρισμα
- **Info** για Greek Stemming

Τα dropdowns έχουν search μέσα τους (Select2) οπότε μπορείς να γράψεις για να βρεις πιο γρήγορα.

**Dynamic filtering:** Αν επιλέξεις βουλευτή, το dropdown με τα κόμματα φιλτράρεται αυτόματα και δείχνει μόνο τα κόμματα που ανήκε αυτός ο βουλευτής. Το ίδιο και αντίστροφα.

**Τα 6 Ερωτήματα:** Feature cards που περιγράφουν κάθε ερώτημα της εργασίας με links.

**Τεχνικές Υλοποίησης:** BM25 Ranking, Greek Stemming, TruncatedSVD (LSI).

**Stats Section:** 1.28M ομιλίες, 31 χρόνια, 5.3K συνεδριάσεις, 2.3GB δεδομένα.

**Γρήγορη Πρόσβαση:** Κουμπιά για δημοφιλή θέματα (Οικονομία, Παιδεία, Υγεία, Περιβάλλον, Άμυνα).

### Σελίδα Αποτελεσμάτων

Μετά την αναζήτηση (`/search?q=...`) βλέπεις:

- **Το search bar** πάλι στην κορυφή (με τα φίλτρα) για να κάνεις νέα αναζήτηση
- **Πόσα αποτελέσματα** βρέθηκαν και σε πόσο χρόνο
- **Λίστα με τις ομιλίες** - κάθε κάρτα δείχνει:
  - Όνομα ομιλητή και ημερομηνία
  - Απόσπασμα από την ομιλία με **highlighting** στις λέξεις που ταιριάζουν
  - Κόμμα (με λογότυπο αν υπάρχει)

Τα χρώματα στο highlighting:
- Κίτρινο = 1η πιο συχνή λέξη
- Πορτοκαλί = 2η πιο συχνή
- Κόκκινο = 3η
- Γαλάζιο = υπόλοιπες

Αν κάνεις κλικ σε μια ομιλία πας στη σελίδα της.

### Σελίδα Ομιλίας

Στο `/speech/<id>` βλέπεις:

- **Header** με το όνομα του ομιλητή, ημερομηνία, κόμμα
- **Στατιστικά:** αριθμός λέξεων, χρόνος ανάγνωσης
- **Λέξεις-κλειδιά** της ομιλίας (badges)
- **Ολόκληρο το κείμενο** με highlighting αν ήρθες από αναζήτηση

### Πώς δουλεύει τεχνικά

**Pre-built BM25 Index:** Αντί για αργά SQL queries, χρησιμοποιούμε **pre-built BM25 index** που φορτώνεται στη μνήμη. Αυτό κάνει την αναζήτηση πολύ γρήγορη (~100ms αντί για δευτερόλεπτα).

```python
# BM25 scoring - ΠΟΛΥ γρήγορο!
scores = _bm25.get_scores(query_tokens)
top_indices = np.argsort(scores)[::-1]
```

**Preprocessing:** Κάθε query γίνεται:
1. Lowercase
2. Αφαίρεση τόνων (για consistent matching)
3. Αφαίρεση stopwords
4. Stemming με PyStemmer (Snowball για ελληνικά)

Παράδειγμα: "οικονομία" → "οικονομ" → βρίσκει και "οικονομικός", "οικονομίας" κλπ.

**BM25 Scoring:** Probabilistic ranking function:
- TF saturation: πολλές επαναλήψεις δεν βοηθάνε τόσο
- IDF: σπάνιες λέξεις έχουν μεγαλύτερο βάρος
- Document length normalization: penalty για μεγάλα documents

**Filtering:** Τα φίλτρα (speaker, party, year) εφαρμόζονται μετά το BM25 scoring στα top results.

---

## 4. Ερώτημα 2 - Keywords

### Που το βλέπεις

**Στη σελίδα ομιλίας:** Κάθε ομιλία έχει τα keywords της (badges κάτω από τα metadata).

**Στο Analytics:** Πας `/analytics` και επιλέγεις το tab **"Ανάλυση Τάσεων"**.

### Τι βλέπεις στο tab Ανάλυση Τάσεων

1. **Επιλογή τύπου:** Radio buttons "Βουλευτής" ή "Κόμμα"
2. **Dropdown επιλογής:** Αναλόγως τι επέλεξες, dropdown με βουλευτές ή κόμματα
3. **Χρονικά φίλτρα:** "Από έτος" / "Έως έτος" (προαιρετικά)
4. **Κουμπί "Ανάλυση"**

Μετά την ανάλυση εμφανίζονται:

- **Γράφημα εξέλιξης:** Line chart που δείχνει πώς αλλάζει η θεματολογία στο χρόνο (βασισμένο στα LSI components)
- **Συνολικά Keywords:** Τα top-30 keywords με badges. Δίπλα σε κάθε λέξη φαίνεται πόσες φορές εμφανίστηκε
- **Keywords ανά Έτος:** Expandable sections για κάθε έτος με τα top keywords εκείνης της χρονιάς

**Interactive:**
- Κλικ σε keyword → σε πάει στην αναζήτηση με αυτή τη λέξη
- Κουμπί "Αναζήτηση με Top-30" → αναζήτηση με όλα τα keywords, με χρωματιστό highlighting

### Τεχνικά

Χρησιμοποιούμε TF-IDF scoring για την εξαγωγή keywords:
- **TF (Term Frequency):** Πόσο συχνά εμφανίζεται μια λέξη στο κείμενο
- **IDF (Inverse Document Frequency):** Λέξεις που εμφανίζονται σε λίγα documents παίρνουν υψηλότερο score

Τα keywords αποθηκεύονται ανά βουλευτή στον πίνακα `keywords_per_member`.

---

## 5. Ερώτημα 3 - Ομοιότητες

### Ομοιότητα Βουλευτών

Πας `/analytics` → tab **"Ομοιότητες"**

**Τι βλέπεις:**
- Πίνακας με τα top ζεύγη βουλευτών που έχουν παρόμοιες ομιλίες
- Κάθε γραμμή δείχνει: Βουλευτής 1, Βουλευτής 2, τα κόμματά τους, Similarity Score

Το score είναι 0-1 (1 = ταυτόσημοι).

**Τεχνικά - TF-IDF Keywords Approach:**
1. Χρησιμοποιούμε τα ήδη υπολογισμένα TF-IDF keywords από τον πίνακα `keywords_per_member`
2. Για κάθε βουλευτή, φτιάχνουμε ένα sparse vector με τα keyword scores
3. Υπολογίζουμε **cosine similarity** μεταξύ όλων των ζευγαριών
4. Αποθηκεύουμε όλα τα ζεύγη με ranking για γρήγορα queries

```python
# Cosine similarity μεταξύ TF-IDF vectors
similarity_matrix = cosine_similarity(tfidf_matrix)
```

### Ομοιότητα Κομμάτων (Extra - Δική μας προσθήκη)

**Σημείωση:** Αυτό το feature δεν ζητούνταν στην εκφώνηση. Το υλοποιήσαμε ως επιπλέον ανάλυση για να δείξουμε τη θεματική ομοιότητα μεταξύ κομμάτων.

Πας `/analytics` → tab **"Ομοιότητα Κομμάτων"**

**Τι βλέπεις:**
- **2D Scatter Plot:** Κάθε κουκκίδα είναι ένα κόμμα. Όσο πιο κοντά δύο κόμματα, τόσο πιο παρόμοια θεματολογία. Hover πάνω σε κουκκίδα → όνομα κόμματος και αριθμός ομιλιών
- **Πίνακας Top Similar:** Τα πιο όμοια ζεύγη κομμάτων με scores

**Τεχνικά - LSI Centroids Approach:**
1. Για κάθε κόμμα, υπολογίζουμε το **centroid** (μέσος όρος) όλων των LSI vectors των ομιλιών του
2. Υπολογίζουμε **cosine similarity** μεταξύ των centroids
3. Το 2D plot φτιάχνεται με **PCA** στα centroids για visualization

```python
# Party centroid = mean of LSI vectors
centroid = np.mean(party_lsi_vectors, axis=0)
# Cosine similarity between centroids
similarity_matrix = cosine_similarity(centroids_matrix)
```

---

## 6. Ερώτημα 4 - LSI

### Που το βλέπεις

Πας `/analytics` → tab **"LSI Topics"**

### Τι βλέπεις

- **2D Scatter Plot:** Κάθε σημείο είναι ένα topic. Hover → keywords του topic
- **Πίνακας Topics:** Λίστα με όλα τα topics, το όνομά τους, τα keywords, και το explained variance

### Τι είναι το LSI

Το LSI (Latent Semantic Indexing) είναι μια τεχνική dimensionality reduction. Αντί να αναπαριστούμε κάθε ομιλία με ~50.000 διαστάσεις (μία ανά λέξη), χρησιμοποιούμε μόνο **15 διαστάσεις** που αντιπροσωπεύουν "θεματικές περιοχές".

### Μεθοδολογία - Three-Pass Approach

Λόγω του μεγέθους του dataset (1.3M ομιλίες), χρησιμοποιούμε μια memory-efficient προσέγγιση:

**Pass 1 - Vocabulary Extraction:**
- Διατρέχουμε ΟΛΕΣ τις ομιλίες
- Υπολογίζουμε document frequency για κάθε term
- Φτιάχνουμε vocabulary με τα top 10.000 terms
- Υπολογίζουμε **global IDF** από όλο το corpus

**Pass 2 - SVD Training:**
- Παίρνουμε random sample 150.000 ομιλιών (αντιπροσωπευτικό)
- Φτιάχνουμε TF-IDF matrix με sublinear TF scaling
- Εκπαιδεύουμε **TruncatedSVD** με 15 components

**Pass 3 - Projection:**
- Προβάλλουμε ΟΛΕΣ τις ομιλίες στον LSI χώρο
- Αποθηκεύουμε τα 15-διάστατα vectors στη βάση

```python
svd = TruncatedSVD(n_components=15, random_state=42)
svd.fit(sample_tfidf)  # Train on sample
lsi_vectors = svd.transform(all_tfidf)  # Project all
```

### Domain-Specific Preprocessing

Αφαιρούμε **διαδικαστικούς όρους της Βουλής** (LSI_PROCEDURAL_STEMS) που δεν προσφέρουν θεματική πληροφορία:
- Προσφωνήσεις: "κυρι", "υπουργ", "βουλευτ", "προεδρ"
- Διαδικαστικά: "τροπολογι", "νομοσχεδι", "ψηφοφορ", "συνεδριασ"
- Χρονικά: "λεπτ", "ορ" (ώρα), κλπ.

### Post-hoc Topic Labeling

Τα LSI topics είναι **unsupervised** - δεν ξέρουν τι θέματα υπάρχουν. Εμείς τους δίνουμε ονόματα μετά (post-hoc labeling):

1. Ορίζουμε **12 θεματικές κατηγορίες** με σχετικά stems:
   - Οικονομία & Φορολογία: 'οικονομ', 'φορολογ', 'τραπεζ'...
   - Υγεία & Κοινωνική Πρόνοια: 'υγει', 'νοσοκομει', 'ιατρ'...
   - Παιδεία & Εκπαίδευση: 'παιδει', 'εκπαιδευ', 'σχολ'...
   - Κλπ.

2. Για κάθε topic, μετράμε πόσα από τα top-10 keywords ταιριάζουν σε κάθε κατηγορία

3. Αν **overlap >= 20%**, δίνουμε το όνομα της κατηγορίας. Αλλιώς: "Μικτό/Διατομεακό θέμα"

**Σημαντικό:** Το ότι κάποια topics βγαίνουν "Μικτό" είναι **αναμενόμενο** - δείχνει cross-cutting θέματα που δεν ταιριάζουν καθαρά σε μία κατηγορία.

### Explained Variance

Τα 15 components εξηγούν περίπου **5-6%** της συνολικής variance. Αυτό είναι φυσιολογικό για text data με τόσο μεγάλο vocabulary - τα πρώτα components πιάνουν τις κύριες θεματικές διαφοροποιήσεις.

---

## 7. Ερώτημα 5 - Clustering

### Που το βλέπεις

Πας `/analytics` → tab **"Clustering"**

### Τι βλέπεις

- **2D Scatter Plot:** Τα clusters σε διαφορετικά χρώματα. Κάθε σημείο είναι μια ομιλία (sample). Hover → info για την ομιλία
- **Πίνακας Clusters:** Για κάθε cluster:
  - ID
  - Πόσες ομιλίες περιέχει
  - Top keywords
  - Κουμπί "Προβολή Ομιλιών"

Αν πατήσεις "Προβολή Ομιλιών" ανοίγει modal με 5 παραδείγματα ομιλιών από αυτό το cluster.

### Τεχνικά

**K-Means clustering** με K=10 στα **LSI vectors** (όχι στο raw text):

```python
kmeans = KMeans(n_clusters=10, random_state=42)
clusters = kmeans.fit_predict(lsi_vectors)
```

**Γιατί στα LSI vectors:**
- Πολύ πιο γρήγορο (15 διαστάσεις αντί για 50.000)
- Καλύτερα αποτελέσματα (semantic similarity αντί για exact word matching)
- Memory efficient

Το 2D visualization γίνεται με **PCA** στα LSI vectors.

---

## 8. Ερώτημα 6 - Ανάλυση Ασυνέπειας

### Γιατί το επιλέξαμε

Η εκφώνηση ζητούσε να σκεφτούμε κάτι δικό μας. Θέλαμε να δούμε ποιοι βουλευτές είναι "πολυθεματικοί" (μιλάνε για διαφορετικά θέματα σε σύντομο χρονικό διάστημα) και ποιοι είναι "εστιασμένοι" (παραμένουν σταθεροί θεματικά).

### Που το βλέπεις

Πας `/analytics` → tab **"Ασυνέπεια"**

### Τι βλέπεις

- **Top-10 πιο ασυνεπείς:** Βουλευτές που αλλάζουν συχνά θέματα
- **Top-10 πιο συνεπείς:** Βουλευτές με σταθερή θεματολογία

Κάθε γραμμή δείχνει:
- Όνομα βουλευτή
- Inconsistency Score (0-1)
- Αριθμός ομιλιών
- Κουμπί "Λεπτομέρειες"

### Σελίδα Λεπτομερειών Βουλευτή

Αν πατήσεις "Λεπτομέρειες" πας στο `/member-inconsistency/<name>`:

- **Stats Card:** Συνολικό score, αριθμός ομιλιών, πόσα clusters χρησιμοποίησε
- **Component Breakdown:** Πώς υπολογίστηκε το score (τα 3 components)
- **Timeline:** Χρονολογική λίστα με τις ομιλίες του, για κάθε μία φαίνεται η ημερομηνία, το cluster, και τα keywords

### Τεχνικά - Sliding Window Approach

**Πρόβλημα:** Πώς συγκρίνουμε δίκαια έναν βουλευτή με 20 ομιλίες με έναν που έχει 5000; Αν μετρήσουμε απλά πόσα διαφορετικά θέματα κάλυψε, ο δεύτερος θα φαίνεται πιο "ασυνεπής" απλά επειδή είχε περισσότερες ομιλίες.

**Λύση - Sliding Window:** Αντί να μετράμε συνολικά, μετράμε την ασυνέπεια **ανά παράθυρο 20 ομιλιών**:

```
Βουλευτής με 20 ομιλίες  → 1 window  → μετριέται
Βουλευτής με 5000 ομιλίες → ~250 windows → μέσος όρος
```

Έτσι και οι δύο κρίνονται με την **ίδια κλίμακα**.

### Τα 3 Components (Ισοβαρή: 33% έκαστο)

1. **Window LSI Variance (33%):**
   - Μετράει πόσο διαφέρουν τα LSI vectors **μέσα σε κάθε window** 20 ομιλιών
   - Μεγάλη variance = πιο διαφορετικά θέματα σε μικρό χρονικό διάστημα

2. **Window Cluster Diversity (34%):**
   - Μετράει πόσο συχνά αλλάζει cluster **μέσα σε κάθε window**
   - Συνδυασμός: unique clusters στο window + ρυθμός αλλαγών

3. **Window Keyword Variability (33%):**
   - Jaccard distance μεταξύ keywords **διαδοχικών ομιλιών** στο window
   - Μεγάλη διαφορά = αλλάζει θεματολογία συχνά

```python
# Sliding window analysis
for i in range(0, len(speeches) - window_size + 1, step):
    window = speeches[i:i + window_size]
    # Υπολογισμός metrics μέσα στο window
    ...
# Τελικό score = μέσος όρος όλων των windows
```

**Temporal Ordering:** Όλες οι ομιλίες ταξινομούνται χρονολογικά πριν την ανάλυση, ώστε τα windows να αντιπροσωπεύουν πραγματικές χρονικές περιόδους.

---

## 9. Τεχνικά Στοιχεία

### Stack

- **Backend:** Python 3.8+, Flask, SQLite
- **NLP:** PyStemmer (Snowball stemmer για ελληνικά)
- **ML:** scikit-learn (TF-IDF, TruncatedSVD, K-Means, PCA)
- **Frontend:** Bootstrap 5, Chart.js, Select2

### Δομή project

```
information-retrieval-project/
├── app/
│   ├── routes/            # Flask routes
│   ├── templates/         # HTML templates
│   ├── static/            # CSS, JS
│   ├── services/          # database.py, search_service.py
│   └── utils/             # preprocessing, highlighting
├── scripts/
│   ├── analysis/          # LSI, clustering, similarities
│   └── utils/             # text_utils.py
├── speeches.db            # SQLite database
├── main.py                # Entry point (full pipeline)
├── start_webapp.py        # Start web app only
└── requirements.txt
```

### Database Schema

Βασικοί πίνακες:
- `speeches` - οι ομιλίες (speech_id, speech_text, member_id, party_id, sitting_id)
- `members` - βουλευτές
- `parties` - κόμματα
- `sittings` - συνεδριάσεις

Πίνακες ανάλυσης:
- `lsi_topics` - οι 15 θεματικές περιοχές με keywords και explained variance
- `lsi_speech_vectors` - τα 15-διάστατα LSI vectors για κάθε ομιλία
- `speech_clusters` - σε ποιο cluster ανήκει κάθε ομιλία
- `keywords_per_member` - TF-IDF keywords ανά βουλευτή
- `member_similarities` - cosine similarities βουλευτών (TF-IDF based)
- `party_vectors` - party centroids και PCA coordinates
- `party_similarities` - similarities κομμάτων (LSI-based)
- `politician_inconsistency` - inconsistency scores ανά βουλευτή

### Προβλήματα που αντιμετωπίσαμε

1. **Memory με 1.3M ομιλίες:** Δεν φορτώνεις τα πάντα στη RAM. Χρησιμοποιούμε batch processing παντού και three-pass approach για το LSI.

2. **SQLite + Ελληνικά:** Η LOWER() δεν δουλεύει σωστά με ελληνικά. Ψάχνουμε για lowercase + capitalize variants.

3. **False positives στο stemming:** "διάλογος" ταίριαζε με "λογ". Φτιάξαμε word-prefix matching που ταιριάζει μόνο αν η λέξη ΞΕΚΙΝΑΕΙ με το stem.

4. **Διαδικαστικοί όροι στο LSI:** Λέξεις όπως "κύριε πρόεδρε", "τροπολογία" εμφανίζονταν παντού. Φτιάξαμε domain-specific stopwords list (LSI_PROCEDURAL_STEMS).

5. **Topic naming:** Τα LSI topics είναι unsupervised. Φτιάξαμε post-hoc labeling σύστημα με predefined κατηγορίες και overlap threshold.

---

*Χειμερινό Εξάμηνο 2025-2026*
