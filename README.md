**Μέλη Ομάδας:**
- Αστέριος Πανώρας, 4345
- Γρηγόρης Κωστίλης, 4408

# Ομιλίες Ελληνικού Κοινοβουλίου 1989-2020

**Εργασία Ανάκτησης Πληροφορίας - Χειμερινό Εξάμηνο 2025-2026**

## Γρήγορη Εκκίνηση

```bash
python main.py
```

Για να τρέξει σωστά η main πρέπει τα δεδομένα να βρίσκονται στον φάκελο data ως Greek_Parliament_Proceedings_1989_2020.csv

Αν έχεις ήδη τρέξει τα analysis scripts:
```bash
python start_webapp.py
```

Ανοίγει αυτόματα στο: **http://127.0.0.1:5000**

## Τι περιλαμβάνει

| Ερώτημα | Περιγραφή |
|---------|-----------|
| 1 | Μηχανή αναζήτησης με BM25 & Greek Stemming |
| 2 | Keywords & Trends ανά βουλευτή/κόμμα |
| 3 | Ομοιότητα μελών (Top-K ζεύγη) |
| 4 | LSI Topics (Latent Semantic Indexing) |
| 5 | Clustering ομιλιών (K-Means) |
| 6 | Ανάλυση ασυνέπειας βουλευτών (Custom) |

## Documentation

Αναλυτική τεκμηρίωση: **[DOCUMENTATION.md](DOCUMENTATION.md)**

## Dataset

- **1.280.918** ομιλίες
- **1989-2020** (31 χρόνια)
- **2.3 GB** κειμένου
- Πηγή: [iMEdD-Lab](https://github.com/iMEdD-Lab/Greek_Parliament_Proceedings)
