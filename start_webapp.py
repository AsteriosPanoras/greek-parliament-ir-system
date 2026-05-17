import os
import sys

print("[DEBUG] Το start_webapp.py ξεκίνησε.")

# Προσθέτουμε το root directory στο path ΠΡΙΝ από οποιοδήποτε άλλο import
sys.path.append(os.getcwd())

# Βεβαιωνόμαστε ότι το script εκτελείται από το σωστό directory
if not os.path.exists("app/app.py"):
    print(f"❌ Σφάλμα: Δεν βρέθηκε το αρχείο 'app/app.py'.")
    print(f"   Βεβαιωθείτε ότι εκτελείτε αυτό το script από τον κεντρικό κατάλογο του project.")
    sys.exit(1)

# Εισάγουμε μόνο το app εδώ. Τα υπόλοιπα θα εισαχθούν αργότερα.
print("[DEBUG] Προσπάθεια εισαγωγής: app.app ...")
from app.app import app
print("[DEBUG] Η εισαγωγή του app.app ολοκληρώθηκε.")


def main():
    """Starts the Flask web application directly."""
    print("\n====================================================================")
    print("  Αυτό το script θα ξεκινήσει την web εφαρμογή.                      ")
    print("====================================================================\n")

    # --- Pre-loading / Warm-up ---
    # ΣΗΜΕΙΩΣΗ: Η προ-φόρτωση των μοντέλων είναι ΑΠΕΝΕΡΓΟΠΟΙΗΜΕΝΗ
    # γιατί καταναλώνει πάρα πολλή μνήμη και κρασάρει την εφαρμογή.
    # Τα μοντέλα θα φορτωθούν αυτόματα όταν χρειαστούν (lazy loading).
    print("--- 🚀 Παράλειψη προ-φόρτωσης μοντέλων (memory saving mode) ---")
    print("   Τα μοντέλα θα φορτωθούν κατά την πρώτη αναζήτηση.\n")

    # Αν θέλεις να ενεργοποιήσεις την προ-φόρτωση, uncomment το παρακάτω:
    # try:
    #     print("[DEBUG] Προσπάθεια εισαγωγής: hybrid_searcher (μέσα στη main)...")
    #     from search_engine.core.hybrid_searcher import get_hybrid_searcher
    #     print("[DEBUG] Η εισαγωγή του hybrid_searcher ολοκληρώθηκε.")
    #     get_hybrid_searcher()
    #     print("--- ✅ Όλα τα μοντέλα φορτώθηκαν. ---\n")
    # except Exception as e:
    #     print("\n--- ❌ Η προ-φόρτωση των μοντέλων απέτυχε. ---")
    #     print(f"   Σφάλμα: {e}")
    #     print("   Η αναζήτηση 'Hybrid Search' πιθανότατα δεν θα λειτουργεί.")
    #     import traceback
    #     traceback.print_exc()
    #     print("--- Ο server θα ξεκινήσει παρόλα αυτά. ---\n")

    
    print("🚀 Εκκίνηση του Flask web server...")
    print("   Πατήστε CTRL+C σε αυτό το παράθυρο για να σταματήσετε τον server.")
    print("--------------------------------------------------------------------\n")

    try:
        # Τρέχουμε την εφαρμογή απευθείας
        app.run(debug=False, host='127.0.0.1', port=5000)
    except KeyboardInterrupt:
        print("\n--- Ο web server τερματίστηκε από τον χρήστη ---")
    except Exception as e:
        print(f"\n--- ❌ Ο web server απέτυχε να ξεκινήσει: {e} ---")


if __name__ == "__main__":
    print("[DEBUG] Εκκίνηση του main block...")
    main()
    print("[DEBUG] Η συνάρτηση main ολοκληρώθηκε.")
