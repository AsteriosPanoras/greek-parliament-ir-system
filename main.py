import os
import sys
import subprocess
import logging
from datetime import datetime

# --- Logging Setup ---
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.log")

# Δημιουργία logger
logger = logging.getLogger("main")
logger.setLevel(logging.DEBUG)

# File handler - γράφει όλα τα logs σε αρχείο
file_handler = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_format = logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(file_format)

# Console handler - γράφει στην κονσόλα (μόνο INFO και πάνω)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_format = logging.Formatter('%(message)s')
console_handler.setFormatter(console_format)

# Προσθήκη handlers
logger.addHandler(file_handler)
logger.addHandler(console_handler)

def log_print(message, level="info"):
    """Εκτυπώνει και κάνει log ένα μήνυμα."""
    if level == "debug":
        logger.debug(message)
    elif level == "warning":
        logger.warning(message)
    elif level == "error":
        logger.error(message)
    else:
        logger.info(message)

# --- Configuration ---
PROJECT_DIR = "."
REQUIREMENTS_FILE = os.path.join(PROJECT_DIR, "requirements.txt")
CSV_FILE = os.path.join(PROJECT_DIR, "data", "Greek_Parliament_Proceedings_1989_2020.csv")
DB_FILE = os.path.join(PROJECT_DIR, "speeches.db")
LOAD_DB_SCRIPT = os.path.join(PROJECT_DIR, "scripts", "utils", "load_db.py")
INDEX_CHECK_FILE = os.path.join(PROJECT_DIR, "search_index", "bm25.pkl")
BUILD_INDEX_SCRIPT = os.path.join(PROJECT_DIR, "scripts", "indexing", "build_index.py")
PYTHON_EXECUTABLE = sys.executable  # Use the same python that runs this script

# --- Analysis Scripts ---
# ΣΗΜΑΝΤΙΚΗ ΣΗΜΕΙΩΣΗ: Η σειρά εκτέλεσης είναι ΚΡΙΣΙΜΗ!
# Τα scripts εξαρτώνται από τα LSI vectors, άρα το LSI πρέπει να τρέξει ΠΡΩΤΟ.
# Format: (description, script_path, (table_to_check, optional_column_to_check))
ANALYSIS_SCRIPTS = [
    # Βήμα 1: Keywords (ανεξάρτητο)
    ("Εξαγωγή keywords (Ερώτημα 2)", os.path.join(PROJECT_DIR, "scripts", "analysis", "extract_keywords.py"), None),

    # Βήμα 2: LSI - ΠΡΕΠΕΙ να τρέξει ΠΡΙΝ από όλα τα υπόλοιπα (δημιουργεί LSI vectors)
    ("Εύρεση θεματικών περιοχών με LSI (Ερώτημα 4)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_lsi.py"), ("lsi_topics", None)),

    # Βήμα 3: LSI PCA visualization (χρειάζεται LSI vectors)
    ("Υπολογισμός LSI Topics PCA (2D visualization)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_lsi_pca.py"), ("lsi_topics", "pca_x")),

    # Βήμα 4: Member similarity (χρειάζεται LSI vectors - ΑΛΛΑΓΗ!)
    ("Υπολογισμός ομοιότητας μελών (Ερώτημα 3)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_member_similarity.py"), ("member_similarities", None)),

    # Βήμα 5: Clustering (χρειάζεται LSI vectors)
    ("Ομαδοποίηση ομιλιών (Clustering) (Ερώτημα 5)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_clustering.py"), ("cluster_info", None)),

    # Βήμα 6: Cluster PCA visualization (χρειάζεται LSI vectors + clustering)
    ("Υπολογισμός Cluster PCA (2D visualization)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_cluster_pca.py"), ("cluster_info", "pca_x")),

    # Βήμα 7: Party similarity (χρειάζεται LSI vectors)
    ("Υπολογισμός Party Similarity και PCA", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_party_similarity.py"), ("party_similarities", None)),

    # Βήμα 8: Inconsistency analysis (χρειάζεται LSI vectors)
    ("Υπολογισμός 'inconsistency' (Ερώτημα 6)", os.path.join(PROJECT_DIR, "scripts", "analysis", "compute_inconsistency.py"), ("politician_inconsistency", None)),
]

def run_command(command, description):
    """Runs a command and prints its description. Exits on error."""
    log_print(f"--- {description} ---")
    logger.debug(f"Εκτέλεση εντολής: {' '.join(command)}")
    try:
        # Set environment variable to force UTF-8 encoding for child processes
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'

        # Use Popen to capture and print output in real-time
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env)

        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                line = output.strip()
                log_print(line)
                logger.debug(f"[OUTPUT] {line}")

        if process.returncode != 0:
            log_print(f"⚠️  Προσοχή: Το script '{description}' ολοκληρώθηκε με σφάλμα (code: {process.returncode}), αλλά η διαδικασία θα συνεχιστεί.", "warning")
        else:
            log_print(f"✅ Ολοκληρώθηκε: {description}\n")

    except FileNotFoundError:
        log_print(f"❌ Σφάλμα: Το script για την ενέργεια '{description}' δεν βρέθηκε. Βεβαιωθείτε ότι το path είναι σωστό.", "error")
        log_print("   Η εκτέλεση θα συνεχιστεί.", "error")
    except Exception as e:
        log_print(f"❌ Απροσδόκητο σφάλμα στο '{description}': {str(e)}", "error")
        logger.exception("Πλήρες traceback:")


def check_database_exists():
    """Ελέγχει αν το database υπάρχει και έχει δεδομένα."""
    if not os.path.exists(DB_FILE):
        return False

    try:
        import sqlite3
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM speeches")
        count = cursor.fetchone()[0]
        conn.close()
        return count > 0
    except Exception:
        return False


def check_table_exists(table_name, check_column=None):
    """
    Ελέγχει αν ένας πίνακας υπάρχει στη database και έχει δεδομένα.

    Args:
        table_name: Όνομα πίνακα
        check_column: Optional - αν δοθεί, ελέγχει αν αυτή η στήλη έχει δεδομένα (για PCA scripts)
    """
    if not table_name or not os.path.exists(DB_FILE):
        return False

    try:
        import sqlite3
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Έλεγχος αν ο πίνακας υπάρχει
        cursor.execute("""
            SELECT name FROM sqlite_master
            WHERE type='table' AND name=?
        """, (table_name,))

        if not cursor.fetchone():
            conn.close()
            return False

        # Έλεγχος δεδομένων
        if check_column:
            # Για PCA scripts: ελέγχουμε αν η στήλη έχει δεδομένα
            cursor.execute(f"SELECT COUNT(*) FROM {table_name} WHERE {check_column} IS NOT NULL")
        else:
            # Για κανονικούς πίνακες: ελέγχουμε αν έχει γραμμές
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")

        count = cursor.fetchone()[0]
        conn.close()

        return count > 0
    except Exception:
        return False


def main():
    """Main function to setup and run the entire project workload."""
    log_print("====================================================================")
    log_print("  Κεντρικό Script Εκτέλεσης Εργασίας Ανάκτησης Πληροφορίας          ")
    log_print("====================================================================\n")
    logger.info(f"Έναρξη εκτέλεσης: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.debug(f"Python executable: {PYTHON_EXECUTABLE}")
    logger.debug(f"Working directory: {os.getcwd()}")

    # Step 0: Load Database from CSV (if needed)
    log_print("--- Βήμα 0/5: Έλεγχος και Φόρτωση Δεδομένων ---")
    if not check_database_exists():
        log_print("⏳ Το database δεν βρέθηκε ή είναι άδειο.")
        if not os.path.exists(CSV_FILE):
            log_print(f"❌ ΣΦΑΛΜΑ: Το CSV αρχείο δεν βρέθηκε στο: {CSV_FILE}", "error")
            log_print("   Βεβαιωθείτε ότι το αρχείο 'Greek_Parliament_Proceedings_1989_2020.csv'", "error")
            log_print("   βρίσκεται στον φάκελο 'data/'", "error")
            sys.exit(1)

        log_print(f"✅ Βρέθηκε το CSV αρχείο: {CSV_FILE}")
        log_print("   Ξεκινά η φόρτωση στο database (μπορεί να πάρει αρκετή ώρα)...\n")
        run_command([PYTHON_EXECUTABLE, LOAD_DB_SCRIPT], "Φόρτωση CSV στο SQLite database")
    else:
        speech_count = 0
        try:
            import sqlite3
            conn = sqlite3.connect(DB_FILE)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM speeches")
            speech_count = cursor.fetchone()[0]
            conn.close()
        except Exception as e:
            logger.debug(f"Σφάλμα κατά τον έλεγχο database: {e}")
        log_print(f"✅ Το database βρέθηκε με {speech_count:,} ομιλίες.\n")

    # Step 1: Install Dependencies
    log_print("--- Βήμα 1/5: Εγκατάσταση βασικών εξαρτήσεων ---")
    run_command([PYTHON_EXECUTABLE, "-m", "pip", "install", "-r", REQUIREMENTS_FILE], "Εγκατάσταση από requirements.txt")
    run_command([PYTHON_EXECUTABLE, "-m", "pip", "install", "sentence-transformers"], "Εγκατάσταση 'sentence-transformers'")
    run_command([PYTHON_EXECUTABLE, "-m", "pip", "install", "tf-keras"], "Εγκατάσταση 'tf-keras' (για συμβατότητα με Transformers)")
    log_print("✅ Ολοκληρώθηκε η εγκατάσταση εξαρτήσεων.\n")

    # Step 2: Build Index
    log_print("--- Βήμα 2/5: Δημιουργία Index Αναζήτησης ---")
    if not os.path.exists(INDEX_CHECK_FILE):
        log_print("⏳ Το search index δεν βρέθηκε. Ξεκινά η δημιουργία...")
        run_command([PYTHON_EXECUTABLE, BUILD_INDEX_SCRIPT], "Δημιουργία search index")
    else:
        log_print("✅ Το search index βρέθηκε.\n")

    # Step 3: Run Analysis Scripts
    log_print("--- Βήμα 3/5: Εκτέλεση Scripts Ανάλυσης Δεδομένων ---")
    log_print("⚠️  ΠΡΟΣΟΧΗ: Η σειρά εκτέλεσης είναι κρίσιμη!")
    log_print("   Τα scripts θα εκτελεστούν με τη σωστή σειρά για να δημιουργηθούν όλες οι εξαρτήσεις.")
    log_print("   Αν ένας πίνακας υπάρχει ήδη, το αντίστοιχο script θα παραλειφθεί.\n")

    for i, (description, script_path, table_check) in enumerate(ANALYSIS_SCRIPTS, 1):
        log_print(f"\n[Script {i}/{len(ANALYSIS_SCRIPTS)}]")
        logger.debug(f"Επεξεργασία script: {script_path}")

        # Έλεγχος αν το script έχει ήδη τρέξει
        if table_check:
            if isinstance(table_check, tuple):
                table_name, check_column = table_check
            else:
                table_name, check_column = table_check, None

            if check_table_exists(table_name, check_column):
                if check_column:
                    log_print(f"✅ Ο πίνακας '{table_name}' έχει ήδη δεδομένα στη στήλη '{check_column}' - παραλείπεται: {description}")
                else:
                    log_print(f"✅ Ο πίνακας '{table_name}' υπάρχει ήδη - παραλείπεται: {description}")
                logger.debug(f"Παραλείπεται script λόγω υπάρχοντος πίνακα: {table_name}")
                continue

        if os.path.exists(script_path):
            run_command([PYTHON_EXECUTABLE, script_path], description)
        else:
            log_print(f"⚠️  Το script '{script_path}' δεν βρέθηκε και παραλείφθηκε.", "warning")

    log_print("\n✅ Ολοκληρώθηκε η εκτέλεση όλων των scripts ανάλυσης.\n")

    # Step 4: Τελικό μήνυμα
    log_print("--- Βήμα 4/5: Ολοκλήρωση ---")
    log_print("\n" + "=" * 60)
    log_print("✅ Όλες οι εργασίες ολοκληρώθηκαν επιτυχώς!")
    log_print("=" * 60)
    log_print("\n📌 Για να ξεκινήσετε την web εφαρμογή, τρέξτε:")
    log_print(f"\n   python start_webapp.py")
    log_print("\n   ή")
    log_print(f"\n   {PYTHON_EXECUTABLE} start_webapp.py")
    log_print("\n" + "=" * 60)
    logger.info(f"Ολοκλήρωση εκτέλεσης: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    # Ensure the script is run from the correct root directory
    if not os.path.exists("requirements.txt"):
        log_print(f"❌ Σφάλμα: Δεν βρέθηκε το αρχείο 'requirements.txt'.", "error")
        log_print(f"   Βεβαιωθείτε ότι εκτελείτε αυτό το script από τον κεντρικό κατάλογο του project.", "error")
        sys.exit(1)

    logger.info(f"Log file: {LOG_FILE}")
    try:
        main()
    except Exception as e:
        logger.exception(f"Κρίσιμο σφάλμα κατά την εκτέλεση: {e}")
        raise