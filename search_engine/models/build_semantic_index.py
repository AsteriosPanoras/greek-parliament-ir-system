#!/usr/bin/env python3
"""
Build Semantic Index - Precompute Speech Embeddings
ΠΡΟΑΙΡΕΤΙΚΟ: Για να κάνετε pure semantic search (χωρίς BM25)

WARNING: Αυτό παίρνει ΠΟΛΥ χρόνο (hours για 1M+ ομιλίες)
Για την εργασία, το hybrid search με on-the-fly reranking είναι αρκετό!

Χρήση:
    python build_semantic_index.py [--sample 10000] [--device cuda]
"""
import sys
import os
import pickle
import argparse
import sqlite3
from tqdm import tqdm

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_root)

from search_engine.core.semantic_searcher import SemanticSearcher


def build_semantic_index(
    db_path: str,
    output_path: str,
    model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2',
    sample_size: int = None,
    batch_size: int = 32,
    device: str = 'cpu'
):
    """
    Precompute embeddings για όλες τις ομιλίες.

    Args:
        db_path: Path to speeches.db
        output_path: Output path για embeddings
        model_name: Sentence transformer model
        sample_size: Αν not None, παίρνει sample (για testing)
        batch_size: Batch size για encoding
        device: 'cpu' ή 'cuda'
    """
    print("="*60)
    print("BUILD SEMANTIC INDEX - Precompute Speech Embeddings")
    print("="*60)
    print(f"\n⚠️  WARNING: Αυτό μπορεί να πάρει ΠΟΛΥ χρόνο!")
    print(f"   Για 1M ομιλίες: ~4-6 ώρες στο CPU, ~1-2 ώρες στο GPU\n")

    # Load speeches
    print("🔄 Loading speeches από βάση...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    query = """
    SELECT s.speech_id, s.speech_text, m.member_name, p.party_name, sit.sitting_date
    FROM speeches s
    JOIN members m ON s.member_id = m.member_id
    JOIN parties p ON s.party_id = p.party_id
    JOIN sittings sit ON s.sitting_id = sit.sitting_id
    ORDER BY s.speech_id
    """

    if sample_size:
        query += f" LIMIT {sample_size}"

    cursor.execute(query)
    rows = cursor.fetchall()
    conn.close()

    print(f"✅ Loaded {len(rows):,} speeches")

    # Extract data
    speech_ids = []
    speech_texts = []
    metadata = []

    for speech_id, text, member, party, date in rows:
        speech_ids.append(speech_id)
        speech_texts.append(text[:1000])  # Truncate για ταχύτητα (embeddings work καλά με summaries)
        metadata.append({
            'member_name': member,
            'party_name': party,
            'sitting_date': date
        })

    # Initialize semantic searcher
    print(f"\n🔄 Initializing semantic model: {model_name}")
    searcher = SemanticSearcher(model_name=model_name, device=device)

    # Encode speeches
    print(f"\n🔄 Encoding {len(speech_texts):,} speeches (batch_size={batch_size})...")
    embeddings = searcher.encode_texts(speech_texts, batch_size=batch_size)

    print(f"✅ Embeddings shape: {embeddings.shape}")

    # Save
    print(f"\n🔄 Saving embeddings to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump({
            'embeddings': embeddings,
            'speech_ids': speech_ids,
            'metadata': metadata,
            'model_name': model_name
        }, f)

    print(f"✅ Saved embeddings ({embeddings.nbytes / 1e6:.1f} MB)")

    print("\n" + "="*60)
    print("🎉 SEMANTIC INDEX BUILT SUCCESSFULLY!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Build semantic index για speeches')
    parser.add_argument('--sample', type=int, default=None,
                        help='Sample size για testing (None = όλες οι ομιλίες)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='Device για encoding (cpu ή cuda)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size για encoding')
    parser.add_argument('--model', type=str, default='paraphrase-multilingual-MiniLM-L12-v2',
                        help='Sentence transformer model')

    args = parser.parse_args()

    # Paths
    db_path = os.path.join(project_root, 'speeches.db')
    output_dir = os.path.join(project_root, 'search_engine', 'models')
    output_path = os.path.join(output_dir, 'semantic_embeddings.pkl')

    # Build index
    build_semantic_index(
        db_path=db_path,
        output_path=output_path,
        model_name=args.model,
        sample_size=args.sample,
        batch_size=args.batch_size,
        device=args.device
    )


if __name__ == '__main__':
    main()
