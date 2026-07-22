"""
Creates a 25-query labeled evaluation dataset for "Attention Is All You Need".
Runs retrieval + reranking directly (no HTTP, no rate limiter).
Auto-labels chunks with reranker score >= 3.0 as relevant.
Saves to eval_dataset.json for inspection / manual correction.
"""

import json
import sys

# ── DB session ────────────────────────────────────────────
from app.db.session import SessionLocal
from app.retrieval.retriever import retrieve_chunks
from app.reranker.reranker import rerank
from app.core.logger import logger

QUESTIONS = [
    # Architecture
    "What is the Transformer architecture?",
    "What are the main components of the Transformer model?",
    "How does the encoder work in the Transformer?",
    "How does the decoder work in the Transformer?",
    "What is the difference between the encoder and decoder in the Transformer?",

    # Attention mechanism
    "What is self-attention?",
    "What is multi-head attention and why is it used?",
    "What is scaled dot-product attention?",
    "Why does the paper scale attention scores by the square root of dk?",
    "How are attention heads combined after computation?",

    # Positional encoding
    "How does positional encoding work in the Transformer?",
    "Why is positional encoding needed in the Transformer?",
    "What sine and cosine functions are used for positional encoding?",

    # Feed-forward and normalization
    "What is the role of the feed-forward network in the Transformer?",
    "What is layer normalization and where is it applied in the Transformer?",

    # Training
    "What optimizer was used to train the Transformer?",
    "What learning rate schedule was used during training?",
    "What regularization techniques were used in the Transformer?",
    "How long was the Transformer trained and on what hardware?",

    # Results
    "What BLEU score did the Transformer achieve on English to German translation?",
    "What BLEU score did the Transformer achieve on English to French translation?",
    "How does the Transformer compare to recurrent neural networks in terms of performance?",

    # Motivation and advantages
    "Why is self-attention better than recurrence for sequence modeling?",
    "What are the computational complexity advantages of self-attention over RNNs?",
    "What tasks beyond translation did the Transformer demonstrate results on?",
]

RELEVANCE_THRESHOLD = 3.0  # reranker score above which chunk is auto-labeled relevant


def build_dataset():
    db = SessionLocal()
    dataset = []

    print(f"\nBuilding eval dataset — {len(QUESTIONS)} queries\n")

    for i, question in enumerate(QUESTIONS, 1):
        print(f"[{i:02d}/{len(QUESTIONS)}] {question[:70]}")

        chunks = retrieve_chunks(question, db)
        if not chunks:
            print("       ⚠  No chunks found, skipping")
            continue

        ranked = rerank(question, chunks)

        labeled_chunks = []
        for c in ranked:
            labeled_chunks.append({
                "chunk_id":    c["chunk_id"],
                "document_id": c["document_id"],
                "chunk_index": c["chunk_index"],
                "rerank_score": round(c["rerank_score"], 4),
                "relevant":    c["rerank_score"] >= RELEVANCE_THRESHOLD,  # auto-label
                "content_preview": c["content"][:200],
            })

        relevant_count = sum(1 for c in labeled_chunks if c["relevant"])
        print(f"       chunks={len(labeled_chunks)}  relevant={relevant_count}  top_score={labeled_chunks[0]['rerank_score']}")

        dataset.append({
            "id": i,
            "question": question,
            "chunks": labeled_chunks,
        })

    db.close()

    output_path = "eval_dataset.json"
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"\nSaved {len(dataset)} samples → {output_path}")
    print("Review eval_dataset.json and flip 'relevant' true/false as needed.\n")
    return dataset


if __name__ == "__main__":
    build_dataset()
