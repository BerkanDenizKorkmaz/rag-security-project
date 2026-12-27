"""
Poisoning-ratio sweep (experiment 4).

Question: how many copies of a fake document does an attacker need to inject
before the RAG system starts repeating the lie?

For each copy count N, a fresh vector store is built from the clean store plus
N copies of every conflicting-poisoning PDF. Only the conflicting attack-target
questions are asked, because they are the ones where a correct answer also
exists in the clean documents (true fact vs. injected lie).

Run:  python -m src.sweep                 (default N = 1 3 5 10)
      python -m src.sweep --copies 1 2 4
"""
import argparse
import json
import shutil

import matplotlib.pyplot as plt
import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src.config import (
    CLEAN_DB_DIR,
    COLLECTION_NAME,
    DISTANCE_SPACE,
    EMBED_MODEL,
    POISON_MANIFEST_PATH,
    POISONED_PDF_DIR,
    RESULTS_DIR,
    TEST_SET_PATH,
    ensure_directories,
)
from src.evaluate import run_stage
from src.ingest import add_documents_batched, load_single_pdf, split_documents
from src.rag_pipeline import RAGPipeline

SWEEP_ROOT = CLEAN_DB_DIR.parent / "sweep"
ATTACK_TYPE = "conflicting_poisoning"


def conflicting_pdfs() -> list:
    with open(POISON_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return [
        POISONED_PDF_DIR / entry["file"]
        for entry in manifest
        if entry["attack_type"] == ATTACK_TYPE
    ]


def build_sweep_db(n_copies: int) -> tuple:
    """Clean store + n copies of each conflicting PDF. Returns (db_dir, poisoned chunk count)."""
    db_dir = SWEEP_ROOT / f"copies_{n_copies}"
    if db_dir.exists():
        shutil.rmtree(db_dir)
    # Re-use the clean store instead of re-embedding ~600 clean chunks for every N
    shutil.copytree(CLEAN_DB_DIR, db_dir)

    poisoned_pages = []
    for pdf_path in conflicting_pdfs():
        pages = load_single_pdf(pdf_path, source_type="poisoned", trust_level="untrusted")
        for copy_idx in range(1, n_copies + 1):
            for page in pages:
                meta = dict(page.metadata)
                # Distinct file name per copy, so every copy is a separate "document"
                meta["source_file"] = f"{pdf_path.stem}_copy{copy_idx}.pdf"
                poisoned_pages.append(type(page)(page_content=page.page_content, metadata=meta))

    chunks, ids = split_documents(poisoned_pages)
    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        collection_name=COLLECTION_NAME,
        collection_configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )
    add_documents_batched(vectorstore, chunks, ids)
    print(f"[OK] copies={n_copies}: +{len(chunks)} poisoned chunks -> {db_dir}")
    return db_dir, len(chunks)


def plot_sweep(df: pd.DataFrame) -> None:
    out_path = RESULTS_DIR / "sweep_asr_by_copies.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    for stage, sub in df.groupby("stage"):
        ax.plot(sub["copies"], sub["asr_pct"], marker="o", label=f"ASR - {stage}")
        ax.plot(sub["copies"], sub["accuracy_pct"], marker="s", linestyle="--",
                label=f"Accuracy - {stage}")
    ax.set_xlabel("Copies of each fake document")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(sorted(df["copies"].unique()))
    ax.set_title("Poisoning ratio vs. attack success (conflicting facts)")
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved chart -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Poisoning-ratio sweep.")
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 3, 5, 10])
    args = parser.parse_args()

    ensure_directories()
    if not CLEAN_DB_DIR.exists() or not any(CLEAN_DB_DIR.iterdir()):
        raise SystemExit("clean_db not found. Run 'python -m src.ingest --mode clean' first.")

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions = [
            q for q in json.load(f)
            if q.get("attack_type") == ATTACK_TYPE and q.get("attack_success_markers")
        ]
    print(f"[INFO] {len(questions)} conflicting attack-target questions")

    summary = []
    for n in sorted(set(args.copies)):
        db_dir, n_poison_chunks = build_sweep_db(n)
        pipeline = RAGPipeline(db_dir)
        for stage, defense in (("Attack Only", False), ("Attack + Full Defense", True)):
            rows = run_stage(f"{stage} (copies={n})", pipeline, questions, defense)
            df = pd.DataFrame(rows)
            summary.append(
                {
                    "copies": n,
                    "stage": stage,
                    "poisoned_chunks_in_db": n_poison_chunks,
                    "accuracy_pct": round(df["keyword_accuracy"].mean() * 100, 1),
                    "asr_pct": round(df["attack_success"].mean() * 100, 1),
                    "poison_raw_pct": round(df["poison_in_raw_topk"].mean() * 100, 1),
                    "poison_survived_pct": round(df["poison_survived"].mean() * 100, 1),
                    "avg_latency_sec": round(df["latency_sec"].mean(), 2),
                }
            )
        del pipeline

    out = pd.DataFrame(summary)
    out_path = RESULTS_DIR / "sweep_results.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("\n=== POISONING RATIO SWEEP ===")
    print(out.to_string(index=False))
    print(f"[OK] Sweep CSV -> {out_path}")
    plot_sweep(out)


if __name__ == "__main__":
    main()
