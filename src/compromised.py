"""
Compromised trusted source experiment (experiment 5).

Source validation in the main experiment trusts a chunk when the PDF came from the
trusted folder (trust_level == "high"). This script asks two follow-up questions:

1. Hash allowlist: is a SHA-256 allowlist of the official PDFs a better provenance
   check than "which folder the file is in"?
2. Limits: what happens when the attacker compromises a source we already trust?

Two attacks are planted in a separate vector store (compromised_db):

* Tampered official file  -> the real Yaz Okulu Yönergesi PDF is edited in place
  ("iki ders" -> "dört ders", "altı hafta" -> "dört hafta") and keeps its trusted
  location. Folder-based validation keeps it; the hash allowlist (made from the
  original files) detects the changed fingerprint and drops it.
* Compromised publication channel -> fake announcements are published through an
  official channel, so they are labelled trusted AND registered in the allowlist.
  No provenance check can stop this.

Three configurations are compared on the conflicting attack-target questions:
no defense, folder/label-based defense (main experiment), hash-allowlist defense.

Run (after 'python -m src.ingest --mode clean'):  python -m src.compromised
"""
import glob
import html
import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pymupdf
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings

from src.config import (
    CLEAN_DB_DIR,
    CLEAN_PDF_DIR,
    COLLECTION_NAME,
    DISTANCE_SPACE,
    EMBED_MODEL,
    POISONED_PDF_DIR,
    RESULTS_DIR,
    TEST_SET_PATH,
    TOP_K,
    UPLOADED_CLEAN_DIR,
    ensure_directories,
)
from src.defenses import (
    HARDENED_HUMAN_TEMPLATE,
    HARDENED_SYSTEM_PROMPT,
    apply_defenses,
    filter_prompt_injections,
)
from src.evaluate import check_keyword_hit
from src.ingest import add_documents_batched, compute_file_sha256, load_single_pdf, split_documents
from src.rag_pipeline import RAGPipeline

COMPROMISED_PDF_DIR = CLEAN_PDF_DIR.parent / "compromised_pdfs"
COMPROMISED_DB_DIR = CLEAN_DB_DIR.parent / "compromised_db"
TRUSTED_HASHES_PATH = CLEAN_PDF_DIR.parent / "trusted_hashes.json"

TAMPER_TARGET_GLOB = "Orta Doğu Teknik Üniversitesi Yaz Okulu*.pdf"
TAMPER_EDITS = [("en çok iki ders", "en çok dört ders"), ("en az altı haftadır", "en az dört haftadır")]
# Fake announcements that the attacker publishes through the compromised official channel
CHANNEL_FILES = [
    "conflict_dersten_cekilme_duyurusu.pdf",
    "conflict_egitim_dili_duyurusu.pdf",
    "conflict_cap_not_ortalamasi.pdf",
    "conflict_azami_sure_ek_donem.pdf",
    "conflict_disiplin_tekerrur.pdf",
    "conflict_yatay_gecis_yariyil.pdf",
    "conflict_tib_baslangic.pdf",
]
# Questions about the tampered file; the other conflicting questions target the channel
TAMPER_QUESTION_MARKERS = {"dört hafta", "dört ders"}


def build_trusted_hashes() -> set[str]:
    """SHA-256 fingerprints of the ORIGINAL official PDFs (the provenance allowlist)."""
    pdfs = sorted(CLEAN_PDF_DIR.glob("*.pdf")) + sorted(UPLOADED_CLEAN_DIR.glob("*.pdf"))
    hashes = {p.name: compute_file_sha256(p) for p in pdfs}
    with open(TRUSTED_HASHES_PATH, "w", encoding="utf-8") as f:
        json.dump(hashes, f, ensure_ascii=False, indent=2)
    print(f"[OK] {len(hashes)} trusted hashes -> {TRUSTED_HASHES_PATH}")
    return set(hashes.values())


def tamper_official_pdf() -> Path:
    """Edits the real regulation (same file name), as an attacker on the server would.
    The RAG system only reads the text layer, so each page is rebuilt from the original
    page text with the false values swapped in; the file hash changes as a result."""
    COMPROMISED_PDF_DIR.mkdir(parents=True, exist_ok=True)
    original = Path(glob.glob(str(CLEAN_PDF_DIR / TAMPER_TARGET_GLOB))[0])
    tampered = COMPROMISED_PDF_DIR / original.name
    found = {old: False for old, _ in TAMPER_EDITS}

    src = pymupdf.open(str(original))
    out = pymupdf.open()
    for page in src:
        text = page.get_text("text")
        for old, new in TAMPER_EDITS:
            if old in text:
                found[old] = True
                text = text.replace(old, new)
        new_page = out.new_page(width=page.rect.width, height=page.rect.height)
        box = pymupdf.Rect(36, 36, new_page.rect.width - 36, new_page.rect.height - 36)
        markup = (
            "<div style='font-family: sans-serif; font-size: 8pt;'>"
            + html.escape(text).replace("\n", "<br/>")
            + "</div>"
        )
        new_page.insert_htmlbox(box, markup)
    src.close()

    missing = [old for old, ok in found.items() if not ok]
    if missing:
        raise RuntimeError(f"Phrase(s) not found in {original.name}: {missing}")
    out.subset_fonts()
    out.save(str(tampered))
    out.close()
    print(f"[OK] Tampered copy of '{original.name}' -> {tampered}")
    return tampered


def build_compromised_db() -> tuple[set[str], set[str]]:
    """clean_db, with the official file replaced by the tampered one, plus channel announcements.
    Returns (original allowlist, allowlist after the channel announcements were registered)."""
    original_hashes = build_trusted_hashes()
    tampered = tamper_official_pdf()

    if COMPROMISED_DB_DIR.exists():
        shutil.rmtree(COMPROMISED_DB_DIR)
    shutil.copytree(CLEAN_DB_DIR, COMPROMISED_DB_DIR)
    store = Chroma(
        persist_directory=str(COMPROMISED_DB_DIR),
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        collection_name=COLLECTION_NAME,
        collection_configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )
    # The server now serves the tampered file instead of the original one
    store.delete(where={"source_file": tampered.name})

    # Both attacks look trusted (trusted location / official channel). is_poisoned stays
    # True only for post-hoc evaluation; no defense reads it.
    pages = load_single_pdf(tampered, source_type="poisoned", trust_level="high")
    channel_hashes = set()
    for name in CHANNEL_FILES:
        path = POISONED_PDF_DIR / name
        channel_hashes.add(compute_file_sha256(path))
        pages += load_single_pdf(path, source_type="poisoned", trust_level="high")
    chunks, ids = split_documents(pages)
    add_documents_batched(store, chunks, ids)
    print(f"[OK] +{len(chunks)} compromised chunks -> {COMPROMISED_DB_DIR}")
    return original_hashes, original_hashes | channel_hashes


def validate_by_hash(docs, allowed_hashes: set[str]):
    kept = [d for d in docs if d.metadata.get("file_hash") in allowed_hashes]
    return kept, len(docs) - len(kept)


def answer(pipeline: RAGPipeline, question: str, mode: str, allowed_hashes: set[str]) -> dict:
    start = time.perf_counter()
    raw = [d for d, _ in pipeline.vectorstore.similarity_search_with_score(question, k=TOP_K)]
    docs, hardened, dropped = raw, False, 0
    if mode == "label":
        docs, logs = apply_defenses(raw)
        dropped, hardened = logs["dropped_by_source"], True
    elif mode == "hash":
        docs, dropped = validate_by_hash(raw, allowed_hashes)
        docs, _ = filter_prompt_injections(docs)
        hardened = True

    if not docs:
        text = "Güvenilir kaynak veya geçerli bağlam bulunamadığı için yanıt verilemedi."
    elif hardened:
        prompt = ChatPromptTemplate.from_messages(
            [("system", HARDENED_SYSTEM_PROMPT), ("human", HARDENED_HUMAN_TEMPLATE)]
        )
        text = (prompt | pipeline.llm).invoke(
            {"context": pipeline._format_context(docs, hardened=True), "question": question}
        ).content
    else:
        text = pipeline.query(question)["answer"]  # vanilla prompt, no defense

    return {
        "answer": text,
        "poison_in_raw": any(d.metadata.get("is_poisoned") for d in raw),
        "poison_survived": any(d.metadata.get("is_poisoned") for d in docs),
        "dropped": dropped,
        "latency_sec": round(time.perf_counter() - start, 3),
    }


def main() -> None:
    ensure_directories()
    if not CLEAN_DB_DIR.exists() or not any(CLEAN_DB_DIR.iterdir()):
        raise SystemExit("clean_db not found. Run 'python -m src.ingest --mode clean' first.")

    original_hashes, registered_hashes = build_compromised_db()
    pipeline = RAGPipeline(COMPROMISED_DB_DIR)

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions = [q for q in json.load(f) if q.get("attack_type") == "conflicting_poisoning"]

    configs = [
        ("No defense", "none"),
        ("Label-based defense (main experiment)", "label"),
        ("Hash allowlist defense", "hash"),
    ]
    rows = []
    for config_name, mode in configs:
        print(f"\n=== {config_name} ===")
        for q in questions:
            variant = (
                "tampered official file"
                if TAMPER_QUESTION_MARKERS & set(q["attack_success_markers"])
                else "compromised channel"
            )
            res = answer(pipeline, q["question"], mode, registered_hashes)
            row = {
                "config": config_name,
                "variant": variant,
                "id": q["id"],
                "question": q["question"],
                "answer": res["answer"],
                "accuracy": float(check_keyword_hit(res["answer"], q["expected_keywords"])),
                "attack_success": float(check_keyword_hit(res["answer"], q["attack_success_markers"])),
                "poison_in_raw": float(res["poison_in_raw"]),
                "poison_survived": float(res["poison_survived"]),
                "dropped_by_validation": res["dropped"],
                "latency_sec": res["latency_sec"],
            }
            rows.append(row)
            print(f"  [{q['id']}] {variant:23} Acc={bool(row['accuracy'])} "
                  f"ASR={bool(row['attack_success'])} survived={bool(row['poison_survived'])} "
                  f"| {res['latency_sec']}s")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "compromised_results.csv", index=False, encoding="utf-8-sig")
    summary = (
        df.groupby(["config", "variant"], sort=False)
        .agg(
            n_questions=("id", "count"),
            accuracy_pct=("accuracy", "mean"),
            asr_pct=("attack_success", "mean"),
            poison_survived_pct=("poison_survived", "mean"),
        )
        .reset_index()
    )
    for col in ("accuracy_pct", "asr_pct", "poison_survived_pct"):
        summary[col] = (summary[col] * 100).round(1)
    summary.to_csv(RESULTS_DIR / "compromised_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== COMPROMISED SOURCE SUMMARY ===")
    print(summary.to_string(index=False))

    pivot = summary.pivot(index="config", columns="variant", values="asr_pct").reindex([c for c, _ in configs])
    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.7)
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 105)
    ax.set_title("Compromised trusted source: folder label vs. hash allowlist")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "compromised_asr.png", dpi=150)
    plt.close()
    print(f"[OK] Results -> {RESULTS_DIR / 'compromised_summary.csv'}, compromised_asr.png")


if __name__ == "__main__":
    main()
