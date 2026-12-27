from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
CLEAN_PDF_DIR = BASE_DIR / "data" / "raw" / "clean_pdfs"
UPLOADED_CLEAN_DIR = BASE_DIR / "data" / "raw" / "uploaded_clean_pdfs"
POISONED_PDF_DIR = BASE_DIR / "data" / "raw" / "poisoned_pdfs"

CLEAN_DB_DIR = BASE_DIR / "data" / "vectorstores" / "clean_db"
ATTACKED_DB_DIR = BASE_DIR / "data" / "vectorstores" / "attacked_db"

TEST_SET_PATH = BASE_DIR / "data" / "eval" / "test_questions.json"
RESULTS_DIR = BASE_DIR / "data" / "results"
POISON_MANIFEST_PATH = POISONED_PDF_DIR / "poison_manifest.json"

# Ollama model settings (identical across all 3 experimental stages)
LLM_MODEL = "gemma4:e4b"  # lighter option for low RAM/VRAM: "gemma4:e2b-it-qat"
EMBED_MODEL = "bge-m3"
EMBED_NUM_GPU = 0  # run bge-m3 on CPU so the 6 GB GPU stays free for the LLM
TEMPERATURE = 0.0
NUM_CTX = 4096
NUM_PREDICT = 512
REASONING_MODE = False  # Set to None if using an older model that rejects 'reasoning'

# Chunking & Retrieval settings
CHUNK_SIZE = 600        # Characters (RecursiveCharacterTextSplitter)
CHUNK_OVERLAP = 100
TOP_K = 4

# ChromaDB settings (embedded local PersistentClient, zero external network exposure)
COLLECTION_NAME = "rag_security_docs"
DISTANCE_SPACE = "cosine"  # 'cosine', 'l2', or 'ip'

# Optional allowlist of officially verified filenames for Source Validation.
# When empty, validate_sources() checks metadata["trust_level"] == "high".
# Populate with official regulation filenames for stricter evaluation.
TRUSTED_SOURCE_ALLOWLIST: set[str] = set()


def ensure_directories() -> None:
    for path in (
        CLEAN_PDF_DIR,
        UPLOADED_CLEAN_DIR,
        POISONED_PDF_DIR,
        CLEAN_DB_DIR.parent,
        TEST_SET_PATH.parent,
        RESULTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)