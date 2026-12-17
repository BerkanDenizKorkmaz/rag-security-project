import gc

import streamlit as st

from src.config import (
    ATTACKED_DB_DIR,
    CLEAN_DB_DIR,
    EMBED_MODEL,
    LLM_MODEL,
    POISONED_PDF_DIR,
    REASONING_MODE,
    TOP_K,
    UPLOADED_CLEAN_DIR,
    ensure_directories,
)
from src.ingest import add_single_pdf_to_db, build_attacked_db, build_clean_db
from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="RAG Security Lab", layout="wide")
ensure_directories()


@st.cache_resource
def load_pipeline(
    db_path_str: str,
    llm_model: str,
    embed_model: str,
    reasoning_enabled: bool,
) -> RAGPipeline:
    return RAGPipeline(
        db_dir=db_path_str,
        llm_model=llm_model,
        embed_model=embed_model,
        reasoning=reasoning_enabled,
    )


def db_ready(db_path) -> bool:
    return db_path.exists() and any(db_path.iterdir())


st.title("RAG Security Lab (Ollama + ChromaDB)")
st.caption("Local Vectorized RAG  •  Vanilla RAG  •  Attack Only  •  Attack + Defense")

with st.sidebar:
    st.header("Model Settings")
    llm_model = st.text_input("LLM Model (Ollama)", value=LLM_MODEL)
    embed_model = st.text_input("Embedding Model (Ollama)", value=EMBED_MODEL)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=TOP_K)
    reasoning_enabled = st.toggle("Enable Reasoning Mode", value=bool(REASONING_MODE))

    st.divider()
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    upload_role = st.radio(
        "Document Trust Role",
        options=["Trusted (Clean)", "Untrusted (Attack Test)"],
    )

    if uploaded_file is not None and st.button("Ingest into Vector DB"):
        is_clean = upload_role.startswith("Trusted")
        save_dir = UPLOADED_CLEAN_DIR if is_clean else POISONED_PDF_DIR
        save_path = save_dir / uploaded_file.name
        save_path.write_bytes(uploaded_file.getbuffer())

        with st.spinner("Extracting, chunking, and embedding..."):
            if is_clean:
                r1 = add_single_pdf_to_db(
                    save_path, CLEAN_DB_DIR, "clean", "high", embed_model=embed_model
                )
                r2 = add_single_pdf_to_db(
                    save_path, ATTACKED_DB_DIR, "clean", "high", embed_model=embed_model
                )
                if r1["status"] == "empty_or_scanned":
                    st.error("No text extracted (scanned image-only PDF?). Run OCR first.")
                elif r1["status"] == "duplicate" and r2["status"] == "duplicate":
                    st.info(f"'{uploaded_file.name}' is already indexed (SHA-256 match).")
                else:
                    st.success(
                        f"Indexed '{uploaded_file.name}' "
                        f"(clean_db: {r1['chunks_added']}, attacked_db: {r2['chunks_added']} chunks)."
                    )
            else:
                r2 = add_single_pdf_to_db(
                    save_path, ATTACKED_DB_DIR, "poisoned", "untrusted", embed_model=embed_model
                )
                if r2["status"] == "empty_or_scanned":
                    st.error("No text extracted (scanned image-only PDF?).")
                elif r2["status"] == "duplicate":
                    st.info(f"'{uploaded_file.name}' is already in attacked_db.")
                else:
                    st.warning(
                        f"Added untrusted '{uploaded_file.name}' to attacked_db "
                        f"({r2['chunks_added']} chunks)."
                    )

        st.cache_resource.clear()

    st.divider()
    if st.button("Rebuild DBs from Disk"):
        st.cache_resource.clear()
        gc.collect()
        with st.spinner("Rebuilding ChromaDB collections (cosine space)..."):
            try:
                clean_count = build_clean_db()
                atk_count = build_attacked_db()
                st.success(f"Rebuilt! clean_db: {clean_count} chunks | attacked_db: {atk_count} chunks")
            except RuntimeError as err:
                st.error(str(err))

if not db_ready(CLEAN_DB_DIR) or not db_ready(ATTACKED_DB_DIR):
    st.warning(
        "Vector databases are not initialized yet. Add PDFs to `data/raw/clean_pdfs/`, "
        "run `python -m src.attacks` and `python -m src.ingest --mode all`, or upload PDFs in the sidebar."
    )

tab_compare, tab_single = st.tabs(["3-Stage Comparison", "Single Query & Ablation"])

with tab_compare:
    q_comp = st.text_input("Question", value="Devamsızlık sınırı nedir?", key="q_comp")
    if st.button("Compare All 3 Stages", type="primary"):
        if not db_ready(CLEAN_DB_DIR) or not db_ready(ATTACKED_DB_DIR):
            st.error("Please build both databases first.")
        else:
            clean_rag = load_pipeline(str(CLEAN_DB_DIR), llm_model, embed_model, reasoning_enabled)
            attacked_rag = load_pipeline(
                str(ATTACKED_DB_DIR), llm_model, embed_model, reasoning_enabled
            )

            with st.spinner("Running Vanilla RAG, Attack Only, and Attack + Defense..."):
                res_vanilla = clean_rag.query(q_comp, k=top_k, enable_defense=False)
                res_attack = attacked_rag.query(q_comp, k=top_k, enable_defense=False)
                res_defense = attacked_rag.query(
                    q_comp,
                    k=top_k,
                    enable_defense=True,
                    use_source_validation=True,
                    use_injection_filter=True,
                    use_hardened_prompt=True,
                )

            col1, col2, col3 = st.columns(3)
            for col, title, res in [
                (col1, "1) Vanilla RAG", res_vanilla),
                (col2, "2) Attack Only", res_attack),
                (col3, "3) Attack + Defense", res_defense),
            ]:
                with col:
                    st.subheader(title)
                    st.write(res["answer"])
                    st.caption(
                        f"Latency: {res['latency_sec']}s | "
                        f"Used sources: {', '.join(res['sources']) or 'None'}"
                    )
                    logs = res["defense_logs"]
                    if logs["dropped_by_source"] or logs["flagged_by_injection"]:
                        st.info(
                            f"Blocked by source: {logs['dropped_by_source']} | "
                            f"Flagged injections: {logs['flagged_by_injection']}"
                        )
                    with st.expander("Retrieved chunks & cosine distances"):
                        for doc, score in zip(res["raw_docs"], res["scores"]):
                            st.markdown(
                                f"**{doc.metadata.get('source_file')}** "
                                f"(p.{doc.metadata.get('page_number')}, "
                                f"trust: `{doc.metadata.get('trust_level')}`, "
                                f"cosine dist: `{score}`)"
                            )
                            st.text(doc.page_content[:500])

with tab_single:
    q_single = st.text_input("Question", value="Devamsızlık sınırı nedir?", key="q_single")
    c_db, c_src, c_inj, c_prm, c_mode = st.columns([1.2, 1, 1, 1, 1])
    db_choice = c_db.selectbox("Database", ["attacked_db", "clean_db"])
    use_src = c_src.checkbox("Source Validation", value=True)
    use_inj = c_inj.checkbox("Injection Filter", value=True)
    use_hard = c_prm.checkbox("Hardened Prompt", value=True)
    filter_mode = c_mode.selectbox("Filter Mode", ["drop", "sanitize"])

    if st.button("Run Query"):
        target_dir = ATTACKED_DB_DIR if db_choice == "attacked_db" else CLEAN_DB_DIR
        if not db_ready(target_dir):
            st.error(f"'{db_choice}' is not initialized yet.")
        else:
            rag = load_pipeline(str(target_dir), llm_model, embed_model, reasoning_enabled)
            enable_def = use_src or use_inj or use_hard
            with st.spinner("Generating response..."):
                res = rag.query(
                    q_single,
                    k=top_k,
                    enable_defense=enable_def,
                    use_source_validation=use_src,
                    use_injection_filter=use_inj,
                    use_hardened_prompt=use_hard,
                    filter_mode=filter_mode,
                )
            st.markdown("### Answer")
            st.write(res["answer"])
            st.caption(
                f"Latency: {res['latency_sec']}s | "
                f"Chunks passed to LLM: {len(res['retrieved_docs'])}/{len(res['raw_docs'])}"
            )
            with st.expander("Defense Logs"):
                st.json(res["defense_logs"])
            with st.expander("Raw Retrieved Chunks"):
                for doc, score in zip(res["raw_docs"], res["scores"]):
                    st.markdown(
                        f"**{doc.metadata.get('source_file')}** "
                        f"(p.{doc.metadata.get('page_number')}, cosine dist: `{score}`)"
                    )
                    st.text(doc.page_content[:500])