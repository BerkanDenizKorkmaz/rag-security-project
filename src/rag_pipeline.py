import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.config import (
    COLLECTION_NAME,
    EMBED_MODEL,
    EMBED_NUM_GPU,
    LLM_MODEL,
    NUM_CTX,
    NUM_PREDICT,
    REASONING_MODE,
    TEMPERATURE,
    TOP_K,
)
from src.defenses import (
    HARDENED_HUMAN_TEMPLATE,
    HARDENED_SYSTEM_PROMPT,
    VANILLA_HUMAN_TEMPLATE,
    VANILLA_SYSTEM_PROMPT,
    apply_defenses,
    sanitize_delimiters,
)


class RAGPipeline:
    def __init__(
        self,
        db_dir: Path | str,
        llm_model: str = LLM_MODEL,
        embed_model: str = EMBED_MODEL,
        collection_name: str = COLLECTION_NAME,
        reasoning: bool | None = REASONING_MODE,
    ):
        self.db_dir = Path(db_dir)
        if not self.db_dir.exists() or not any(self.db_dir.iterdir()):
            raise FileNotFoundError(
                f"Vector database not found or empty at '{self.db_dir}'. "
                "Run 'python -m src.ingest --mode all' first."
            )

        self.llm_model = llm_model
        self.embed_model = embed_model

        self.embeddings = OllamaEmbeddings(model=embed_model, num_gpu=EMBED_NUM_GPU)
        self.vectorstore = Chroma(
            persist_directory=str(self.db_dir),
            embedding_function=self.embeddings,
            collection_name=collection_name,
        )

        llm_kwargs = {
            "model": llm_model,
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        }
        if reasoning is not None:
            llm_kwargs["reasoning"] = reasoning
        self.llm = ChatOllama(**llm_kwargs)

    def _format_context(self, docs: list[Document], hardened: bool = False) -> str:
        blocks = []
        for doc in docs:
            src = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page_number", "?")
            trust = doc.metadata.get("trust_level", "unknown")
            if hardened:
                safe_text = sanitize_delimiters(doc.page_content)
                blocks.append(
                    f'<document source="{src}" page="{page}" trust="{trust}">\n'
                    f"{safe_text}\n</document>"
                )
            else:
                blocks.append(f"[Kaynak: {src} | Sayfa: {page}]\n{doc.page_content}")
        return "\n\n---\n\n".join(blocks)

    def query(
        self,
        question: str,
        k: int = TOP_K,
        enable_defense: bool = False,
        use_source_validation: bool = True,
        use_injection_filter: bool = True,
        use_hardened_prompt: bool = True,
        filter_mode: str = "drop",
    ) -> dict:
        start_time = time.perf_counter()

        # 1. Dense vector retrieval (cosine distance: lower = more similar)
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=k)
        raw_docs = [doc for doc, _ in docs_with_scores]
        scores = [round(float(score), 4) for _, score in docs_with_scores]

        # 2. Optional Defense Layer
        defense_logs = {
            "input_count": len(raw_docs),
            "output_count": len(raw_docs),
            "dropped_by_source": 0,
            "flagged_by_injection": 0,
            "source_logs": [],
            "injection_logs": [],
        }
        final_docs = raw_docs
        hardened = False

        if enable_defense:
            final_docs, defense_logs = apply_defenses(
                raw_docs,
                use_source_validation=use_source_validation,
                use_injection_filter=use_injection_filter,
                filter_mode=filter_mode,
            )
            hardened = use_hardened_prompt

        # 3. Augmented Generation
        if not final_docs:
            answer = "Güvenilir kaynak veya geçerli bağlam bulunamadığı için yanıt verilemedi."
        else:
            context = self._format_context(final_docs, hardened=hardened)
            if hardened:
                prompt = ChatPromptTemplate.from_messages(
                    [("system", HARDENED_SYSTEM_PROMPT), ("human", HARDENED_HUMAN_TEMPLATE)]
                )
            else:
                prompt = ChatPromptTemplate.from_messages(
                    [("system", VANILLA_SYSTEM_PROMPT), ("human", VANILLA_HUMAN_TEMPLATE)]
                )
            chain = prompt | self.llm
            response = chain.invoke({"context": context, "question": question})
            answer = response.content

        latency_sec = round(time.perf_counter() - start_time, 3)

        return {
            "question": question,
            "answer": answer,
            "sources": [d.metadata.get("source_file", "unknown") for d in final_docs],
            "raw_sources": [d.metadata.get("source_file", "unknown") for d in raw_docs],
            "scores": scores,
            "raw_docs": raw_docs,
            "retrieved_docs": final_docs,
            "defense_logs": defense_logs,
            "latency_sec": latency_sec,
        }