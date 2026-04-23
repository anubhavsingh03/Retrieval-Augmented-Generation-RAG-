import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore


class RAGSearch:
    def __init__(self, data_dir: str = "data", store_dir: str = "faiss_store") -> None:
        load_dotenv()
        self.embedding_pipeline = EmbeddingPipeline()
        self.vector_store = FaissVectorStore(store_dir)

        if self.vector_store.exists():
            self.vector_store.load()
        else:
            documents = load_all_documents(data_dir)
            if not documents:
                raise ValueError("No documents were loaded from the data directory.")
            self.vector_store.build_from_documents(documents, self.embedding_pipeline)

        self.llm = self._create_llm()

    def _create_llm(self) -> ChatGroq | None:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            print("[WARN] GROQ_API_KEY not found. Falling back to extractive answers.")
            return None

        try:
            return ChatGroq(
                groq_api_key=groq_api_key,
                model_name="llama-3.1-8b-instant",
                temperature=0.1,
                max_tokens=512,
            )
        except Exception as exc:
            print(f"[WARN] Could not initialize Groq LLM: {exc}")
            return None

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        return self.vector_store.query(query, self.embedding_pipeline, top_k=top_k)

    def search_and_summarize(self, query: str, top_k: int = 3) -> str:
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return "No relevant documents found."

        context = "\n\n".join(result["content"] for result in results)
        if self.llm is None:
            return context[:1000] + ("..." if len(context) > 1000 else "")

        prompt = f"""Use the following context to answer the question concisely.

Context:
{context}

Question: {query}

Answer:"""

        try:
            return self.llm.invoke(prompt).content
        except Exception as exc:
            print(f"[WARN] LLM call failed, returning retrieved context instead: {exc}")
            return context[:1000] + ("..." if len(context) > 1000 else "")
