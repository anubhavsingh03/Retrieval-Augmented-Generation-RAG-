import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class FaissVectorStore:
    def __init__(self, persist_dir: str = "faiss_store") -> None:
        self.persist_dir = Path(persist_dir)
        self.embedding_file = self.persist_dir / "embeddings.npy"
        self.document_file = self.persist_dir / "documents.pkl"
        self.embeddings: np.ndarray | None = None
        self.documents: List[Any] = []

    def exists(self) -> bool:
        return self.embedding_file.exists() and self.document_file.exists()

    def build_from_documents(self, documents: List[Any], embedding_pipeline: Any) -> None:
        chunks = embedding_pipeline.chunk_documents(documents)
        embeddings = embedding_pipeline.embed_chunks(chunks)

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.embedding_file, embeddings)
        with self.document_file.open("wb") as handle:
            pickle.dump(chunks, handle)

        self.embeddings = embeddings
        self.documents = chunks
        print(f"[INFO] Built vector store with {len(chunks)} chunks.")

    def load(self) -> None:
        if not self.exists():
            raise FileNotFoundError("Vector store files not found. Build the store first.")

        self.embeddings = np.load(self.embedding_file)
        with self.document_file.open("rb") as handle:
            self.documents = pickle.load(handle)

        print(f"[INFO] Loaded vector store with {len(self.documents)} chunks.")

    def query(self, query: str, embedding_pipeline: Any, top_k: int = 3) -> List[Dict[str, Any]]:
        if self.embeddings is None or not self.documents:
            self.load()

        query_embedding = embedding_pipeline.embed_query(query)
        document_embeddings = self.embeddings

        if document_embeddings is None or len(document_embeddings) == 0:
            return []

        doc_norms = np.linalg.norm(document_embeddings, axis=1)
        query_norm = np.linalg.norm(query_embedding)
        similarities = np.dot(document_embeddings, query_embedding) / (doc_norms * query_norm + 1e-10)

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for rank, index in enumerate(top_indices, start=1):
            document = self.documents[index]
            results.append(
                {
                    "rank": rank,
                    "score": float(similarities[index]),
                    "content": document.page_content,
                    "metadata": document.metadata,
                }
            )

        return results
