import chromadb

import uuid
from pathlib import Path 

from langchain_core.documents import Document 

class VectoreStore:
    def __init__ (
            self,
            collection_name : str = "rag_document", 
            persist_directory: str = "./chroma_db"
    ):
        Path(persist_directory).mkdir(parents = True, exist_ok=True)

        self.client = chromadb.PersistentClient(path = persist_directory)

        self.collection = self.client.get_or_create_collection(
            name = collection_name,
            metadata= {"hnsw:space": "cosine"}
        )


    def add_documents(self, documents: list[Document], embeddings) -> None:
        if not documents: return

        if len(documents) != len(embeddings):
            raise ValueError(
                "documents and embeddings must have the same length"
            )

        ids = [ str(uuid.uuid4()) for _ in documents ]

        self.collection.add(
            ids = ids,
            documents = [doc.page_content for doc in documents],
            embeddings= embeddings.tolist(),
            metadatas=[ doc.metadata for doc in documents]
        )

    def similarity_search(self, query_embedding: list[float], top_k: int = 5) -> list[Document]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        documents = []

        if not results["documents"]: return documents

        for content, metadata in zip (
            results["documents"][0],
            results["metadatas"][0]
        ):
            documents.append(
                Document(
                    page_content= content,
                    metadata = metadata or {}
                )
            )

        return documents

    def delete_collection(self) -> None:
        self.client.delete_collection(name = self.collection.name)

    def count(self) -> int:
        return self.collection.count()

    def delete_documents(self, ids: list[str]) -> None:
        if ids:
            self.collection.delete(ids=ids)