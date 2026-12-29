from langchain_core.documents import Document 

from src.tech_assist_rag.app.rag.embeddings.service import EmbeddingService
from src.tech_assist_rag.app.rag.vectorstore.chroma import VectoreStore

class Retriever:

    def __init__(
            self, 
            embedding_service: EmbeddingService,
            vector_store: VectoreStore,
            top_k: int = 5
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        self.embedding_service = embedding_service
        self.vectore_store = vector_store
        self.top_k = top_k


    def retrieve(self, query:str, top_k:int | None = None) -> list[Document]:
        if not query.strip():
            raise ValueError("query cannot be empty")

        query_embedding = self.embedding_service.embed_query(query)

        documents = self.vectore_store.similarity_search(
            query_embedding=query_embedding,
            top_k= top_k or self.top_k
        )

        return documents 
    