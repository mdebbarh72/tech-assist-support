from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import numpy as np

class EmbeddingService:

    def __init__(
            self, 
            model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
            batch_size: int = 32,
    ):
        if batch_size <= 0:
            raise ValueError("batch size must be positive")

        self.model = SentenceTransformer(model_name)
        self.batch_size  = batch_size
        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

    def embed_documents(
            self,
            documents: list[Document]
    ) -> np.ndarray:

        if not documents:
            return np.empty(
                (0, self.embedding_dimension),
                dtype = np.float32
            )

        texts = [doc.page_content for doc in documents]

        if any(not text.strip() for text in texts):
            raise ValueError("Documents cannot contain empty text")

        embeddings = self.model.encode_document(
            texts,
            batch_size = self.batch_size,
            show_progress_bar = True,
            normalize_embeddings = True,
            convert_to_numpy = True
        )

        return embeddings 

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("query cannot be empty")

        embedding = self.model.encode_query(
            query,
            normalaize_embeddings  = True,
            convert_to_numpy = True
        )

        return embedding.tolist()
