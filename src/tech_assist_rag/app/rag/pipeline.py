import os 
from dotenv import load_dotenv
from pathlib import Path 

from langchain_groq import ChatGroq

from src.tech_assist_rag.app.rag.ingestion.loader import PdfLoader
from src.tech_assist_rag.app.rag.ingestion.cleaner import DocumentCleaner
from src.tech_assist_rag.app.rag.ingestion.chuncker import DocumentChunker

from src.tech_assist_rag.app.rag.embeddings.service import EmbeddingService
from src.tech_assist_rag.app.rag.retriever.service import Retriever
from src.tech_assist_rag.app.rag.vectorstore.chroma import VectoreStore

from src.tech_assist_rag.app.rag.prompts.templates import rag_prompt

load_dotenv()

class RagPipeline:

    def __init__(
            self, 
            llm_model = "llama-3.1-8b-instant",
            top_k: int= 5
    ):
        if not os.get_env("API_KEY"):
            raise ValueError("groq qpi key is missing")

        self.cleaner = DocumentCleaner()
        self.chunker = DocumentChunker()

        self.embedding_service = EmbeddingService()
        self.vector_store = VectoreStore()

        self.retriever  = Retriever(
            embedding_service=self.embedding_service,
            vector_store= self.vector_store,
            top_k= top_k
        )

        self.llm = ChatGroq(
            model = llm_model,
            temperature=0,
            max_retries=2
        )


    def ingest_pdf(self, file_path: str | Path  ) -> int:
        documents = PdfLoader(file_path).load()

        if not documents: return 0

        cleaned_documents = self.cleaner.clean_documents(documents)

        chunks = self.chunker.chunk_documents(cleaned_documents)

        if not chunks : return 0

        embeddings = self.embedding_service.embed_documents(chunks)

        self.vector_store.add_documents(chunks, embeddings)

        return len(chunks)


    def ask(self, question: str) -> str:

        if not question.strip():
            raise ValueError("question cant be empty")

        documents = self.retriever.retrieve(question)

        if not documents:
            return (
                "i dont have enough information for the provided question"
            )

        # format context
        context = "\n\n".join(
            f"""
                source : {doc.metadata.get('filename', 'unknown')}
                page: {doc.metadata.get('page', 'unknown')}
                content: {doc.page_content}
            """
            for doc in documents
        )

        # build prompt
        messages = rag_prompt.format_messages(
            context= context,
            question = question
        )

        # generate response 
        response = self.llm.invoke(messages)

        return response.content





