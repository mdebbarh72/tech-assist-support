from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharachterTextSplitter


class DocumentChunker:

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):

        if chunk_size <= 0: 
            raise ValueError("chunk size must be positive")

        if chunk_overlap < 0: 
            raise ValueError("chunk overlap can't be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk overlap must be smaller than chunk size")

        self.splitter = RecursiveCharachterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
            length_function = len,
            separators = ["\n\n", "\n", ".", " ", ""],
            add_start_index=True
        )

    def chunk_documents(self, documents : list[Document]) -> list[Document]:
        return self.splitter.split_documents(documents)