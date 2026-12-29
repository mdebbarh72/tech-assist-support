from pathlib import Path
import fitz 

from langchain_core.documents import Document


class PdfLoader:

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f" pdf not found: {self.file_path}"
            )

        if self.file_path.suffix.lower() != ".pdf":
            raise ValueError("file must be a pdf")

    def load(self) -> list[Document]:
        documents = []

        with fitz.open(self.file_path) as pdf:
            for page_number, page in enumerate(pdf, start= 1):
                text  = page.get_text("text")

                if not text.strip(): continue

                documents.append(
                    Document(
                        page_content = text, 
                        metadata={
                            "source" : str(self.file_path),
                            "filename" : self.file_path.name,
                            "page": page_number
                        }
                    )
                )

        return documents