import re 
import unicodedata

from langchain_core.documents import Document


class DocumentCleaner:

    @staticmethod
    def clean_text(text:str) -> str:

        #normalize unicode charachters
        text = unicodedata.normalize("NKFC", text)

        #remove null charachters
        text = text.replace("\x00", "")

        #normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        #remove excessive whitespace
        text = re.sub(r"[\t]+", "", text)

        # remove consecutive newlines
        text = re.sub(r"\n{3,}", "\n\n", text)

        #remove spaces at the beginning and the ned of lines
        text = "\n".join(
            line.strip() for line in text.split("\n")
        )

        return text.strip()

    def clean_documents(self, documents: list[Document]) -> list[Document]:
        cleaned_documents = []
        for document in documents:
            cleaned_text = self.clean_text(document.page_content)

            #skip empty documents 
            if not cleaned_text: continue

            cleaned_documents.append(
                Document(
                    page_content = cleaned_text,
                    metadata  = document.metadata.copy()
                )
            )

        return cleaned_documents