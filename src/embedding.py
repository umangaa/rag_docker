from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingPipeline:

    def __init__(self, model_name : str = "all-MiniLM-L6-v2", chunk_size: int = 650, chunk_overlap: int = 130):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)

    def chunk_documents(self, documents : List[Any]) -> List[Any]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len,
            separators=["\n\n", "\n", " ", ""]
            )

        split_doc = text_splitter.split_documents(documents)

        return split_doc

    def get_embeddings(self, text) -> np.ndarray:
        return self.model.encode(text, show_progress_bar=True)

    def get_embedding_dimensions(self) -> int:
        return self.model.get_embedding_dimension()
