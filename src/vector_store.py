import chromadb, os
import numpy as np
from typing import List, Any
import uuid
from src.config import VECTOR_STORE_DIR
from pathlib import Path

class VectorStore:
    def __init__(self,collection_name: str = "pdf_documents", persist_directory: str = VECTOR_STORE_DIR):
        self.collection_name = collection_name
        self.persist_directory = persist_directory


        #creating persistent chromadb client
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        #getting else creating client
        # self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                'description': "PDF document embedding for Rag",
                'hnsw:space': 'cosine',
                },
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):

        if len(documents) != len(embeddings):
            raise ValueError("doc and emb length mismastch")


        #preparing for db
        ids = []
        metadatas = []
        document_texts = []
        embedding_lists = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):

            # doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            doc_id = f"{doc.metadata['doc_id']}_{i}"
            ids.append(doc_id)

            # preparing metadata
            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadatas.append(metadata)

            # document context
            document_texts.append(doc.page_content)

            # embedding
            embedding_lists.append(embedding.tolist())


        self.collection.add(
            ids=ids,
            embeddings=embedding_lists,
            metadatas=metadatas,
            documents=document_texts
        )
    def query(self, embedding: np.ndarray, top_k: int = 5, doc_ids: list[str] | None = None) -> dict:

        if doc_ids is None:
            raise ValueError("Pass [] for no access")

        return self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
            where={"doc_id" : {"$in" : doc_ids}}
        )

