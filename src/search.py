from src.vector_store import VectorStore
from src.embedding import EmbeddingPipeline
from typing import Any

class RagRetriever:

    def __init__(self, vector_store: VectorStore, embedding_pipeline: EmbeddingPipeline):
        self.vector_store = vector_store
        self.embedding_pipeline = embedding_pipeline

    def retrieve(self, query: str, doc_ids : list[str], top_k: int = 5, score_threshold: float = 0.36) -> list[dict[str, Any]]:   #return list of dict

        print(f"Query embedding for query: '{query}'")

        query_embedding = self.embedding_pipeline.get_embeddings([query])[0]

        results = self.vector_store.query(query_embedding, top_k, doc_ids)

        retrieved_docs = []

        if results['documents'] and results['documents'][0]:
            documents = results['documents'][0]
            ids = results['ids'][0]
            distances = results['distances'][0]
            metadatas = results['metadatas'][0]

            for doc_id, doc, metadata, distance in zip(ids,documents, metadatas, distances):
                similarity_score = 1 - distance

                if similarity_score > score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'metadata': metadata,
                        'document': doc,
                        'distance': distance,
                        'similarity_score': similarity_score
                    })
            print(f"Retrieved {len(retrieved_docs)} documents.")
        else:
            print(f"Found 0 documents")    
        return retrieved_docs