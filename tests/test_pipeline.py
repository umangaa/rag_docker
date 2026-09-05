from src.data_loader import load_documents
from src.embedding import EmbeddingPipeline
from src.vector_store import VectorStore
from src.config import DATA_DIR
from src.search import RagRetriever
from src.generation import GenLLM


pipe = EmbeddingPipeline()
store = VectorStore()
retriever = RagRetriever(store, pipe)
llm = GenLLM()


def build_index():
    docs, failed = load_documents(DATA_DIR)
    print(f"loaded: {len(docs)} | failed: {len(failed)}")
    for name, err in failed:
        print(f"  {name}: {type(err).__name__}: {err}")

    chunks = pipe.chunk_documents(docs)
    print(f"chunks: {len(chunks)}")
    print(f"metadata: {chunks[0].metadata}")

    emb = pipe.get_embeddings([c.page_content for c in chunks])
    print(f"shape: {emb.shape}")

    store.add_documents(chunks, emb)
    print(f"stored: {store.collection.count()} | expected: {len(chunks)}")

    return store, pipe

def test_retrieval():

    docs = retriever.retrieve("what is scaled dot-product attention?")
    print([round(d['similarity_score'], 3) for d in docs])
    for d in docs:
        print(f"  {d['metadata']['source_file']} p.{d['metadata'].get('page')}")

def query(question: str) -> dict:
    docs = retriever.retrieve(question)
    result = llm.generate_response(question, docs)
    result["collection_size"] = store.collection.count()
    return result

if __name__ == "__main__":
    # build_index()
    # query("what is scaled dot-product attention?")
    result = query("What is happened in broad peak?")
    print(f"""Answer: {result.get('answer')}
Collection Size: {result.get('collection_size')}

""")