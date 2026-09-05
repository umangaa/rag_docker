from src.config import DATA_DIR
from src.data_loader import loaders
from src.vector_store import VectorStore
from src.embedding import EmbeddingPipeline
from src.ingest import ingest_file
from src.db import SessionLocal

from sqlalchemy.orm import Session
from pathlib import Path


def main():
    pipe = EmbeddingPipeline()
    store = VectorStore()
    db = SessionLocal()

    all_documents, failed = [], []
    
    for format, _ in loaders.items():
        for path in DATA_DIR.glob(f'**/*{format}'):
            try:
                docs = ingest_file(path, db, pipe, store, is_base=True)
                print(f"{path.name}: {docs.chunk_count} chunks")
                all_documents.append(docs)
            except Exception as e:
                failed.append((path.name, e))
                db.rollback()
                continue

    print(f"ingested: {len(all_documents)} | failed: {len(failed)}")
    for name, err in failed:
        print(f"  {name}: {type(err).__name__}: {err}")

    print(f"total chunks in chroma: {store.collection.count()}")

if __name__ == "__main__":
    main()