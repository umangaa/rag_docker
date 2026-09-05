from src.models import Document
from src.data_loader import load_single_file
from src.embedding import EmbeddingPipeline
from src.vector_store import VectorStore

from sqlalchemy.orm import Session
from pathlib import Path


def ingest_file(path: Path, db: Session, pipe: EmbeddingPipeline, store: VectorStore, owner_id: str | None = None, is_base: bool = False)->Document:
    documents = load_single_file(path)
    chunks = pipe.chunk_documents(documents)

    doc = Document(owner_id=owner_id, is_base=is_base, filename=path.name)
    db.add(doc)
    db.flush()
    
    for chunk in chunks:
        chunk.metadata["doc_id"] = doc.id

    try:
        emb = pipe.get_embeddings([chunk.page_content for chunk in chunks])
        store.add_documents(chunks, emb)
    except Exception:
        db.rollback()
        raise

    doc.chunk_count = len(chunks)

    db.commit()

    return doc

