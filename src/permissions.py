from sqlalchemy import select, union
from sqlalchemy.orm import Session

from src.models import Document, DocumentShare, User

def accessible_doc_ids(db: Session, user: User):
    base = select(Document.id).where(Document.is_base.is_(True))
    owned = select(Document.id).where(Document.owner_id == user.id)
    shared = select(DocumentShare.document_id).where(DocumentShare.shared_with_user_id == user.id)

    rows = db.execute(union(base,owned,shared)).all()

    return [r[0] for r in rows]