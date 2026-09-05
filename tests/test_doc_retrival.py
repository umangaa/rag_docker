from src.db import SessionLocal
from src.models import User, Document

from src.permissions import accessible_doc_ids

db = SessionLocal()

print("Documents: ",db.query(Document).count())
print("Accessible: ", accessible_doc_ids(db, db.query(User).first()))