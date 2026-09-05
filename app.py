from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.exc import IntegrityError
from pathlib import Path
import tempfile
import shutil
import json

from src.models import Conversation, Message, User, Document, DocumentShare
from src.embedding import EmbeddingPipeline
from src.vector_store import VectorStore
from src.search import RagRetriever
from src.generation import GenLLM
from src.db import get_db
from src.auth import hash_password, verify_password, create_token, get_current_user
from src.permissions import accessible_doc_ids
from src.data_loader import loaders
from src.config import MAX_UPLOAD_MB, MAX_DOCS_PER_USER
from src.ingest import ingest_file


pipe = EmbeddingPipeline()
store = VectorStore()
retriever = RagRetriever(store, pipe)
llm = GenLLM()
app = FastAPI()

class MessageRequest(BaseModel):
    question : str
    top_K : int = Field(4, ge=1, le=10)

class Source(BaseModel):
    file : str
    page : int | None = None
    score : float
    text : str | None = None

class QueryResponse(BaseModel):
    answer : str
    sources : list[Source]
    retrieved_count : int
    collection_size : int

class RegisterRequest(BaseModel):
    email : str
    password : str = Field(min_length=8,max_length=72)

class ShareRequest(BaseModel):
    email: str

@app.post('/conversations')
def create_conversation(current_user:User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = Conversation(user_id=current_user.id)
    db.add(conv)
    db.commit()
    return {"conversation_id" : conv.id}


@app.post('/conversations/{conv_id}/messages', response_model=QueryResponse)
def send_message(conv_id : str,  request : MessageRequest, current_user : User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conv_id)

    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(404, "Conversation not found")

    history = [{"role": m.role, "content": m.content} for m in conv.messages]

    if not history:
        conv.title = request.question[:60]

    search_query = request.question if not history else llm.condense(history, request.question)

    # documents pipeline
    doc_ids = accessible_doc_ids(db=db, user=current_user)
    docs = retriever.retrieve(query=search_query, top_k=request.top_K, doc_ids=doc_ids)
    result = llm.generate_response(query=request.question, retrieved_doc=docs, history=history)
    result["collection_size"] = store.collection.count()

    db.add(Message(conversation_id=conv_id, role="user", content=request.question))
    db.add(Message(conversation_id=conv_id, role="assistant", content=result["answer"], sources=result["sources"]))
    db.commit()

    return result


@app.post('/auth/register')
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    user = User(email=req.email, hashed_password=hash_password(req.password))
    db.add(user)

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(400, "Email already registered")
    return {'id': user.id, 'email': user.email}

@app.post('/auth/login')
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == form.username).first()
    if user is None or not verify_password(form.password, user.hashed_password):
        raise HTTPException(401, "Incorrect email or password")
    return {"access_token": create_token(user.id), "token_type": "bearer"}

@app.post('/documents')
def upload_documents(file: UploadFile = File(...), current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    owned_num = db.query(Document).filter(Document.owner_id ==  current_user.id).count()
    size = file.size
    if owned_num >= MAX_DOCS_PER_USER:
        raise HTTPException(400, f"Limit of {MAX_DOCS_PER_USER} documents reached")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in loaders:
        raise HTTPException(400, f"Unsupported file type: {suffix.lstrip('.')}")
    
    if size is not None and size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeded {MAX_UPLOAD_MB} MB.")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / file.filename

        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        try:
            doc = ingest_file(path=path,db=db, pipe=pipe, store=store,owner_id=current_user.id)
        except Exception:
            db.rollback()
            raise

    return {"id": doc.id, "filename": doc.filename, "chunk_count": doc.chunk_count}

@app.post('/documents/{doc_id}/share')
def share_document(share_with: ShareRequest, doc_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if doc is None or doc.owner_id != current_user.id:
        raise HTTPException(404, "Document not Found")
    target = (db.query(User).filter(share_with.email == User.email)).first()
    if target is None:
        raise HTTPException(404, "User not found")
    db.add(DocumentShare(document_id=doc_id, shared_with_user_id=target.id))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(400, "Already shared with this user")

    return {"shared_with": target.email}

@app.post('/conversations/{conv_id}/messages/stream')
def send_message_stream(conv_id:str, request: MessageRequest,current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conv_id)
    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(404, "Conversation not found")

    history = [{"role": c.role, "content": c.content} for c in conv.messages]

    if not history:
        conv.title = request.question[:60]


    search_query = request.question if not history else llm.condense(history, request.question)

    doc_ids = accessible_doc_ids(db,current_user)
    docs = retriever.retrieve(search_query, doc_ids=doc_ids)

    sources = [
        {
            "file": doc['metadata']['source_file'],
            "page": doc['metadata'].get('page'),
            "score": doc['similarity_score'],
            "text": doc['document']
        }
        for doc in docs
    ]
    def event_stream():
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        parts = []
        for token in llm.stream_response(request.question, docs, history=history):
            parts.append(token)
            yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"

        answer = "".join(parts)
        db.add(Message(conversation_id=conv_id, role="user", content=request.question))
        db.add(Message(conversation_id=conv_id, role="assistant",
                       content=answer, sources=sources))
        db.commit()

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get('/documents')
def list_documents(current_user: User = Depends(get_current_user), db : Session = Depends(get_db)):
    doc_ids = accessible_doc_ids(db, current_user)
    docs = db.query(Document).filter(Document.id.in_(doc_ids)).all()
    return [
    {
        "id": doc.id,
        "filename": doc.filename,
        "chunk_count": doc.chunk_count,
        "is_base": doc.is_base,
        "is_mine": doc.owner_id == current_user.id,
    }
    for doc in docs
    ]


@app.get('/auth/me')
def me(current_user: User = Depends(get_current_user)):
    return {"id": current_user.id, "email": current_user.email}


@app.get("/collection_count")
def collection_count():
    return {"collection_size":store.collection.count()}


@app.get("/conversations")
def list_conversations(current_user: User = Depends(get_current_user) ,db:Session = Depends(get_db)):
    convs = (db.query(Conversation)
            .filter(Conversation.user_id == current_user.id)
            .order_by(Conversation.created_at.desc())
            .all()
            )

    return [{"id": c.id, "title": c.title or "Untitled", "created_at": c.created_at} for c in convs]


@app.get("/conversations/{conv_id}/messages")
def get_messages(conv_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conv_id)

    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(404, "Conversation not found")

    return [{"role": m.role, "content": m.content, "sources": m.sources} for m in conv.messages]

@app.get("/documents/{doc_id}/shares")
def list_shares(doc_id: str, current_user : User = Depends(get_current_user), db : Session = Depends(get_db)):
    doc = db.get(Document, doc_id)

    if doc is None or current_user.id != doc.owner_id:
        raise HTTPException(404, "Document not found")

    rows = (
        db.query(DocumentShare.shared_with_user_id, User.email)
        .join(User, User.id == DocumentShare.shared_with_user_id)
        .filter(DocumentShare.document_id == doc_id)
        .all()
    )
    return[{"user_id": uid, "email": email} for uid, email in rows]
    


@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conv_id)

    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(404, "Conversation not found")

    db.delete(conv)
    db.commit()
    return {"deleted": conv_id}

@app.delete('/documents/{doc_id}/share/{user_id}')
def revoke_share(user_id: str, doc_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.get(Document,doc_id)
    if doc is None or doc.owner_id != current_user.id:
        raise HTTPException(404, "Document not found")

    #case already not shared
    share = db.get(DocumentShare, (doc_id,user_id))

    if share is None:
        raise HTTPException(404, "Share not found")

    #revoke
    db.delete(share)
    db.commit()
    return {"revoked": user_id}

@app.delete("/documents/{doc_id}")
def delete_document(doc_id : str, current_user : User = Depends(get_current_user), db : Session = Depends(get_db)):
    # store.collection.get(where={"doc_id":doc_id})
    doc = db.get(Document,doc_id)
    if doc is None or doc.owner_id != current_user.id:
        raise HTTPException(404, "Document not found")

    store.collection.delete(where={"doc_id":doc_id})

    db.delete(doc)
    db.commit()
    return {"deleted": doc_id}

    
    