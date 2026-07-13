import json
import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.user import User
from app.api.v1.auth import get_current_user
from app.services.vector_store import vector_store

logger = logging.getLogger(__name__)

router = APIRouter()


class DocumentInput(BaseModel):
    id: Optional[str] = None
    title: str
    content: str
    source: str = ""
    category: str = ""


class SearchResult(BaseModel):
    content: str
    metadata: dict
    distance: float


class SearchResponse(BaseModel):
    results: List[SearchResult]
    total: int


class StatsResponse(BaseModel):
    total_documents: int
    enabled: bool


@router.post("/upload", summary="Upload legal documents")
def upload_documents(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not vector_store.enabled:
        raise HTTPException(status_code=503, detail="Vector store is not enabled (missing dependencies)")

    content = file.file.read().decode("utf-8")
    documents = []

    if file.filename.endswith(".json"):
        data = json.loads(content)
        if isinstance(data, list):
            documents = data
        else:
            documents = [data]
    elif file.filename.endswith(".csv"):
        import csv
        import io
        reader = csv.DictReader(io.StringIO(content))
        for row in reader:
            documents.append({
                "id": row.get("id"),
                "title": row.get("title", ""),
                "content": row.get("content", ""),
                "source": row.get("source", ""),
                "category": row.get("category", ""),
            })
    elif file.filename.endswith(".txt"):
        documents.append({
            "title": file.filename,
            "content": content,
            "source": "upload",
            "category": "text",
        })
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format. Use .json, .csv, or .txt")

    valid_docs = [d for d in documents if d.get("content", "").strip()]
    if not valid_docs:
        raise HTTPException(status_code=400, detail="No valid documents found in file")

    count = vector_store.add_documents(valid_docs)
    return {"message": f"Successfully added {count} documents", "count": count}


@router.post("/documents", summary="Add documents via JSON body")
def add_documents(
    documents: List[DocumentInput],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not vector_store.enabled:
        raise HTTPException(status_code=503, detail="Vector store is not enabled (missing dependencies)")

    docs = [d.model_dump() for d in documents]
    count = vector_store.add_documents(docs)
    return {"message": f"Successfully added {count} documents", "count": count}


@router.get("/search", response_model=SearchResponse, summary="Search legal knowledge base")
def search_knowledge(
    q: str,
    top_k: Optional[int] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not vector_store.enabled:
        raise HTTPException(status_code=503, detail="Vector store is not enabled (missing dependencies)")

    results = vector_store.search(q, top_k=top_k)
    return SearchResponse(
        results=[SearchResult(**r) for r in results],
        total=len(results),
    )


@router.get("/stats", response_model=StatsResponse, summary="Get vector store statistics")
def get_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return StatsResponse(
        total_documents=vector_store.count(),
        enabled=vector_store.enabled,
    )


@router.delete("/clear", summary="Clear all legal documents")
def clear_knowledge(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    vector_store.delete_all()
    return {"message": "Vector store cleared"}
