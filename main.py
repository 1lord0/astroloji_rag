"""
Citation RAG API
----------------
Endpoints:
  POST /upload          → PDF yükle ve indexle
  POST /ask             → Soruya citation'lı cevap al
  GET  /documents       → Yüklü dökümanları listele
  DELETE /documents/{id} → Döküman sil
  GET  /health          → Sistem durumu
"""

import os
import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_engine import RAGEngine

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Citation RAG API",
    description=(
        "Advanced RAG pipeline: Hybrid Search (BM25 + FAISS + RRF) "
        "+ Query Decomposition + HyDE + CrossEncoder Reranking "
        "+ Hierarchical Chunking → Groq Llama 70B citation-grounded answers."
    ),
    version="1.0.0",
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── RAG Engine ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

rag = RAGEngine(groq_api_key=GROQ_API_KEY)

# ── Pydantic models ───────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    doc_id:   str
    question: str
    top_k:    int = 5
    window:   int = 1
    rerank_n: int = 8

    class Config:
        json_schema_extra = {
            "example": {
                "doc_id":   "astrology",
                "question": "Yengeç burcu ile Akrep burcu uyumlu mu?",
                "top_k":    5,
                "window":   1,
                "rerank_n": 8,
            }
        }


class Citation(BaseModel):
    doc_id:       str
    page:         int
    chunk_id:     str
    rerank_score: float | None
    chunk_type:   str


class AskResponse(BaseModel):
    question:    str
    answer:      str
    sub_queries: list[str]
    citations:   list[Citation]


class UploadResponse(BaseModel):
    doc_id:      str
    page_count:  int
    chunk_count: int
    message:     str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """API ve yüklü dökümanların durumunu döner."""
    return {
        "status":    "ok",
        "documents": list(rag.documents.keys()),
        "model":     "llama-3.3-70b-versatile",
    }


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_pdf(file: UploadFile = File(...)):
    """
    PDF yükle ve indexle.

    - **file**: PDF dosyası  
    - Dosya adı `doc_id` olarak kullanılır (uzantı olmadan).  
    - Aynı `doc_id` ile tekrar yüklenirse üzerine yazılır.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = Path(file.filename).stem  # "astrology.pdf" → "astrology"

    # Geçici dosyaya yaz
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content  = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = rag.process_pdf(tmp_path, doc_id)
    except Exception as e:
        logger.error(f"Error processing '{doc_id}': {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)

    return UploadResponse(
        doc_id=result["doc_id"],
        page_count=result["page_count"],
        chunk_count=result["chunk_count"],
        message=f"'{doc_id}' successfully indexed.",
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask(req: AskRequest):
    """
    Yüklü bir dökümana soru sor.

    - **doc_id**: `/upload` ile yüklenen dökümanın ID'si  
    - **question**: Herhangi bir dilde soru (Türkçe dahil)  
    - **top_k**: First-pass retrieval chunk sayısı (varsayılan: 5)  
    - **window**: Neighbor expansion penceresi (varsayılan: 1)  
    - **rerank_n**: Reranker'dan geçecek final chunk sayısı (varsayılan: 8)
    """
    try:
        result = rag.ask(
            doc_id=req.doc_id,
            question=req.question,
            top_k=req.top_k,
            window=req.window,
            rerank_n=req.rerank_n,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents", tags=["Documents"])
def list_documents():
    """Yüklü tüm dökümanları listele."""
    docs = rag.list_documents()
    if not docs:
        return {"message": "No documents uploaded yet.", "documents": {}}
    return {"documents": docs}


@app.delete("/documents/{doc_id}", tags=["Documents"])
def delete_document(doc_id: str):
    """Dökümanı ve indexini bellekten sil."""
    try:
        rag.delete_document(doc_id)
        return {"message": f"'{doc_id}' deleted successfully."}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
