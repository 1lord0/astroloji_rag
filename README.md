# Citation RAG API

Advanced Retrieval-Augmented Generation pipeline with citation-grounded answers.

## Pipeline

```
Query
  → Query Decomposition        (3-5 sub-queries via Llama 70B)
  → Hybrid Retrieval           (BM25 + FAISS + RRF) × each sub-query
  → HyDE Retrieval             (hypothetical doc embedding)
  → Neighbor Expansion         (±window context chunks)
  → CrossEncoder Reranking     (ms-marco-MiniLM-L-6-v2)
  → Groq Llama 70B             (citation-grounded answer)
```

### Techniques used

| Technique | Purpose |
|---|---|
| Hybrid Search (BM25 + FAISS) | Keyword + semantic retrieval |
| RRF (Reciprocal Rank Fusion) | Merge ranked lists without score normalization |
| Query Decomposition | Split complex questions into targeted sub-queries |
| HyDE | Embed a hypothetical answer to improve retrieval vector |
| Neighbor Expansion | Add surrounding chunks for context continuity |
| CrossEncoder Reranking | Re-score with full query-document attention |
| Hierarchical Chunking | Section + document summaries for macro questions |

## Setup

```bash
git clone https://github.com/your-username/citation-rag
cd citation-rag

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# .env dosyasına GROQ_API_KEY ekle
```

## Run

```bash
uvicorn main:app --reload
```

API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Usage

### 1. Upload a PDF

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

Response:
```json
{
  "doc_id": "your_document",
  "page_count": 120,
  "chunk_count": 480,
  "message": "'your_document' successfully indexed."
}
```

### 2. Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "your_document",
    "question": "Your question here",
    "top_k": 5,
    "window": 1,
    "rerank_n": 8
  }'
```

Response:
```json
{
  "question": "Your question here",
  "answer": "Citation-grounded answer [your_document | page 42]",
  "sub_queries": ["sub-query 1", "sub-query 2", "sub-query 3"],
  "citations": [
    {
      "doc_id": "your_document",
      "page": 42,
      "chunk_id": "your_document_p42_c1",
      "rerank_score": 8.432,
      "chunk_type": "child"
    }
  ]
}
```

### 3. List documents

```bash
curl http://localhost:8000/documents
```

### 4. Delete a document

```bash
curl -X DELETE http://localhost:8000/documents/your_document
```

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `top_k` | 5 | Number of chunks per sub-query in first-pass retrieval |
| `window` | 1 | Neighbor expansion window (±N chunks) |
| `rerank_n` | 8 | Final chunks sent to LLM after reranking |

**Tuning guide:**
- Short documents (< 50 pages): `top_k=3, window=1, rerank_n=6`
- Long documents (> 200 pages): `top_k=8, window=2, rerank_n=10`
- General / macro questions: increase `top_k`, use `window=0`
- Specific factual questions: `top_k=5, window=1` works well

## Notes

- Multiple PDFs can be uploaded and queried independently via `doc_id`
- All indexes are stored in memory — restarting the server clears them
- Model: `llama-3.3-70b-versatile` via Groq API
- Embedding model: `all-MiniLM-L6-v2` (local, no API key needed)
- Reranker: `ms-marco-MiniLM-L-6-v2` (local)
