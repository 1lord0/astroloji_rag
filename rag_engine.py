"""
Citation-Grounded Advanced RAG Engine
--------------------------------------
Pipeline:
  Query → Decomposition → Hybrid Retrieval (BM25 + FAISS + RRF)
        → HyDE Retrieval → Neighbor Expansion → CrossEncoder Rerank
        → Groq Llama 70B → Citation-grounded answer
"""

import os
import json
import logging
import numpy as np
import faiss
import tiktoken

from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import Groq

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_MODEL   = "llama-3.3-70b-versatile"
CHUNK_SIZE   = 300   # token
OVERLAP      = 50    # token
SECTION_SIZE = 10    # sayfa başına section summary


class RAGEngine:
    def __init__(self, groq_api_key: str):
        self.client  = Groq(api_key=groq_api_key)
        self.enc     = tiktoken.get_encoding("cl100k_base")

        logger.info("Loading embedding model...")
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        logger.info("Loading reranker...")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # doc_id → { chunks, faiss_index, bm25_index, page_count, chunk_count }
        self.documents: dict = {}
        logger.info("RAGEngine ready.")

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════════════════════

    def process_pdf(self, pdf_path: str, doc_id: str) -> dict:
        """PDF'i indexle. Birden fazla PDF desteklenir."""
        logger.info(f"Processing '{doc_id}'...")

        pages      = self._read_pages(pdf_path, doc_id)
        chunks     = self._create_chunks(pages, doc_id)

        logger.info(f"Creating hierarchical summaries ({len(pages)} pages)...")
        summaries  = self._create_summaries(pages, doc_id, start_index=len(chunks))
        all_chunks = chunks + summaries

        logger.info("Building embeddings + FAISS...")
        embeddings  = self._embed(all_chunks)
        faiss_idx   = self._build_faiss(embeddings)
        bm25_idx    = self._build_bm25(all_chunks)

        self.documents[doc_id] = {
            "chunks":      all_chunks,
            "faiss_index": faiss_idx,
            "bm25_index":  bm25_idx,
            "page_count":  len(pages),
            "chunk_count": len(all_chunks),
        }

        logger.info(f"'{doc_id}' indexed: {len(pages)} pages, {len(all_chunks)} chunks.")
        return {
            "doc_id":      doc_id,
            "page_count":  len(pages),
            "chunk_count": len(all_chunks),
        }

    def ask(
        self,
        doc_id:   str,
        question: str,
        top_k:    int = 5,
        window:   int = 1,
        rerank_n: int = 8,
    ) -> dict:
        """Soruya citation'lı cevap üret."""
        if doc_id not in self.documents:
            raise ValueError(f"Document '{doc_id}' not found. Upload it first via POST /upload.")

        doc = self.documents[doc_id]

        # 1) Query decomposition
        sub_queries = self._decompose(question)
        logger.info(f"Sub-queries: {sub_queries}")

        # 2) Hybrid retrieval for each sub-query
        seen: dict = {}
        for q in sub_queries:
            for chunk in self._hybrid(doc, q, top_k):
                cid = chunk["id"]
                if cid not in seen or chunk.get("rrf_score", 0) > seen[cid].get("rrf_score", 0):
                    seen[cid] = chunk

        # 3) HyDE retrieval for original question
        for chunk in self._hyde(doc, question, top_k):
            cid = chunk["id"]
            if cid not in seen or chunk.get("rrf_score", 0) > seen[cid].get("rrf_score", 0):
                seen[cid] = chunk

        first_results = sorted(seen.values(), key=lambda c: c.get("rrf_score", 0), reverse=True)[: top_k * 2]

        # 4) Neighbor expansion
        expanded = self._expand(doc["chunks"], first_results, window)
        logger.info(f"First pass: {len(first_results)} | Expanded: {len(expanded)}")

        # 5) CrossEncoder rerank
        reranked = self._rerank(question, expanded, rerank_n)
        logger.info(f"After rerank: {len(reranked)} chunks sent to LLM.")

        # 6) Generate answer
        context = self._format_context(reranked)
        answer  = self._generate(question, context)

        return {
            "question":    question,
            "answer":      answer,
            "sub_queries": sub_queries,
            "citations": [
                {
                    "doc_id":       c["doc_id"],
                    "page":         c["page"],
                    "chunk_id":     c["id"],
                    "rerank_score": c.get("rerank_score"),
                    "chunk_type":   c.get("chunk_type", "child"),
                }
                for c in reranked
            ],
        }

    def list_documents(self) -> dict:
        return {
            doc_id: {
                "page_count":  d["page_count"],
                "chunk_count": d["chunk_count"],
            }
            for doc_id, d in self.documents.items()
        }

    def delete_document(self, doc_id: str) -> None:
        if doc_id not in self.documents:
            raise ValueError(f"Document '{doc_id}' not found.")
        del self.documents[doc_id]

    # ══════════════════════════════════════════════════════════════════════════
    # PDF PARSING
    # ══════════════════════════════════════════════════════════════════════════

    def _read_pages(self, pdf_path: str, doc_id: str) -> list:
        reader = PdfReader(pdf_path)
        pages  = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"doc_id": doc_id, "page": i + 1, "text": text})
        return pages

    # ══════════════════════════════════════════════════════════════════════════
    # CHUNKING
    # ══════════════════════════════════════════════════════════════════════════

    def _create_chunks(self, pages: list, doc_id: str) -> list:
        all_chunks   = []
        global_index = 0

        for page in pages:
            tokens    = self.enc.encode(page["text"])
            start     = 0
            local_idx = 0

            while start < len(tokens):
                end        = min(start + CHUNK_SIZE, len(tokens))
                chunk_text = self.enc.decode(tokens[start:end])

                all_chunks.append({
                    "id":                f"{doc_id}_p{page['page']}_c{local_idx}",
                    "doc_id":            doc_id,
                    "page":              page["page"],
                    "chunk_index":       global_index,
                    "local_chunk_index": local_idx,
                    "text":              chunk_text,
                    "start_token":       start,
                    "end_token":         end,
                })
                global_index += 1
                local_idx    += 1

                if end == len(tokens):
                    break
                start += CHUNK_SIZE - OVERLAP

        return all_chunks

    def _create_summaries(self, pages: list, doc_id: str, start_index: int) -> list:
        summaries = []
        idx       = start_index

        # Section summaries
        for i in range(0, len(pages), SECTION_SIZE):
            section    = pages[i: i + SECTION_SIZE]
            text       = "\n\n".join(p["text"] for p in section)
            start_page = section[0]["page"]
            end_page   = section[-1]["page"]
            summary    = self._summarize(text, "section")

            summaries.append({
                "id":                f"{doc_id}_section_{start_page}_{end_page}",
                "doc_id":            doc_id,
                "page":              start_page,
                "page_end":          end_page,
                "chunk_index":       idx,
                "local_chunk_index": 0,
                "text":              summary,
                "chunk_type":        "section_summary",
                "start_token":       0,
                "end_token":         0,
            })
            idx += 1
            logger.info(f"  Section summary: pages {start_page}-{end_page} done.")

        # Document summary
        sample      = "\n\n".join(p["text"] for p in pages[:15]) + "\n\n" + "\n\n".join(p["text"] for p in pages[-5:])
        doc_summary = self._summarize(sample, "document")

        summaries.append({
            "id":                f"{doc_id}_doc_summary",
            "doc_id":            doc_id,
            "page":              1,
            "page_end":          pages[-1]["page"],
            "chunk_index":       idx,
            "local_chunk_index": 0,
            "text":              doc_summary,
            "chunk_type":        "doc_summary",
            "start_token":       0,
            "end_token":         0,
        })

        return summaries

    def _summarize(self, text: str, summary_type: str = "section") -> str:
        instruction = (
            "Write a comprehensive 5-7 sentence English summary of this entire document."
            if summary_type == "document"
            else "Write a concise 3-4 sentence English summary of this section."
        )
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user",   "content": text[:4000]},
            ],
            temperature=0,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()

    # ══════════════════════════════════════════════════════════════════════════
    # INDEXING
    # ══════════════════════════════════════════════════════════════════════════

    def _embed(self, chunks: list) -> np.ndarray:
        texts = [c["text"] for c in chunks]
        emb   = self.embedder.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        return np.array(emb, dtype="float32")

    def _build_faiss(self, embeddings: np.ndarray) -> faiss.IndexFlatIP:
        idx = faiss.IndexFlatIP(embeddings.shape[1])
        idx.add(embeddings)
        return idx

    def _build_bm25(self, chunks: list) -> BM25Okapi:
        corpus = [c["text"].lower().split() for c in chunks]
        return BM25Okapi(corpus)

    # ══════════════════════════════════════════════════════════════════════════
    # RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    def _hybrid(self, doc: dict, query: str, top_k: int) -> list:
        """BM25 + FAISS → RRF."""
        all_chunks = doc["chunks"]

        # FAISS
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")
        _, faiss_idx = doc["faiss_index"].search(q_emb, top_k * 3)
        faiss_ranked = [all_chunks[i]["id"] for i in faiss_idx[0]]

        # BM25
        bm25_scores  = doc["bm25_index"].get_scores(query.lower().split())
        bm25_idx     = np.argsort(bm25_scores)[::-1][: top_k * 3]
        bm25_ranked  = [all_chunks[i]["id"] for i in bm25_idx]

        # RRF
        rrf = self._rrf([faiss_ranked, bm25_ranked])
        top = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:top_k]

        id_map  = {c["id"]: c for c in all_chunks}
        results = []
        for cid in top:
            chunk = id_map[cid].copy()
            chunk["rrf_score"] = round(rrf[cid], 6)
            results.append(chunk)
        return results

    def _hyde(self, doc: dict, question: str, top_k: int) -> list:
        """Hypothetical Document Embedding retrieval."""
        hypo = self._hypothetical_doc(question)
        return self._hybrid(doc, hypo, top_k)

    def _rrf(self, lists: list, k: int = 60) -> dict:
        scores: dict = {}
        for lst in lists:
            for rank, doc_id in enumerate(lst):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
        return scores

    def _expand(self, all_chunks: list, top_chunks: list, window: int) -> list:
        expanded: dict = {}

        for chunk in top_chunks:
            if chunk.get("chunk_type") in ("section_summary", "doc_summary"):
                expanded[chunk["id"]] = chunk
                continue

            center = chunk["chunk_index"]
            for i in range(center - window, center + window + 1):
                if 0 <= i < len(all_chunks):
                    nb = all_chunks[i]
                    if nb["doc_id"] == chunk["doc_id"] and nb.get("chunk_type") not in ("section_summary", "doc_summary"):
                        expanded[nb["id"]] = nb

        return sorted(expanded.values(), key=lambda c: (c["page"], c["local_chunk_index"]))

    def _rerank(self, query: str, chunks: list, top_n: int) -> list:
        pairs  = [(query, c["text"]) for c in chunks]
        scores = self.reranker.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = round(float(score), 4)
        return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_n]

    # ══════════════════════════════════════════════════════════════════════════
    # LLM CALLS
    # ══════════════════════════════════════════════════════════════════════════

    def _decompose(self, question: str) -> list:
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a query decomposition assistant. "
                        "Break the user's question into 3-5 specific English search queries "
                        "that together would help answer it. "
                        "Each query should target a different aspect or entity. "
                        "Return ONLY a JSON array of strings, no explanation. "
                        'Example: ["Cancer zodiac traits", "Scorpio zodiac traits", "Cancer Scorpio compatibility"]'
                    ),
                },
                {"role": "user", "content": question},
            ],
            temperature=0,
            max_tokens=300,
        )
        raw = response.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(raw)

    def _hypothetical_doc(self, question: str) -> str:
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You MUST write in English only. "
                        "Write a short factual English paragraph (3-5 sentences) "
                        "that directly answers the question. "
                        "Write as if you found this in a reference book. "
                        "Return only the English paragraph, nothing else."
                    ),
                },
                {"role": "user", "content": question},
            ],
            temperature=0.2,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()

    def _format_context(self, chunks: list) -> str:
        parts = []
        for c in chunks:
            ctype = c.get("chunk_type", "child")
            if ctype == "doc_summary":
                tag = f"[{c['doc_id']} | DOCUMENT SUMMARY]"
            elif ctype == "section_summary":
                tag = f"[{c['doc_id']} | pages {c['page']}-{c.get('page_end', c['page'])} | SECTION SUMMARY]"
            else:
                tag = f"[{c['doc_id']} | page {c['page']} | chunk {c['local_chunk_index']}]"
            parts.append(f"{tag}\n{c['text']}")
        return "\n\n---\n\n".join(parts)

    def _generate(self, question: str, context: str) -> str:
        system_prompt = """You are a citation-grounded RAG assistant.

Rules:
- Answer ONLY based on the provided SOURCES.
- Never fabricate information not found in the sources.
- After each major claim, add a citation: [doc_id | page X]
- If the answer is not in the sources, say: "This information is not available in the provided sources."
- Write in the same language as the question.
- Be natural, concise, and direct. Do not use technical terms like "chunk" or "rerank".
- Do not repeat the same information multiple times."""

        user_prompt = f"""SOURCES:
{context}

QUESTION:
{question}

Answer format:
1. Direct short answer
2. Why / reasoning
3. Supporting points
4. Caveats or limitations
5. Brief summary"""

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=900,
        )
        return response.choices[0].message.content
