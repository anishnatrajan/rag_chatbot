import os
import uuid
from pathlib import Path
from typing import List



import chromadb
import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import OpenAI
from pydantic import BaseModel, Field

app = FastAPI(title="Multi-PDF RAG API", version="1.0.0")

DATA_DIR = Path(os.getenv("CHROMA_DIR", "/app/data/chroma"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "pdf_documents")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma = chromadb.PersistentClient(path=str(DATA_DIR))
collection = chroma.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

def split_text(text: str) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks

def embed_texts(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]

@app.get("/health")
def health():
    return {"status": "ok", "documents_indexed": collection.count()}

@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    accepted = []
    for upload in files:
        filename = upload.filename or "uploaded.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{filename} is not a PDF.")

        raw = await upload.read()
        if not raw:
            continue

        try:
            pdf = fitz.open(stream=raw, filetype="pdf")
            document_chunks = []
            for page_index, page in enumerate(pdf):
                page_text = page.get_text("text")
                for chunk in split_text(page_text):
                    document_chunks.append({
                        "text": chunk,
                        "page": page_index + 1,
                        "source": filename
                    })
            pdf.close()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read {filename}: {exc}")

        if not document_chunks:
            accepted.append({"filename": filename, "chunks": 0, "message": "No extractable text found. Scanned PDFs need OCR."})
            continue

        # Embeddings are generated in batches to avoid oversized API requests.
        for offset in range(0, len(document_chunks), 100):
            batch = document_chunks[offset:offset + 100]
            texts = [item["text"] for item in batch]
            try:
                vectors = embed_texts(texts)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Embedding API error: {exc}")

            ids = [str(uuid.uuid4()) for _ in batch]
            metadatas = [{"source": item["source"], "page": item["page"]} for item in batch]
            collection.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)

        accepted.append({"filename": filename, "chunks": len(document_chunks)})

    return {"message": "Upload processing completed.", "files": accepted}

@app.post("/chat")
def chat(request: ChatRequest):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="Upload at least one PDF before asking questions.")

    try:
        query_embedding = embed_texts([request.question])[0]
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(TOP_K, collection.count()),
            include=["documents", "metadatas", "distances"]
        )
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        if not docs:
            raise HTTPException(status_code=404, detail="No relevant document content was found.")

        context_parts, sources = [], []
        seen = set()
        for text, meta, distance in zip(docs, metas, distances):
            context_parts.append(
                f"[Source: {meta.get('source', 'Unknown')}, page {meta.get('page', '?')}]\n{text}"
            )
            key = (meta.get("source"), meta.get("page"))
            if key not in seen:
                sources.append({
                    "filename": meta.get("source", "Unknown"),
                    "page": meta.get("page", "Unknown"),
                    "distance": round(float(distance), 4)
                })
                seen.add(key)

        prompt = (
            "Answer the user's question using only the supplied document context. "
            "If the answer is not present, clearly say that the uploaded documents do not contain it. "
            "Cite supporting sources inline using [filename, page N]. Do not invent facts.\n\n"
            f"DOCUMENT CONTEXT:\n{chr(10).join(context_parts)}\n\n"
            f"QUESTION:\n{request.question}"
        )
        completion = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "You are a careful document question-answering assistant."},
                {"role": "user", "content": prompt}
            ]
        )
        answer = completion.choices[0].message.content or "I could not generate an answer."
        return {"answer": answer, "sources": sources}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"RAG request failed: {exc}")
