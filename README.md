# Multi-PDF RAG Chatbot

Streamlit frontend + FastAPI backend + OpenAI + ChromaDB, orchestrated with Docker Compose.

## Requirements
- Docker Desktop (Windows/Mac) or Docker Engine + Compose plugin (Linux)
- OpenAI API key with API billing/credits enabled

## 1. Configure the API key
Copy `.env.example` to `.env` and replace the placeholder:

```env
OPENAI_API_KEY=your_real_api_key
```

Never share the real key or commit `.env` to Git.

## 2. Build and start
Run from the project root:

```bash
docker compose up --build
```

## 3. Open the application
- Streamlit frontend: http://localhost:8501
- FastAPI Swagger docs: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

Upload PDFs in the Streamlit sidebar, click **Upload and index PDFs**, then ask questions in the chat box.

## 4. Stop the application

```bash
docker compose down
```

To stop and delete the persisted vector database too:

```bash
docker compose down -v
```

The second command permanently deletes the indexed document vectors.

## 5. Useful development commands

```bash
docker compose logs -f
docker compose logs -f backend
docker compose logs -f frontend
docker compose ps
docker compose up --build -d
```

## How the RAG pipeline works
1. Streamlit sends selected PDFs to `POST /upload`.
2. FastAPI extracts text and splits it into overlapping chunks.
3. OpenAI creates an embedding for each chunk.
4. ChromaDB stores vectors, text, source filename, and page number.
5. Streamlit sends a question to `POST /chat`.
6. FastAPI embeds the question and retrieves the closest chunks.
7. The LLM answers using retrieved context and returns source references.

## Notes and limitations
- This starter extracts selectable text from PDFs. Scanned/image-only PDFs need OCR (for example, Tesseract) before indexing.
- The starter app uses one shared Chroma collection. It is suitable for a local demo or trusted single-user environment, not a multi-tenant production deployment.
- Add authentication, per-user document isolation, upload size limits, rate limits, and stronger file validation before exposing it publicly.
- API usage incurs charges according to your OpenAI account's current pricing.
- The backend container stores Chroma data in the `chroma_data` Docker volume, so indexed chunks survive container restarts.
