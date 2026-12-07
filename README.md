# AI Career Copilot

A full stack career workspace built with React, FastAPI, Gemini, MongoDB, ChromaDB, LangChain, and LangGraph. It supports resume analysis, job comparison, private PDF RAG, streamed document chat, interview practice with speech input/output, AI roadmaps, and record based analytics.

## What works

- Email/password registration and login with bcrypt password hashes and JWT sessions.
- Resume and role analysis through server-side Gemini calls with validated JSON output.
- PDF extraction with PyMuPDF, chunking with LangChain splitters, Gemini embeddings, Chroma vector search, lexical reranking, and cited RAG answers.
- Gemini image understanding for uploaded career-related screenshots and certificates.
- Per-user document filters and account-scoped MongoDB queries.
- Persisted conversation memory with clear-history control.
- LangGraph career-planning workflow using current resume and job context.
- Interview question generation, answer evaluation, browser SpeechRecognition (where available), and speechSynthesis playback.
- Dashboard and analytics computed from saved records; empty data is shown as empty, not fabricated.
- API throttling, file type/size validation, input bounds, guarded model errors, and prompt-injection boundaries for document content.
- Streaming SSE endpoint at `POST /api/assistant/stream`.

## Quick start

Requirements: Python 3.12+ (3.13 is supported by the selected stack), Node 20+, and Docker Compose.

1. Copy `.env.example` to `.env`. Set `JWT_SECRET` to a long random value and add a Gemini API key. Gemini calls and document indexing will clearly fail until the key is set.
2. Start MongoDB and Chroma: `docker compose up -d mongo chroma`.
3. In a Python environment, run `pip install -r requirements.txt`.
4. Start the API from the repository root: `uvicorn app.main:app --app-dir backend --reload --port 8002`.
5. In another terminal, run `npm --prefix frontend install` and `npm run dev`.
6. Open `http://localhost:5174`. OpenAPI documentation is at `http://127.0.0.1:8002/docs`.

Full Compose mode: `docker compose up --build`. The frontend build uses `VITE_API_URL=http://127.0.0.1:8002/api`. For local Vite mode, the defaults in `.env.example` work.

## Configuration

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Server-side Gemini API key; never sent to the browser |
| `GEMINI_MODEL` | Text generation model (default `gemini-3.5-flash-lite`) |
| `GEMINI_EMBEDDING_MODEL` | Text embedding model (default `gemini-embedding-001`) |
| `MONGODB_URL`, `MONGODB_DATABASE` | Mongo connection and database |
| `CHROMA_HOST`, `CHROMA_PORT` | Chroma HTTP service |
| `JWT_SECRET` | Secret for signing access tokens |
| `MAX_UPLOAD_MB` | PDF upload limit |
| `FRONTEND_ORIGIN` | Allowed browser origin |

## API surface

See [docs/API.md](docs/API.md), or use the generated OpenAPI page at `/docs`.

## Architecture and evaluation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes service boundaries, ownership rules, retrieval/reranking, and agent flow.
- [docs/EVALUATION.md](docs/EVALUATION.md) describes local retrieval metrics, test setup, and live-service boundaries.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) records the phased plan and verification gates.

Run tests from the repository root using `python -m pytest`. They cover deterministic offline helpers, citation filtering, and schema/security behavior. Tests requiring MongoDB, Chroma, or a Gemini key are not silently substituted with fake model calls; run live checks separately after configuring services.

## Deployment

Use Docker Compose for a demo environment. For production, deploy the API and frontend as separate container services, use managed MongoDB, a persistent Chroma volume or managed vector database, TLS, a secrets manager, restrictive CORS, and an HTTPS domain. Set service URLs and model credentials in the hosting platform’s secret/environment settings. No cloud account was supplied, so deployment to a specific provider has not been performed.

## Limitations

- Browser speech recognition support varies by browser and operating system; text entry remains available.
- Extracted PDFs must contain selectable text; scanned PDFs need OCR before ingestion.
- The browser chart summarizes only saved answer evaluations; empty history has no generated sample data.
- The application currently accepts PDF documents. Gemini API keys and MongoDB/Chroma services are required for live full-stack AI use.
