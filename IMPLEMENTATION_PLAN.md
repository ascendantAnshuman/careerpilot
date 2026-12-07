# AI Career Copilot implementation plan

## Environment inspection

- Workspace was an empty Git repository with no existing project files to preserve.
- Available tools: Python 3.13.1, Node.js 22.14.0, npm 10.9.2, Docker 29.7.2.
- Gemini integration will use Google's supported `google-genai` SDK (`google.genai`); Google documents `gemini-embedding-001` for text embeddings. The deprecated `google-generativeai` package will not be used.
- Live service checks require user-provided Gemini and MongoDB configuration. Local development defaults to MongoDB/Chroma via Compose.

## Architecture

- `backend/app`: FastAPI API, Pydantic schemas, authentication, services, persistence, RAG, evaluation, and LangGraph workflow.
- `frontend`: React/Vite SPA with routed career tools, dashboard, interview practice, and responsive styling.
- MongoDB stores accounts and application records; Chroma stores per-user document chunks. Ownership is enforced at API boundaries and in vector metadata filters.
- Gemini is called only server-side. Missing credentials produce explicit configuration errors; there are no fake model results.
- Browser speech APIs provide voice capture/playback with editable transcription and text fallback.

## Phases

1. **Planning and foundation:** establish monorepo layout, configuration, Compose services, API health, frontend routes, and documentation.
2. **Core application:** password hashing, JWT authentication, Mongo-backed user data, typed APIs, and dashboard shell.
3. **LLM services:** centralized Gemini text/embedding calls, reusable prompts, validated structured outputs, and generation endpoints.
4. **Document intelligence:** PDF ingestion, chunking, user-isolated Chroma, hybrid retrieval/reranking, grounded responses with citations, and evaluation metrics.
5. **Memory and agents:** persisted conversation turns and a LangGraph workflow coordinating resume/job/interview/roadmap tools.
6. **Career features:** resume/job analysis, technical/HR question generation, interview grading, speech UI, and analytics computed from stored records.
7. **Quality/security:** upload controls, rate limiting, prompt injection boundaries, tests for offline behavior, and error handling.
8. **Delivery:** Docker instructions, API/architecture docs, production build guidance, and final verification report.

## Verification gates

- After the foundation: compile/import backend modules and build the frontend.
- After each service slice: run focused unit tests; external-model tests remain explicitly marked as requiring credentials.
- Final: run backend test suite, frontend production build, and Compose configuration validation where available. Live Gemini/Mongo/Chroma verification is reported only if actually run.

## Initial implementation scope

Implement the complete local application flow with persistent services and real model integration hooks. No API keys are assumed to be present. Cloud deployment is documented as a platform-neutral Docker deployment, since no hosting account or target was specified.
