# Architecture

```text
React + Vite
  └─ Axios/JWT ── FastAPI ── Gemini text + embeddings
                    ├─ MongoDB: users, resumes, jobs, interview scores, chat, plans
                    ├─ PyMuPDF → LangChain splitter → Gemini embeddings → Chroma
                    └─ LangGraph career planner → saved roadmap
```

## Request paths

- Authentication hashes passwords with bcrypt, signs JWTs, and resolves the user identity from the token for protected routes.
- Resume, job, interview, and planning endpoints call a centralized Gemini service. Structured outputs are parsed into Pydantic models before storage or response.
- PDF ingestion validates MIME/name/size, extracts selectable text, cleans and chunks each page independently, embeds each chunk, and stores `user_id`, document ID, source filename, page, chunk index, and character offset as Chroma metadata.
- RAG embeds the question, queries only the current user's vector rows, reranks the vector candidates using a documented weighted score (`0.8 * cosine similarity + 0.2 * lexical overlap`), and asks Gemini to cite the provided `[S#]` excerpt IDs. Below-threshold retrieval returns an explicit insufficient-context response and no citations.
- Chat turns are stored under the account and conversation ID. The request includes a bounded number of prior turns for short-term context; account settings can clear stored history.
- The LangGraph calls validated resume analysis, role comparison, and persisted interview performance tools before its study-plan tool creates a roadmap. It has a recovery node for model failures. No external consequential actions are available.
- The image endpoint passes validated JPEG/PNG/WebP bytes and the user's question to Gemini on the server; image uploads are not persisted by the API.
- Voice capture/playback runs in the browser; recognized text is editable before it reaches the evaluation API.

## Ownership and trust

Mongo queries for user data include `user_id`; Chroma vector queries use `where={"user_id": ...}`. PDF contents are inserted into prompts as untrusted excerpts, explicitly separated from system instructions. Gemini credentials remain on the backend.

## Service boundaries

`app/main.py` defines REST routes; `ai.py` owns Gemini access; `prompts.py` keeps reusable instructions separate; `rag.py` handles chunking, vector operations, ranking, and citations; `agents.py` defines the LangGraph flow; `evaluation.py` provides offline retrieval/overlap metrics; `db.py` owns Mongo access.
