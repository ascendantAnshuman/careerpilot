from datetime import datetime, timezone
from uuid import uuid4
import json

from fastapi import FastAPI, Depends, File, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from .config import settings
from .db import collection, mongo_available
from .security import hash_password, verify_password, create_token, current_user
from .schemas import Credentials, TokenResponse, TextRequest, QuestionRequest, ChatResponse, Analysis, RoadmapRequest, InterviewEvaluation, InterviewQuestionSet, JobMatch, JobMatchRequest, EvaluationRequest
from .ai import generate_json, analyze_image
from .prompts import RESUME_PROMPT, JOB_MATCH_PROMPT, QUESTIONS_PROMPT, EVALUATE_PROMPT
from .rag import split_document, add_chunks, delete_document_chunks, answer_question, prepare_answer, sanitized_generation
from .agents import create_roadmap
from .documents import extract_pdf_pages

app = FastAPI(title="AI Career Copilot API", version="1.0.0", description="Career intelligence, interview practice, and document-grounded assistance.")
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_origin], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

_rate: dict[str, list[float]] = {}


@app.middleware("http")
async def basic_rate_limit(request: Request, call_next):
    import time
    limited_prefixes = ("/api/auth/", "/api/resumes/", "/api/jobs/", "/api/interviews/", "/api/agent/", "/api/assistant/", "/api/multimodal/")
    if request.url.path.startswith(limited_prefixes):
        key = request.client.host if request.client else "unknown"
        now = time.time()
        recent = [x for x in _rate.get(key, []) if now - x < 60]
        if len(recent) >= 60:
            return StreamingResponse(iter([b'{"detail":"Rate limit exceeded"}']), status_code=429, media_type="application/json")
        recent.append(now)
        _rate[key] = recent
    return await call_next(request)


def _records(name: str, user_id: str):
    return collection(name).find({"user_id": user_id}, {"_id": 0}).sort("created_at", -1)


@app.get("/api/health")
def health():
    return {"status": "ok", "mongodb": "connected" if mongo_available() else "unavailable", "gemini_configured": bool(settings.gemini_api_key)}


@app.post("/api/auth/register", response_model=TokenResponse)
def register(body: Credentials):
    users = collection("users")
    email = body.email.lower()
    if users.find_one({"email": email}):
        raise HTTPException(409, "An account with this email already exists")
    result = users.insert_one({"email": email, "password_hash": hash_password(body.password), "created_at": datetime.now(timezone.utc)})
    return {"access_token": create_token(str(result.inserted_id))}


@app.post("/api/auth/login", response_model=TokenResponse)
def login(body: Credentials):
    user = collection("users").find_one({"email": body.email.lower()})
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect")
    return {"access_token": create_token(str(user["_id"]))}


@app.get("/api/auth/me")
def me(user_id: str = Depends(current_user)):
    user = collection("users").find_one({"_id": __import__("bson").ObjectId(user_id)}, {"email": 1})
    if not user:
        raise HTTPException(401, "Account no longer exists")
    return {"id": user_id, "email": user["email"]}


@app.post("/api/resumes/analyze", response_model=Analysis)
def analyze_resume(body: TextRequest, user_id: str = Depends(current_user)):
    result = generate_json(RESUME_PROMPT.format(resume=body.text), Analysis)
    collection("resumes").insert_one({"user_id": user_id, "text": body.text, "analysis": result.model_dump(), "created_at": datetime.now(timezone.utc)})
    return result


@app.post("/api/jobs/match")
def match_job(body: JobMatchRequest, user_id: str = Depends(current_user)):
    result = generate_json(JOB_MATCH_PROMPT.format(resume=body.resume, job=body.job_description), JobMatch)
    collection("jobs").insert_one({"user_id": user_id, "job": body.job_description, "resume_excerpt": body.resume[:5000], "result": result.model_dump(), "created_at": datetime.now(timezone.utc)})
    return {"result": result.model_dump()}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...), user_id: str = Depends(current_user)):
    if file.content_type != "application/pdf" or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(415, "Upload a PDF document")
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(415, "File contents are not a recognizable PDF")
    try:
        pages = extract_pdf_pages(data)
        text = "\n".join(pages)
    except Exception as exc:
        raise HTTPException(400, "Could not read this PDF") from exc
    if len(text.strip()) < 40:
        raise HTTPException(422, "This PDF contains too little extractable text")
    chunks = split_document(pages)
    doc_id = str(uuid4())
    try:
        add_chunks(user_id, doc_id, file.filename[:180], chunks)
    except Exception as exc:
        detail = str(exc) if isinstance(exc, RuntimeError) else "Document indexing service unavailable"
        raise HTTPException(503, detail) from exc
    collection("documents").insert_one({"user_id": user_id, "document_id": doc_id, "name": file.filename[:180], "pages": len(pages), "chunks": len(chunks), "created_at": datetime.now(timezone.utc)})
    return {"document_id": doc_id, "name": file.filename, "pages": len(pages), "chunks": len(chunks)}


@app.post("/api/multimodal/image")
async def analyze_image_upload(file: UploadFile = File(...), question: str = "Describe the career-relevant details in this image.", user_id: str = Depends(current_user)):
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image")
    data = await file.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 8 MB")
    signatures = {"image/jpeg": data.startswith(b"\xff\xd8\xff"), "image/png": data.startswith(b"\x89PNG\r\n\x1a\n"), "image/webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP"}
    if not signatures.get(file.content_type, False):
        raise HTTPException(415, "Image bytes do not match the declared file type")
    if len(question) > 1000:
        raise HTTPException(422, "Question must be under 1,000 characters")
    try:
        result = analyze_image(data, file.content_type, question)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, "Image understanding service unavailable") from exc
    return {"result": result}


@app.get("/api/documents")
def list_documents(user_id: str = Depends(current_user)):
    return list(_records("documents", user_id))


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, user_id: str = Depends(current_user)):
    documents = collection("documents")
    if not documents.find_one({"user_id": user_id, "document_id": document_id}):
        raise HTTPException(404, "Document not found")
    try:
        delete_document_chunks(user_id, document_id)
    except Exception as exc:
        raise HTTPException(503, "Vector cleanup failed; document metadata was retained") from exc
    documents.delete_one({"user_id": user_id, "document_id": document_id})
    return {"deleted": True}


@app.post("/api/assistant/ask", response_model=ChatResponse)
def ask(body: QuestionRequest, user_id: str = Depends(current_user)):
    conversation_id = body.conversation_id or str(uuid4())
    history = list(collection("conversations").find({"user_id": user_id, "conversation_id": conversation_id}, {"_id": 0}).sort("created_at", 1).limit(8))
    contextual_question = "\n".join([*(f"{x['role']}: {x['text']}" for x in history[-4:]), f"user: {body.question}"])
    try:
        answer, sources = answer_question(user_id, contextual_question)
    except Exception as exc:
        raise HTTPException(503, str(exc) if isinstance(exc, RuntimeError) else "Document assistant is unavailable") from exc
    now = datetime.now(timezone.utc)
    col = collection("conversations")
    col.insert_many([{"user_id": user_id, "conversation_id": conversation_id, "role": "user", "text": body.question, "created_at": now}, {"user_id": user_id, "conversation_id": conversation_id, "role": "assistant", "text": answer, "sources": sources, "created_at": now}])
    return ChatResponse(answer=answer, sources=sources, conversation_id=conversation_id, grounded=bool(sources))


@app.post("/api/assistant/stream")
def stream_assistant(body: QuestionRequest, user_id: str = Depends(current_user)):
    conversation_id = body.conversation_id or str(uuid4())
    try:
        prompt, sources = prepare_answer(user_id, body.question)
    except Exception as exc:
        raise HTTPException(503, str(exc) if isinstance(exc, RuntimeError) else "Document assistant is unavailable") from exc
    def events():
        answer_parts = []
        yield f"data: {json.dumps({'type':'meta','conversation_id':conversation_id,'sources':sources})}\n\n"
        if not sources:
            answer_parts.append(prompt)
            yield f"data: {json.dumps({'type':'token','text':prompt})}\n\n"
        else:
            try:
                for part in sanitized_generation(prompt, sources):
                    answer_parts.append(part)
                    yield f"data: {json.dumps({'type':'token','text':part})}\n\n"
            except Exception:
                yield f"data: {json.dumps({'type':'error','message':'Gemini generation failed. Check configuration and quota.'})}\n\n"
                return
        now = datetime.now(timezone.utc)
        collection("conversations").insert_many([{"user_id":user_id,"conversation_id":conversation_id,"role":"user","text":body.question,"created_at":now},{"user_id":user_id,"conversation_id":conversation_id,"role":"assistant","text":"".join(answer_parts),"sources":sources,"created_at":now}])
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control":"no-cache", "X-Accel-Buffering":"no"})


@app.get("/api/assistant/history")
def history(user_id: str = Depends(current_user)):
    return list(_records("conversations", user_id))


@app.delete("/api/assistant/history")
def clear_history(user_id: str = Depends(current_user)):
    deleted = collection("conversations").delete_many({"user_id": user_id})
    return {"deleted": deleted.deleted_count}


@app.post("/api/interviews/questions")
def questions(kind: str = "technical", count: int = 5, context: str = "general software engineering", user_id: str = Depends(current_user)):
    if kind not in {"technical", "hr", "behavioral"} or count < 1 or count > 12:
        raise HTTPException(422, "Choose technical, hr, or behavioral and a count from 1 to 12")
    prompt = QUESTIONS_PROMPT.format(count=count, kind=kind, context=context[:8000])
    result = generate_json(prompt, InterviewQuestionSet)
    return {"result": result.model_dump_json()}


@app.post("/api/interviews/evaluate")
def evaluate(body: EvaluationRequest, user_id: str = Depends(current_user)):
    result = generate_json(EVALUATE_PROMPT.format(question=body.question, answer=body.answer), InterviewEvaluation)
    record = {"user_id": user_id, "question": body.question, "answer": body.answer, "evaluation": result.model_dump(), "created_at": datetime.now(timezone.utc)}
    collection("interviews").insert_one(record)
    return result.model_dump()


@app.post("/api/agent/roadmap")
def roadmap(body: RoadmapRequest, user_id: str = Depends(current_user)):
    latest = collection("resumes").find_one({"user_id": user_id}, sort=[("created_at", -1)])
    latest_job = collection("jobs").find_one({"user_id": user_id}, sort=[("created_at", -1)])
    try:
        plan = create_roadmap(user_id, body.objective, latest.get("text", "") if latest else "", latest_job.get("job", "") if latest_job else "")
    except Exception as exc:
        raise HTTPException(503, str(exc) if isinstance(exc, RuntimeError) else "Career agent unavailable") from exc
    record = {"user_id": user_id, "objective": body.objective, "plan": plan, "created_at": datetime.now(timezone.utc)}
    collection("roadmaps").insert_one(record)
    return {"plan": plan}


@app.get("/api/analytics")
def analytics(user_id: str = Depends(current_user)):
    interviews = list(_records("interviews", user_id))
    scores = [int(x.get("evaluation", {}).get("score", 0)) for x in interviews if x.get("evaluation", {}).get("score") is not None]
    resumes = list(_records("resumes", user_id))
    jobs = list(_records("jobs", user_id))
    roadmaps = list(_records("roadmaps", user_id))
    strengths = [s for x in interviews for s in x.get("evaluation", {}).get("strengths", [])]
    improvements = [s for x in interviews for s in x.get("evaluation", {}).get("improvements", [])]
    from collections import Counter
    return {"interviews_completed": len(interviews), "average_score": round(sum(scores) / len(scores), 1) if scores else None, "score_trend": [{"date": str(x.get("created_at", ""))[:10], "score": x.get("evaluation", {}).get("score")} for x in interviews if x.get("evaluation", {}).get("score") is not None], "strengths": Counter(strengths).most_common(5), "skill_gaps": Counter(improvements).most_common(5), "resume_analyses": len(resumes), "job_matches": len(jobs), "roadmaps": len(roadmaps)}
