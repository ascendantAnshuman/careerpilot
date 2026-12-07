import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from .config import settings
from .ai import embed_texts, generate_text, stream_text
from .prompts import RAG_PROMPT

_splitter = RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=140, add_start_index=True)


def split_document(text: str | list[str]) -> list[dict]:
    pages = list(enumerate(text, 1)) if isinstance(text, list) else [(1, text)]
    chunks = []
    for page_number, page_text in pages:
        cleaned = re.sub(r"[ \t]+", " ", page_text.replace("\x00", " ")).strip()
        for doc in _splitter.create_documents([cleaned]):
            chunks.append({"text": doc.page_content, "start_index": doc.metadata.get("start_index", 0), "page": page_number})
    return chunks


def _collection():
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection("career_documents", metadata={"hnsw:space": "cosine"})


def add_chunks(user_id: str, document_id: str, name: str, chunks: list[dict]):
    vectors = embed_texts([x["text"] for x in chunks])
    col = _collection()
    ids = [f"{document_id}-{i}" for i in range(len(chunks))]
    col.add(ids=ids, embeddings=vectors, documents=[x["text"] for x in chunks], metadatas=[{"user_id": user_id, "document_id": document_id, "name": name, "chunk": i, "page": x["page"], "start_index": x["start_index"]} for i, x in enumerate(chunks)])


def delete_document_chunks(user_id: str, document_id: str):
    _collection().delete(where={"$and": [{"user_id": user_id}, {"document_id": document_id}]})


def retrieve(user_id: str, question: str, count: int = 12) -> list[dict]:
    query_vector = embed_texts([question])[0]
    col = _collection()
    result = col.query(query_embeddings=[query_vector], n_results=count, where={"user_id": user_id}, include=["documents", "metadatas", "distances"])
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    qterms = set(re.findall(r"[a-z0-9]+", question.lower()))
    ranked = []
    for doc, meta, distance in zip(docs, metas, distances):
        tokens = set(re.findall(r"[a-z0-9]+", doc.lower()))
        lexical = len(tokens & qterms) / max(1, len(qterms))
        vector_score = max(0.0, 1.0 - float(distance))
        score = vector_score * 0.8 + lexical * 0.2
        ranked.append({"text": doc, "metadata": meta, "score": score})
    return sorted(ranked, key=lambda x: x["score"], reverse=True)[:5]


def answer_question(user_id: str, question: str) -> tuple[str, list[dict]]:
    matches = retrieve(user_id, question)
    if not matches or matches[0]["score"] < 0.18:
        return "I couldn't find enough relevant information in your uploaded documents to answer that. Try uploading a related document or rephrasing your question.", []
    sources = []
    excerpts = []
    for index, item in enumerate(matches, 1):
        source = {"id": f"S{index}", "document": item["metadata"]["name"], "chunk": item["metadata"]["chunk"], "page": item["metadata"].get("page"), "relevance": round(item["score"], 3)}
        sources.append(source)
        excerpts.append(f"[S{index}] {item['text']}")
    prompt = RAG_PROMPT.format(question=question, context="\n\n".join(excerpts))
    answer = generate_text(prompt)
    allowed = {item["id"] for item in sources}
    answer = re.sub(r"\[S\d+\]", lambda match: match.group(0) if match.group(0)[1:-1] in allowed else "", answer)
    return answer, sources


def prepare_answer(user_id: str, question: str) -> tuple[str, list[dict]]:
    matches = retrieve(user_id, question)
    if not matches or matches[0]["score"] < 0.18:
        return "I couldn't find enough relevant information in your uploaded documents to answer that. Try uploading a related document or rephrasing your question.", []
    sources = []
    excerpts = []
    for index, item in enumerate(matches, 1):
        sources.append({"id": f"S{index}", "document": item["metadata"]["name"], "chunk": item["metadata"]["chunk"], "page": item["metadata"].get("page"), "relevance": round(item["score"], 3)})
        excerpts.append(f"[S{index}] {item['text']}")
    return RAG_PROMPT.format(question=question, context="\n\n".join(excerpts)), sources


def sanitized_generation(prompt: str, sources: list[dict]):
    """Stream text while dropping citation IDs that were not retrieved."""
    allowed = {item["id"] for item in sources}
    pending = ""
    for part in stream_text(prompt):
        pending += part
        while "[" in pending:
            start = pending.index("[")
            if start:
                yield pending[:start]
                pending = pending[start:]
            end = pending.find("]")
            if end < 0:
                break
            marker = pending[:end + 1]
            citation = marker[1:-1]
            if not re.fullmatch(r"S\d+", citation) or citation in allowed:
                yield marker
            pending = pending[end + 1:]
        if "[" not in pending and pending:
            yield pending
            pending = ""
    if pending and not re.fullmatch(r"\[S\d*", pending):
        yield pending


def keyword_search(user_id: str, query: str, limit: int = 10) -> list[dict]:
    """Hybrid search uses vector candidates reranked by lexical overlap + cosine similarity."""
    return retrieve(user_id, query, count=max(limit * 2, 12))[:limit]
