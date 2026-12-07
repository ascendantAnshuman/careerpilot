import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.evaluation import retrieval_metrics, lexical_grounding
from app.rag import split_document
from app import rag
from app.schemas import Analysis, InterviewEvaluation
from app.ai import parse_json
from app.documents import extract_pdf_pages
import pymupdf
from app.security import hash_password, verify_password, create_token
from jose import jwt
from app.config import settings


def test_chunking_cleans_and_preserves_offsets():
    chunks = split_document(["  Python\tFastAPI and MongoDB. " * 80, "Second page with more career content." * 50])
    assert len(chunks) > 1
    assert chunks[0]["start_index"] == 0
    assert "\t" not in chunks[0]["text"]
    assert {x["page"] for x in chunks} == {1, 2}


def test_pdf_extraction_returns_page_text():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Career experience: Python backend engineer")
    payload = document.tobytes()
    document.close()
    assert "Python backend engineer" in extract_pdf_pages(payload)[0]


def test_structured_output_is_validated():
    model = parse_json('{"summary":"Python engineer","skills":["Python"]}', Analysis)
    assert model.skills == ["Python"]
    try:
        parse_json('{"summary": 4}', Analysis)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Invalid structured response must fail validation")


def test_evaluation_schema_bounds_score():
    assert InterviewEvaluation(score=90, strengths=["clear"], improvements=[], example_follow_up="Why?").score == 90
    try:
        InterviewEvaluation(score=140, strengths=[], improvements=[], example_follow_up="")
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range score must be rejected")


def test_password_hash_and_jwt():
    hashed = hash_password("long-test-password")
    assert verify_password("long-test-password", hashed)
    assert not verify_password("wrong-password", hashed)
    claims = jwt.decode(create_token("user-1"), settings.jwt_secret, algorithms=["HS256"])
    assert claims["sub"] == "user-1"


def test_retrieval_metrics_and_grounding():
    scores = retrieval_metrics(["a", "c"], ["b", "a", "c"], k=2)
    assert scores == {"precision_at_k": 0.5, "recall_at_k": 0.5, "reciprocal_rank": 0.5}
    assert lexical_grounding("Python FastAPI", ["Built a Python API using FastAPI"]) ["evidence_overlap"] == 1.0


def test_streaming_citations_drop_unknown_source_ids(monkeypatch):
    monkeypatch.setattr(rag, "stream_text", lambda _prompt: iter(["See [S1] and ", "[S9]."]))
    result = "".join(rag.sanitized_generation("prompt", [{"id": "S1"}]))
    assert result == "See [S1] and ."
