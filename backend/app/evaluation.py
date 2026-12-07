from collections import Counter
import re


def retrieval_metrics(expected_chunk_ids: list[str], retrieved_chunk_ids: list[str], k: int = 5) -> dict:
    expected = set(expected_chunk_ids)
    hits = [x for x in retrieved_chunk_ids[:k] if x in expected]
    relevant_rank = next((i for i, x in enumerate(retrieved_chunk_ids[:k], 1) if x in expected), None)
    return {"precision_at_k": len(hits) / max(1, min(k, len(retrieved_chunk_ids))), "recall_at_k": len(hits) / max(1, len(expected)), "reciprocal_rank": 1 / relevant_rank if relevant_rank else 0.0}


def lexical_grounding(answer: str, evidence: list[str]) -> dict:
    """Offline evidence overlap indicator; a screening signal, not an LLM truth score."""
    words = set(re.findall(r"[a-z0-9]{3,}", answer.lower()))
    support = set(re.findall(r"[a-z0-9]{3,}", " ".join(evidence).lower()))
    return {"evidence_overlap": round(len(words & support) / max(1, len(words)), 3), "supported_terms": len(words & support), "answer_terms": len(words)}
