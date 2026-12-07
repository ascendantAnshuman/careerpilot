# Evaluation and tests

## Offline tests

Run `pytest` from the project root. The suite uses known hand-built examples to validate PDF text chunk preparation, password/token helpers, structured-output validation, citation/evidence selection behavior, and retrieval metric calculations. These tests do not call Gemini.

## Retrieval fixture

`tests/data/rag_cases.json` contains query-to-relevant-chunk labels. Use these labels to calculate precision@k, recall@k, and reciprocal rank with `app.evaluation.retrieval_metrics`. The app does not present these metrics as live user analytics.

## Live integration checks

After configuring Gemini, MongoDB, and Chroma, register a test account, upload a selectable-text PDF with known content, ask an answerable and an unanswerable question, and verify citations refer only to returned excerpts. Separately verify another account cannot list or retrieve the first account's documents. Run model evaluation calls manually with `GEMINI_API_KEY` and record the model ID/quota in the report.

## Measurement notes

The offline lexical grounding helper reports word overlap only; it is not an entailment judge. Retrieval relevance labels are manually curated. Production evaluation should add a calibrated reranker, human review, and task-specific judgments for factual support, relevance, completeness, and helpfulness.
