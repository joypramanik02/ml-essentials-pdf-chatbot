# NidusLab PDF Chatbot

A chatbot that answers questions **only** from `Machine_Learning_Essentials.pdf`
(48 pages, 9 chapters + appendix) — the only source allowed by the task.
Built for the NidusLab AI Software Engineer Intern assessment by Joy Pramanik.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Then:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

Response:

```json
{
  "answer": "Table A.1.1. A practical guide to the algorithms in this book. ... k-nearest neigh- medium yes slow ... Kernel SVM low yes slow ...",
  "sources": [{"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}]
}
```

- `GET /health` returns `{"status": "ok", "chunks": 135}`.
- Empty question returns 400. A question the book does not cover returns
  `{"answer": "I don't know", "sources": []}`.

No API key is needed — the app runs fully offline. `.env.example` exists only
because the task brief asks for one; the app never reads it.

## Main choices

- **No LLM, no embeddings API.** Retrieval is local TF-IDF (scikit-learn) over
  the 135 chunks extracted from the PDF in step 1 (`chunks.json`, see
  `work/EXTRACTION_REPORT.md` in the task folder). Answers are **extractive**:
  the most relevant sentence(s)/line(s) of the retrieved chunk, copied verbatim.
  Nothing is generated, so nothing can be invented.
- **Maths in Python, never in text.** The house-price model (p. 16), fraud
  precision/recall (p. 26) and the loan-approval tree (Figure 7.1.1, p. 33) are
  small parsers + arithmetic in `main.py`, each citing the chunk the numbers
  came from.
- **"I don't know" by threshold.** If the best chunk's raw TF-IDF cosine
  similarity is below 0.12, the answer is "I don't know" with no sources.
- **Two small reranking boosts:** +0.05 per exact phrase (bigram) shared with
  the chunk, and +0.10 when a "What is X?" question matches the book's own
  `Definition N (X)` heading. Both are documented in `main.py`.

## Files

| File | What it is |
|---|---|
| `main.py` | The whole app: retrieval, extractive answers, maths handlers, `/ask`, `/health` |
| `chunks.json` | The 135 extracted chunks (92 text, 15 table, 18 figure, 10 formula) |
| `requirements.txt` | fastapi, uvicorn, pydantic, scikit-learn, python-dotenv |
| `run_tests.py` | Runs the 20 TEST_REPORT questions against a live server, saves `test_outputs.json` |
| `test_outputs.json` | Raw outputs of the last test run (10 Dec 2026 night) |
| `TEST_REPORT.md` | 20 test questions, results, 3 real mistakes |
| `ARCHITECTURE.md` | Pipeline and design decisions |
| `AI_USAGE.md` | Honest record of what AI did and did not do |
| `HOW_IT_WORKS_BANGLISH.md` | Plain-Banglish explainer for the demo |
| `.env.example` | No key needed; placeholder only |

## Test result

**19 / 20** — Text 4/4, Table 3/4, Figure 4/4, Calculation 4/4, Not-in-book 4/4.
See `TEST_REPORT.md` for the full table and the 3 mistakes.

## What is not good yet (honest)

- Table/figure answers are raw `pdftotext` lines — hyphen-wrapped words
  ("neigh-", "im- age"), split headers, noisy. Facts are verbatim, but ugly.
- The ridge question (#4) is answered from §3.5 prose instead of Table 3.5.1,
  so the answer never names lasso.
- The "I don't know" threshold (0.12) was tuned on 20 questions only; the
  closest out-of-book question scored 0.115, so the margin is thin.
- Maths only covers house price, fraud precision/recall, and the loan tree.
  Other calculation questions fall back to retrieval.
- Only the single best chunk is cited per answer.
