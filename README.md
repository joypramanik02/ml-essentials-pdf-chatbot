# ML Essentials PDF Chatbot

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async%20API-009688)
![Tests](https://img.shields.io/badge/tests-20%2F20%20passing-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

**A chatbot that answers questions only from one book — with page citations,
and an honest "I don't know" for everything else. No LLM, no API key, fully offline.**

Built by **Joy Pramanik** for the NidusLab AI Software Engineer Intern assessment.
The only allowed source is `Machine_Learning_Essentials.pdf` (48 pages,
9 chapters + appendix), extracted into 135 chunks: 92 text, 15 table,
18 figure, 10 formula.

## Features

- **Web chat UI** at `GET /` — chat bubbles, sample-question chips, citation
  badges (section · page · type), loading indicator, mobile responsive.
  Fully inline HTML/CSS/JS: no CDN, works offline.
- **Extractive answers** — the most relevant sentence(s)/line(s) of the best
  chunk, copied verbatim. Nothing is generated, so nothing can be invented.
- **Citations on every answer** — section, page, chunk type, and label
  (e.g. `Table 3.5.1 · 3.5 Regularisation · p. 18 · table`).
- **Supporting evidence** — when a table/figure from the same section scores
  close to the winning chunk, its best lines are appended and cited too
  (prose states the fact, the comparison table shows the full picture).
- **Maths in Python, never in text** — the house-price model (p. 16), fraud
  precision/recall (p. 26), and the loan-approval tree (Figure 7.1.1, p. 33)
  are small parsers + arithmetic, each citing the chunk the numbers came from.
- **Honest "I don't know"** — if the best chunk's raw TF-IDF cosine similarity
  is below 0.12, the answer is `I don't know` with no sources.
- **Docker + CI** — one-command Docker run; GitHub Actions runs the full
  20-question suite on every push.

## How it works

```mermaid
flowchart LR
    Q[Question] --> M{Maths pattern?<br/>house price / fraud / loan tree}
    M -- yes --> P[Python calculation<br/>+ citation]
    M -- no --> T[TF-IDF retrieval<br/>over 135 chunks]
    T --> S{Raw similarity<br/>&ge; 0.12?}
    S -- no --> IDK["I don't know"]
    S -- yes --> E[Extractive answer<br/>verbatim sentences/lines]
    E --> C[Answer + citations<br/>section · page · type]
```

1. **Maths first.** If the question matches a known worked example, numbers are
   parsed out and computed in plain Python.
2. **TF-IDF retrieval** (scikit-learn, local) over the 135 chunks, reranked by
   two small documented boosts: +0.05 per exact phrase (bigram) shared with the
   chunk, +0.10 when a "What is X?" question matches the book's own
   `Definition N (X)` heading. Boosts only choose between in-book chunks —
   the "I don't know" decision uses the **raw** score.
3. **Extractive answer.** Sentences/lines are scored by IDF-weighted overlap
   with the question; the best are returned verbatim with citations.

Design details: [ARCHITECTURE.md](ARCHITECTURE.md) ·
AI usage record: [AI_USAGE.md](AI_USAGE.md)

## Quick start

### Local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Open <http://127.0.0.1:8000> for the chat UI.

### Docker

```bash
docker build -t ml-pdf-chatbot .
docker run -p 8000:8000 ml-pdf-chatbot
```

## API

| Endpoint | Description |
|---|---|
| `GET /` | Web chat UI |
| `GET /health` | `{"status": "ok", "chunks": 135}` |
| `POST /ask` | `{"question": "..."}` → `{"answer": "...", "sources": [...]}` |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Does ridge regression set weights to exactly zero?"}'
```

```json
{
  "answer": "Ridge regression. Ridge regression adds a penalty proportional to the sum of the squared weights. It shrinks all weights smoothly towards zero, stabilises the model when features are strongly correlated, but rarely sets any weight exactly to zero.\n\nFrom Table 3.5.1: Table 3.5.1. Ordinary, ridge and lasso regression compared. ... Sets weights exactly to zero               no                    no                    yes",
  "sources": [
    {"section": "3.5 Regularisation", "page": 17, "type": "text", "label": ""},
    {"section": "3.5 Regularisation", "page": 18, "type": "table", "label": "Table 3.5.1"}
  ]
}
```

Empty question → `400`. Question the book does not cover →
`{"answer": "I don't know", "sources": []}`.

## Sample Q&A (real outputs)

| Question | Answer (shortened) | Cited |
|---|---|---|
| Which algorithms are slow to scale to big data? | k-nearest neighbours … slow … Kernel SVM … slow | Table A.1.1, p. 47 |
| What is overfitting? | "A model overfits when it learns the noise and accidental quirks of its particular training sample along with the real pattern." | §3.3, p. 16 |
| House-price model: 70 m², 5 years old. What is the price? | 40 + 2.1×70 − 1.5×5 = 179.5 thousand dollars, so **$179,500** | §3.2, p. 16 |
| Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject — debt ratio 0.5 > 0.45 → Reject | Figure 7.1.1, p. 33 |
| What is the capital of Bangladesh? | I don't know | — |

Full raw outputs: [test_outputs.json](test_outputs.json)

## Test results

**20 / 20** on the 20-question suite (re-run 14 Dec 2026; originally 19/20 —
the ridge/table citation miss was fixed by the supporting-evidence rule):

| Category | Score |
|---|---|
| Text | 4/4 |
| Table | 4/4 |
| Figure | 4/4 |
| Calculation | 4/4 |
| Not in book ("I don't know") | 4/4 |

Verdicts are strict: correct only if the answer contains the expected fact
**and** cites the expected source. Details and honest mistakes:
[TEST_REPORT.md](TEST_REPORT.md). Run them yourself:

```bash
uvicorn main:app --port 8000   # one terminal
python run_tests.py            # another — writes test_outputs.json
```

## Project structure

```
.
├── main.py            # Whole app: retrieval, extractive answers, maths, API, web UI
├── chunks.json        # 135 extracted chunks (92 text, 15 table, 18 figure, 10 formula)
├── requirements.txt   # fastapi, uvicorn, pydantic, scikit-learn, python-dotenv
├── run_tests.py       # 20-question suite against a live server
├── test_outputs.json  # Raw outputs of the last test run
├── Dockerfile         # python:3.12-slim, uvicorn on 8000, healthcheck
├── .github/workflows/tests.yml
├── TEST_REPORT.md     # 20 questions, results, mistakes, limitations
├── ARCHITECTURE.md    # Pipeline and design decisions
├── AI_USAGE.md        # Honest record of what AI did and did not do
└── LICENSE            # MIT
```

No API key is needed — the app runs fully offline. `.env.example` exists only
because the task brief asks for one; the app never reads it.

## Honest limitations

- Table/figure answers are raw `pdftotext` lines — hyphen-wrapped words
  ("neigh-", "im- age"), split headers, noisy. Facts are verbatim, but ugly.
- The "I don't know" threshold (0.12) was tuned on 20 questions only; the
  closest out-of-book question scored 0.115, so the margin is thin.
- Maths only covers house price, fraud precision/recall, and the loan tree
  (income-above-40k branch). Other calculation questions fall back to retrieval.
- At most two chunks are cited per answer (best chunk + same-section
  supporting table/figure).

## Author

**Joy Pramanik** — final-year CSE student, Southeast University, Dhaka.
[GitHub](https://github.com/joypramanik02) ·
[Portfolio](https://joypramanik02.github.io/portfolio-website-/) ·
[LinkedIn](https://www.linkedin.com/in/joy-pramanik-13b6633a1)

## License

[MIT](LICENSE)
