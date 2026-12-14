# AI_USAGE.md

Honest record of what AI did and did not do in this project, as the task
requires. Written by Piku (Joy's AI assistant) on the night of 10 Dec 2026.

## What AI did

- **Step 1 — extraction (10 Dec, daytime):** Piku ran `pdftotext` and a Python
  script (`work/build_chunks.py`) to split the 48-page PDF into 135 chunks
  (text/table/figure/formula). Piku also wrote 2–3 line descriptions for the
  7 figures that had no text in the PDF, after Joy read the book and checked
  them, and hand-corrected the Bayes and sigmoid formulas. Full detail in
  `work/EXTRACTION_REPORT.md`.
- **Step 2 — this app (10 Dec, night):** Piku wrote `main.py` (FastAPI app,
  TF-IDF retrieval, extractive answers, Python maths handlers), the 20 test
  questions in `run_tests.py`, and this documentation. Piku ran the tests
  against the live server, found and fixed two crashes (see TEST_REPORT.md),
  tuned the similarity threshold, and wrote the test report from the real
  outputs.

## What AI did NOT do

- **No LLM generated any answer.** There is no LLM call anywhere in this app.
  Every answer is either copied verbatim from a book chunk or computed in
  Python from numbers in the question. No answer text was written by an AI
  model at run time.
- **No content was invented.** All facts come from `chunks.json`, which comes
  from the PDF. The 20 test questions' expected answers were checked against
  the book/chunks before running.
- **No API key exists.** No Gemini/Groq/OpenAI key was created or used.

## What Joy must do himself (not AI's job)

- **Review and understand this code.** Joy will be asked about the main
  choices. If any part of `main.py` or `ARCHITECTURE.md` is unclear, he
  should ask Piku to explain it — not present what he does not understand.
- **Send the submission email** to info@nidusjob.com.

## Demo video disclosure

- The 3–5 minute demo video was produced with AI assistance at Joy's
  request: AI-generated slides and AI narration over the tool's real
  outputs. The server was run live for the demo and the answers shown are
  the tool's verbatim responses (table, figure and calculation questions,
  plus one not-in-book question answered "I don't know").

## An AI idea that was not taken

- Using a free LLM (Gemini/Groq) to rewrite the retrieved chunk into a
  smooth answer. Rejected: it would read better, but a generative step can
  change a number or invent a claim, which breaks the task's strictest rule
  ("answers only from the book"). The ugly-but-verbatim extractive answer
  was chosen instead, and the ugliness is documented in TEST_REPORT.md.

## An AI mistake, caught by testing

- The first version of the loan-tree handler crashed on the Mr. X question
  with `ValueError: could not convert string to float: '0.5.'` — the regex
  swallowed the sentence's full stop. The first test run caught it as a
  500 error; the regex was fixed and the question now returns "No, reject."
  A second crash (variable shadowing in the sentence picker) was caught the
  same way. Both are recorded in TEST_REPORT.md.

## Post-assessment upgrade (14 Dec 2026)

After submitting the assessment, the project was upgraded with AI assistance:
a web chat UI at `GET /`, a supporting-evidence citation rule (fixing the
ridge-question table citation, now 20/20 tests), Dockerfile, GitHub Actions
CI, MIT license, and a rewritten README. Core design unchanged.
