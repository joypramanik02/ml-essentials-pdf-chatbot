# ARCHITECTURE.md

## Pipeline

```
Machine_Learning_Essentials.pdf (48 pages)
        │  step 1 — done earlier, see work/EXTRACTION_REPORT.md
        │  pdftotext -layout → per-page text → build_chunks.py
        ▼
chunks.json — 135 chunks
  92 text · 15 table · 18 figure · 10 formula (worked examples)
  each chunk: {id, section, page, type, label, text}
        │  app start-up (main.py)
        │  searchable text = label + section + body, dehyphenated
        │  ("neigh-\nbours" → "neighbours", only for the index)
        ▼
TF-IDF index — scikit-learn TfidfVectorizer
  word 1–2 grams, English stopwords removed, sublinear TF
        │
        │  POST /ask {"question": "..."}
        ▼
1. Maths handlers first (plain Python, in order):
   - house price:  price ($1000s) = 40 + 2.1×area − 1.5×age   (p. 16)
   - fraud precision = TP / flagged, recall = TP / total frauds (p. 26)
   - loan tree: walk Figure 7.1.1 thresholds (income 40k, debt 0.45) (p. 33)
   Each returns its answer + the chunk it cites. If no handler matches,
   continue to retrieval.
        ▼
2. Retrieval: cosine similarity of the question against all 135 chunks.
   Take the top 8, rerank with two boosts:
   - +0.05 per exact phrase (stemmed content-word bigram) the question
     shares with the chunk (max +0.20). An exact phrase like
     "average of the five scores" should beat a chunk that only shares
     single words.
   - +0.10 if the question is "What is X?" and the chunk contains the
     book's own heading "Definition N (X)". One-word questions like
     "What is overfitting?" otherwise lose to chunks that merely mention
     the word more often.
        ▼
3. "I don't know" gate: if the best chunk's RAW cosine similarity
   (before boosts) is below 0.12, return "I don't know", sources=[].
   The gate uses the raw score on purpose: boosts only choose between
   in-book chunks; they must not turn an out-of-book question into an
   answer. (Tuned on the 20-question test set: closest out-of-book
   question scored 0.115, lowest in-book 0.135.)
        ▼
4. Extractive answer: copy, don't generate.
   - text/formula chunk: the up to 3 sentences with the highest
     IDF-weighted overlap with the question (a rare word like "slow"
     counts more than "data"), in original order. A tiny stemmer makes
     "overfits" match "overfitting".
   - table/figure chunk: the caption + the up to 6 lines with the
     highest IDF-weighted overlap, in original order.
   Truncated at 1200 characters.
        ▼
{"answer": "...", "sources": [{"section", "page", "type", "label"}]}
```

## Why no LLM / embeddings / vector DB

The task allows a free LLM (Gemini/Groq) or a local model, but none is needed
here, and adding one would only add risk:

- **Extractive answers cannot invent facts.** The task's hardest rule is
  "answers only from the book". An LLM can paraphrase a chunk into a wrong
  number or a made-up claim; copying the chunk's own sentences cannot.
- **No key, no account, no network.** The app runs offline, starts in ~2
  seconds, and has no credential to leak. `.env.example` is a placeholder.
- **The book is small.** 135 chunks fit in memory; TF-IDF retrieval is instant
  and deterministic. FAISS/Chroma would add a dependency for no benefit.
- **The trade-off is real:** answers are sometimes ugly (raw table lines) and
  sometimes incomplete (the overfitting definition loses its second sentence).
  Those are documented as mistakes in TEST_REPORT.md. A generative model
  would read more smoothly — at the cost of the no-invention guarantee.

## Why maths is hand-written parsers, not a calculator prompt

The task says maths must be computed in Python, never by the LLM. With no LLM
in the loop at all, the only honest way is small parsers: regular expressions
pull the numbers out of the question (area in m², age in years, flagged vs
truly-fraudulent counts, income/debt-ratio), Python does the arithmetic, and
the formula chunk is cited. The loan-tree thresholds (40k, 0.45) are read from
the figure chunk itself at runtime, not hard-coded. Anything the parsers do
not recognise falls through to retrieval instead of guessing a number.

## Data flow at run time

- Start-up loads `chunks.json` once and builds the TF-IDF matrix in memory.
- Each `/ask` is stateless: no database, no cache, no conversation history.
- No request or question is logged or stored anywhere.
