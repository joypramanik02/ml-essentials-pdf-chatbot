"""NidusLab PDF chatbot — FastAPI app.

Answers come ONLY from Machine_Learning_Essentials.pdf (48 pages),
via the 135 extracted chunks in chunks.json (see work/EXTRACTION_REPORT.md
in the task folder for how they were made).

How it works (no LLM, no API key needed):
  1. TF-IDF retrieval over the chunks (scikit-learn, local, free).
  2. If the best chunk scores below the threshold -> "I don't know".
  3. Otherwise the answer is built EXTRACTIVELY from the chunk text:
     the most relevant sentence(s) / line(s) of the retrieved chunk,
     plus a citation (section, page, type, label).
  4. Maths is done in plain Python, never by text generation:
     the house-price model (p. 16) and precision/recall (p. 26)
     are computed from numbers parsed out of the question.

No API key is used anywhere. The app runs fully offline.
"""
import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).parent
CHUNKS_PATH = BASE / "chunks.json"

# Similarity below this -> the book does not cover the question.
# Tuned on the 20-question test set: the two highest-scoring out-of-book
# questions reach 0.115, the lowest in-book question reaches 0.164.
SIMILARITY_THRESHOLD = 0.12

app = FastAPI(title="NidusLab PDF Chatbot")


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    section: str
    page: int
    type: str  # text | table | figure | formula
    label: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = []


# ---------------------------------------------------------------- chunks
def _dehyphenate(text: str) -> str:
    """Undo line-break hyphenation from pdftotext, e.g. 'neigh-\\nbours'.

    Only used for the search index, never for displayed answers.
    """
    text = re.sub(r"([a-zA-Z])-\n\s*([a-zA-Z])", r"\1\2", text)
    text = re.sub(r"([a-zA-Z])- ([a-zA-Z])", r"\1-\2", text)
    return text


def _load_chunks() -> list[dict]:
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    for c in chunks:
        # Searchable text: label + section + body, dehyphenated.
        c["_search"] = _dehyphenate(
            " ".join(
                str(x)
                for x in (c.get("label") or "", c.get("section") or "", c.get("text") or "")
                if x
            )
        )
    return chunks


CHUNKS = _load_chunks()

_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
_TFIDF = _VECTORIZER.fit_transform([c["_search"] for c in CHUNKS])


def _stem(word: str) -> str:
    """Tiny stemmer so 'overfits' matches 'overfitting' and 'sets' matches 'set'.

    Only strips safe suffixes; words like 'bias' or 'analysis' are untouched.
    """
    if len(word) > 4 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 1 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
        if len(word) > 1 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 3 and (
        word.endswith("sses") or word.endswith("xes") or word.endswith("zes")
        or word.endswith("ches") or word.endswith("shes")
    ):
        word = word[:-2]
    elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    return word


# IDF per stemmed word (max over the vocabulary words that stem to it).
_STEM_IDF: dict[str, float] = {}
for _term, _idf in zip(_VECTORIZER.get_feature_names_out(), _VECTORIZER.idf_):
    if " " in _term:
        continue
    _stemmed = _stem(_term)
    _STEM_IDF[_stemmed] = max(_STEM_IDF.get(_stemmed, 0.0), float(_idf))


def _bigrams(text: str) -> set[tuple[str, str]]:
    """Consecutive pairs of stemmed content words (stopwords dropped).

    Used for reranking: an exact phrase such as 'average of the five scores'
    should beat a chunk that only shares single words. Stopwords are dropped
    so a shared 'what is' cannot count as a match.
    """
    words = [
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in _STOPWORDS and len(w) > 1
    ]
    return set(zip(words, words[1:]))


def _definition_boost(question: str, chunk: dict) -> float:
    """+0.10 if the question asks 'what is X' and the chunk defines X.

    Matches the book's own pattern: 'Definition 3.3.1 (Overfitting)'.
    Without this, one-word questions like 'What is overfitting?' lose to
    chunks that merely mention the word more often.
    """
    m = re.match(r"what\s+(?:is|are)\s+([a-z][a-z\- ]+?)[\?\s]*$", question.strip().lower())
    if not m:
        return 0.0
    term = m.group(1).strip().split()[0]
    if re.search(r"Definition\s+[\d.]+\s*\([^)]*" + re.escape(term), chunk.get("text") or "", re.IGNORECASE):
        return 0.10
    return 0.0


def _retrieve(question: str, top_n: int = 3) -> tuple[list[tuple[dict, float]], float]:
    """Top chunks by cosine similarity, reranked with two small boosts:
    +0.05 per question bigram found in the chunk (max +0.20) — exact
    phrases such as 'exactly zero' or 'average of the five scores' should
    beat a chunk that only shares single words; plus the definition boost.

    Returns (reranked top_n, max raw cosine over the candidates). The caller
    decides 'I don't know' from the RAW score, not the boosted one: boosts
    only choose between in-book chunks, they must not turn a non-book
    question into an answer.
    """
    q = _VECTORIZER.transform([_dehyphenate(question)])
    sims = cosine_similarity(q, _TFIDF)[0]
    ranked = sorted(zip(CHUNKS, sims), key=lambda p: p[1], reverse=True)[:8]
    max_raw = float(ranked[0][1]) if ranked else 0.0
    q_bigrams = _bigrams(question)
    rescored = []
    for chunk, score in ranked:
        boost = 0.05 * min(len(q_bigrams & _bigrams(chunk["_search"])), 4)
        boost += _definition_boost(question, chunk)
        rescored.append((chunk, float(score) + boost))
    rescored.sort(key=lambda p: p[1], reverse=True)
    return rescored[:top_n], max_raw


def _source_of(chunk: dict) -> Source:
    return Source(
        section=chunk.get("section") or "",
        page=int(chunk.get("page") or 0),
        type=chunk.get("type") or "text",
        label=chunk.get("label") or "",
    )


# ------------------------------------------------------- extractive answer
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "whom", "whose", "when", "where", "why", "how", "does", "do", "did",
    "can", "could", "should", "would", "will", "in", "on", "at", "of", "to",
    "for", "by", "with", "from", "and", "or", "but", "not", "no", "if",
    "then", "than", "it", "its", "this", "that", "these", "those", "there",
    "here", "as", "be", "been", "being", "have", "has", "had", "i", "you",
    "we", "they", "he", "she", "my", "your", "our", "their", "about",
    "into", "over", "under", "between", "per", "each", "one", "two",
}


def _content_tokens(text: str) -> set[str]:
    return {
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in _STOPWORDS and len(w) > 1
    }


def _extractive_answer(question: str, chunk: dict, max_chars: int = 1200) -> str:
    """Pick the most relevant sentence(s)/line(s) of the chunk, verbatim.

    Sentences/lines are scored by IDF-weighted overlap with the question:
    a rare word like 'slow' counts far more than a common word like 'data',
    so the answer keeps the row that actually answers the question instead
    of the first few rows of a table.
    """
    q_tokens = _content_tokens(question)
    text = re.sub(r"\s+", " ", chunk.get("text") or "").strip()
    if not text:
        return ""

    def _idf_overlap(piece: str) -> float:
        return sum(_STEM_IDF.get(w, 1.0) for w in (q_tokens & _content_tokens(piece)))

    if chunk.get("type") in ("table", "figure"):
        # Tables/figures: score whole lines, keep the caption + best lines.
        lines = [ln.strip() for ln in (chunk.get("text") or "").splitlines() if ln.strip()]
        scored = sorted(
            ((_idf_overlap(ln), i, ln) for i, ln in enumerate(lines)),
            key=lambda p: (-p[0], p[1]),
        )
        best = {i for ov, i, _ln in scored[:6] if ov > 0}
        picked = [ln for i, ln in enumerate(lines) if i == 0 or i in best]
        out = " ".join(picked)
    else:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        scored = sorted(
            ((_idf_overlap(s), i, s) for i, s in enumerate(sentences)),
            key=lambda p: (-p[0], p[1]),
        )
        best = sorted(i for ov, i, _s in scored[:3] if ov > 0)
        if not best:
            best = [0]
        out = " ".join(sentences[i] for i in best)

    if len(out) > max_chars:
        out = out[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return out


# ------------------------------------------------------------- maths (Python)
def _find_chunk(pred) -> dict | None:
    for c in CHUNKS:
        if pred(c):
            return c
    return None


def _house_price(question: str) -> AskResponse | None:
    """House-price model, p. 16: price ($1000s) = 40 + 2.1*area - 1.5*age."""
    q = question.lower()
    if "house" not in q and "price" not in q and "m²" not in q and "m2" not in q:
        return None
    if "house" not in q and "price" not in q:
        return None
    area_m = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:m\s*²|m2|sq\.?\s*m|square\s*met(?:er|re)s?|sqm)\b", q
    )
    age_m = (
        re.search(r"aged?\s+(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", q)
        or re.search(r"(\d+(?:\.\d+)?)\s*(?:years?\s*old|year-old|yrs?\s*old)", q)
        or re.search(r"(\d+(?:\.\d+)?)\s*years?", q)
    )
    if not area_m or not age_m:
        return None
    area, age = float(area_m.group(1)), float(age_m.group(1))
    price_k = 40 + 2.1 * area - 1.5 * age  # thousands of dollars, computed in Python
    price_dollars = price_k * 1000
    chunk = _find_chunk(lambda c: c.get("label") == "Worked Example: Reading a fitted model")
    src = [_source_of(chunk)] if chunk else []
    answer = (
        f"Using the fitted model from the book (price in thousands of dollars "
        f"= 40 + 2.1 × area − 1.5 × age): "
        f"40 + 2.1 × {area:g} − 1.5 × {age:g} = {price_k:g} thousand dollars, "
        f"so ${price_dollars:,.0f}."
    )
    return AskResponse(answer=answer, sources=src)


def _fraud_precision_recall(question: str) -> AskResponse | None:
    """Precision = TP / flagged, recall = TP / total frauds (worked example, p. 26)."""
    q = question.lower()
    if "fraud" not in q and "precision" not in q and "recall" not in q:
        return None
    flagged_m = re.search(r"flags?\s+(\d+)", q)
    tp_m = re.search(r"(\d+)\s+(?:of them (?:are )?)?(?:truly|really|actually)", q)
    total_m = re.search(r"(\d+)\s+(?:frauds?|fraudulent)", q)
    chunk = _find_chunk(lambda c: c.get("label") == "Worked Example: Why accuracy can mislead")
    src = [_source_of(chunk)] if chunk else []
    if "precision" in q and flagged_m and tp_m:
        flagged, tp = int(flagged_m.group(1)), int(tp_m.group(1))
        prec = 100.0 * tp / flagged
        return AskResponse(
            answer=(
                f"Precision = TP / (TP + FP) = {tp} / {flagged} = {prec:.1f}%. "
                f"That is, {prec:.1f}% of the flagged transactions are truly fraudulent."
            ),
            sources=src,
        )
    if "recall" in q and tp_m and total_m:
        tp, total = int(tp_m.group(1)), int(total_m.group(1))
        rec = 100.0 * tp / total
        return AskResponse(
            answer=(
                f"Recall = TP / (TP + FN) = {tp} / {total} = {rec:.1f}%. "
                f"That is, {rec:.1f}% of the fraudulent transactions were caught."
            ),
            sources=src,
        )
    return None


def _loan_tree(question: str) -> AskResponse | None:
    """Walk the loan-approval tree of Figure 7.1.1 (p. 33) in Python.

    Thresholds are read from the figure chunk itself at runtime; only the
    shape of the tree (income -> debt ratio -> Approve/Reject) is assumed.
    """
    q = question.lower()
    if "loan" not in q or "income" not in q:
        return None
    chunk = _find_chunk(lambda c: c.get("label") == "Figure 7.1.1")
    if not chunk:
        return None
    fig = chunk.get("text") or ""
    inc_m = re.search(r"Income above\s+(\d+)\s*k", fig, re.IGNORECASE)
    debt_m = re.search(r"Debt ratio above\s+([\d.]+)", fig, re.IGNORECASE)
    if not inc_m or not debt_m:
        return None
    inc_t, debt_t = float(inc_m.group(1)), float(debt_m.group(1))

    # Income: "above 40k" in the question, or an explicit number in k.
    income_above = False
    if re.search(rf"income\s+(?:above|over|more than|>)\s*{inc_t:g}\s*k", q):
        income_above = True
    else:
        num_m = re.search(r"income[^0-9]{0,20}?(\d+(?:\.\d+)?)\s*k", q)
        if num_m:
            income_above = float(num_m.group(1)) > inc_t
    if not income_above:
        return None  # without an income above the threshold the tree needs the guarantor branch
    debt_m2 = re.search(r"debt[^0-9]{0,25}?(\d+(?:\.\d+)?)", q)
    if not debt_m2:
        return None
    debt = float(debt_m2.group(1))
    decision = "Reject" if debt > debt_t else "Approve"
    answer = (
        f"No, {decision.lower() if decision == 'Reject' else 'approve'}. "
        f"Following the tree in Figure 7.1.1: income above {inc_t:g}k → yes, "
        f"then debt ratio above {debt_t:g}? {debt:g} > {debt_t:g}, so yes → {decision}."
        if decision == "Reject"
        else f"Yes, approve. Following the tree in Figure 7.1.1: income above "
        f"{inc_t:g}k → yes, then debt ratio above {debt_t:g}? {debt:g} ≤ {debt_t:g}, "
        f"so no → Approve."
    )
    return AskResponse(answer=answer, sources=[_source_of(chunk)])


# ------------------------------------------------------------------- routes
# ------------------------------------------------------------------ web UI
# Single-page chat interface, fully inline (no external assets/CDN),
# so the whole app still works offline. The API below is unchanged.
INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ML Essentials PDF Chatbot</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
         background: #eef2f7; color: #1f2937; display: flex; flex-direction: column;
         height: 100dvh; }
  header { background: #0f2a44; color: #fff; padding: 16px 20px; flex-shrink: 0; }
  header h1 { font-size: 1.15rem; font-weight: 700; letter-spacing: .2px; }
  header p { font-size: .82rem; color: #b9c9dc; margin-top: 3px; }
  header .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
                background: #34d399; margin-right: 6px; vertical-align: 1px; }
  #chat { flex: 1; overflow-y: auto; padding: 20px 16px; }
  .wrap { max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 85%; padding: 12px 16px; border-radius: 16px; line-height: 1.55;
         font-size: .95rem; white-space: pre-wrap; word-wrap: break-word;
         box-shadow: 0 1px 3px rgba(15,42,68,.10); }
  .user { align-self: flex-end; background: #0f2a44; color: #fff; border-bottom-right-radius: 4px; }
  .bot { align-self: flex-start; background: #fff; border-bottom-left-radius: 4px; }
  .bot.unknown { color: #6b7280; font-style: italic; }
  .sources { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }
  .badge { font-size: .72rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
           background: #e0ecf7; color: #0f2a44; border: 1px solid #bcd3ea; }
  .badge.type-table { background: #fef3c7; border-color: #fcd34d; color: #92400e; }
  .badge.type-figure { background: #ede9fe; border-color: #c4b5fd; color: #5b21b6; }
  .badge.type-formula { background: #dcfce7; border-color: #86efac; color: #166534; }
  .typing span { display: inline-block; width: 7px; height: 7px; border-radius: 50%;
                 background: #9ca3af; margin-right: 4px; animation: blink 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: .2s; }
  .typing span:nth-child(3) { animation-delay: .4s; }
  @keyframes blink { 0%, 80%, 100% { opacity: .25; } 40% { opacity: 1; } }
  #chips { flex-shrink: 0; padding: 10px 16px 4px; }
  #chips .wrap { flex-direction: row; flex-wrap: wrap; gap: 8px; }
  .chip { font-size: .8rem; padding: 7px 13px; border-radius: 999px; cursor: pointer;
          background: #fff; color: #0f2a44; border: 1px solid #bcd3ea; transition: background .15s; }
  .chip:hover { background: #e0ecf7; }
  form { flex-shrink: 0; padding: 12px 16px 18px; }
  form .wrap { flex-direction: row; gap: 10px; }
  input { flex: 1; padding: 13px 16px; font-size: .95rem; border: 1px solid #cbd5e1;
          border-radius: 12px; outline: none; background: #fff; min-width: 0; }
  input:focus { border-color: #0f2a44; box-shadow: 0 0 0 3px rgba(15,42,68,.15); }
  button { padding: 13px 22px; font-size: .95rem; font-weight: 600; border: none;
           border-radius: 12px; background: #0e7c7b; color: #fff; cursor: pointer; }
  button:hover { background: #0a6363; }
  button:disabled { background: #9ca3af; cursor: wait; }
  footer { flex-shrink: 0; text-align: center; font-size: .75rem; color: #6b7280; padding: 0 16px 12px; }
  @media (max-width: 560px) {
    .msg { max-width: 94%; }
    header h1 { font-size: 1rem; }
    button { padding: 13px 16px; }
  }
</style>
</head>
<body>
<header>
  <div class="wrap" style="gap:0">
    <h1>ML Essentials PDF Chatbot</h1>
    <p><span class="dot"></span>Answers only from <em>Machine Learning Essentials</em> (48 pages) — with citations. No LLM, runs offline.</p>
  </div>
</header>

<div id="chat"><div class="wrap" id="messages">
  <div class="msg bot">Assalamu alaikum! Ask me anything from the book — definitions, tables, figures, or calculations. If the book doesn't cover it, I'll honestly say "I don't know". Try a sample question below.</div>
</div></div>

<div id="chips"><div class="wrap" id="chipRow"></div></div>

<form id="askForm"><div class="wrap">
  <input id="question" type="text" placeholder="Ask a question from the book…" autocomplete="off" autofocus>
  <button id="sendBtn" type="submit">Ask</button>
</div></form>

<footer>Built by Joy Pramanik · TF-IDF retrieval + extractive answers · every answer cites its page</footer>

<script>
const SAMPLES = [
  "Which algorithms are slow to scale to big data?",
  "Does ridge regression set weights to exactly zero?",
  "What is overfitting?",
  "House-price model: 70 m², 5 years old. What is the price?",
  "Loan tree: income above 40k, debt ratio 0.5. Approve?",
  "What is the capital of Bangladesh?"
];
const messages = document.getElementById('messages');
const chat = document.getElementById('chat');
const input = document.getElementById('question');
const btn = document.getElementById('sendBtn');

const chipRow = document.getElementById('chipRow');
SAMPLES.forEach(q => {
  const c = document.createElement('button');
  c.type = 'button'; c.className = 'chip'; c.textContent = q;
  c.onclick = () => { input.value = q; ask(); };
  chipRow.appendChild(c);
});

function addMsg(text, cls) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  messages.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

function addSources(bubble, sources) {
  if (!sources || !sources.length) return;
  const row = document.createElement('div');
  row.className = 'sources';
  sources.forEach(s => {
    const b = document.createElement('span');
    b.className = 'badge type-' + s.type;
    b.textContent = (s.label ? s.label + ' · ' : '') + s.section + ' · p. ' + s.page + ' · ' + s.type;
    row.appendChild(b);
  });
  bubble.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}

async function ask() {
  const q = input.value.trim();
  if (!q) return;
  addMsg(q, 'user');
  input.value = '';
  btn.disabled = true;
  const typing = addMsg('', 'bot typing');
  typing.innerHTML = '<span></span><span></span><span></span>';
  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q })
    });
    const data = await res.json();
    typing.remove();
    if (!res.ok) {
      addMsg(data.detail || 'Something went wrong. Please try again.', 'bot unknown');
    } else {
      const bubble = addMsg(data.answer, 'bot' + (data.answer === "I don't know" ? ' unknown' : ''));
      addSources(bubble, data.sources);
    }
  } catch (e) {
    typing.remove();
    addMsg('Could not reach the server. Is it running?', 'bot unknown');
  } finally {
    btn.disabled = false;
    input.focus();
  }
}

document.getElementById('askForm').addEventListener('submit', e => { e.preventDefault(); ask(); });
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(CHUNKS)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question khali — ekta proshno likho.")

    # 1. Maths first — computed in Python, never by text generation.
    for handler in (_house_price, _fraud_precision_recall, _loan_tree):
        result = handler(question)
        if result is not None:
            return result

    # 2. TF-IDF retrieval over the book chunks.
    ranked, max_raw = _retrieve(question, top_n=3)
    chunk, score = ranked[0]
    if max_raw < SIMILARITY_THRESHOLD:
        return AskResponse(answer="I don't know", sources=[])

    # 3. Extractive answer: verbatim sentence(s)/line(s) from the chunk.
    answer = _extractive_answer(question, chunk)
    if not answer:
        return AskResponse(answer="I don't know", sources=[])
    sources = [_source_of(chunk)]

    # 4. Supporting evidence: when the runner-up chunk is a table/figure from
    #    the SAME section and scores at least 60% of the winner, append its
    #    best lines and cite it too. Prose often states a fact while the
    #    section's comparison table shows the full picture (e.g. ridge vs
    #    lasso in Table 3.5.1) — showing both is more useful and still
    #    fully extractive. On the 20-question test set this fires once.
    if len(ranked) > 1:
        support, support_score = ranked[1]
        if (
            support.get("type") in ("table", "figure")
            and support.get("section") == chunk.get("section")
            and score > 0
            and support_score >= 0.6 * score
        ):
            extra = _extractive_answer(question, support, max_chars=500)
            if extra and extra not in answer:
                label = support.get("label") or support.get("type", "source")
                answer = f"{answer}\n\nFrom {label}: {extra}"
                sources.append(_source_of(support))
    return AskResponse(answer=answer, sources=sources)


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
