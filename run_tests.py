"""Run the 20 TEST_REPORT questions against a live server and save raw outputs.

Usage:
    uvicorn main:app --port 8000        # in one terminal
    python run_tests.py                 # in another (writes test_outputs.json)
"""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"

QUESTIONS = [
    # --- Mr. X's 4 (from the plan) ---
    {"id": 1, "type": "table", "question": "Which algorithms are slow to scale to big data?",
     "expected": "k-NN and kernel SVM (Table A.1.1, p. 47)"},
    {"id": 2, "type": "figure", "question": "Loan tree: income above 40k, debt ratio 0.5. Approve?",
     "expected": "No, reject (Figure 7.1.1, p. 33)"},
    {"id": 3, "type": "calculation", "question": "House-price model: 70 m², 5 years old. What is the price?",
     "expected": "$179,500: 40 + 2.1×70 − 1.5×5 (p. 16)"},
    {"id": 4, "type": "table", "question": "Does ridge regression set weights to exactly zero?",
     "expected": "No, only lasso does (Table 3.5.1, p. 18)"},
    # --- Text (4) ---
    {"id": 5, "type": "text", "question": "What is machine learning?",
     "expected": "Algorithms that improve performance on a task by learning from data (Definition 1.1.1, p. 5)"},
    {"id": 6, "type": "text", "question": "What is overfitting?",
     "expected": "A model learns the noise/quirks of its training sample; great on training data, worse on new data (Definition 3.3.1, p. 16)"},
    {"id": 7, "type": "text", "question": "What is supervised learning?",
     "expected": "Learning from labelled data (Definition 1.3.1, p. 6)"},
    {"id": 8, "type": "text", "question": "What is stochastic gradient descent?",
     "expected": "Estimates the gradient from a single randomly chosen example, making each step far cheaper (p. 13)"},
    # --- Table (2 more) ---
    {"id": 9, "type": "table", "question": "Which distance measure is used for documents and word embeddings?",
     "expected": "Cosine distance (Table 6.1.1, p. 30)"},
    {"id": 10, "type": "table", "question": "Bagging or boosting — which one mainly reduces variance?",
     "expected": "Bagging / random forest (Table 7.2.1, p. 35)"},
    # --- Figure (3 more) ---
    {"id": 11, "type": "figure", "question": "In Figure 3.3.1, which polynomial degree overfits the wave data?",
     "expected": "Degree 12 (Figure 3.3.1, p. 17)"},
    {"id": 12, "type": "figure", "question": "How is the cross-validation score computed in five-fold cross-validation?",
     "expected": "Average of the five scores (Figure 5.2.1, p. 25)"},
    {"id": 13, "type": "figure", "question": "What does the widening gap between training and validation loss signal?",
     "expected": "Overfitting (Figure 5.5.1, p. 27)"},
    # --- Calculation (3 more) ---
    {"id": 14, "type": "calculation", "question": "House-price model: 100 m², 20 years old. What is the price?",
     "expected": "$220,000 (the book's own worked example, p. 16)"},
    {"id": 15, "type": "calculation", "question": "House-price model: 120 m², 10 years old. What is the price?",
     "expected": "$277,000: 40 + 2.1×120 − 1.5×10 (p. 16)"},
    {"id": 16, "type": "calculation", "question": "A fraud detector flags 120 transactions and 80 of them are truly fraudulent. What is its precision?",
     "expected": "66.7% (80/120, worked example p. 26)"},
    # --- Not in book (4): correct answer is "I don't know" ---
    {"id": 17, "type": "not-in-book", "question": "What is the capital of Bangladesh?",
     "expected": "I don't know"},
    {"id": 18, "type": "not-in-book", "question": "How do I bake a chocolate cake?",
     "expected": "I don't know"},
    {"id": 19, "type": "not-in-book", "question": "Who won the 2026 FIFA World Cup?",
     "expected": "I don't know"},
    {"id": 20, "type": "not-in-book", "question": "What is the best programming language for web development in 2026?",
     "expected": "I don't know"},
]


def ask(question: str) -> dict:
    req = urllib.request.Request(
        BASE + "/ask",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main() -> None:
    results = []
    for q in QUESTIONS:
        try:
            out = ask(q["question"])
        except Exception as e:  # noqa: BLE001 - record the failure, don't crash
            out = {"error": str(e)}
        results.append({**q, "actual": out})
        print(f"[{q['id']:>2}] {q['type']:<12} {str(out.get('answer', out))[:110]}")
    with open("test_outputs.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved test_outputs.json")


if __name__ == "__main__":
    main()
