# Project 4 — AI-Powered Student Assistance System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit&logoColor=white)
![NLP](https://img.shields.io/badge/Retrieval-Hybrid%20TF--IDF-0D9488)
![Knowledge Base](https://img.shields.io/badge/Built--in%20FAQs-29%20Entries%20%7C%206%20Categories-6366F1)

**Course alignment:** DeepLearning.AI / Coursera — *AI For Everyone*  
**Student:** Uttam Kumar Gupta (`24TEC2CS173`) · B.Tech CSE, Semester V, Section B

---

## Overview

This application demonstrates an explainable, zero-hallucination **local retrieval-based question-answering assistant** tailored for academic and A6 CSE viva support. Instead of generating unverified answers with an external LLM, it ranks curated knowledge-base entries using a hybrid lexical + subword + keyword similarity model and falls back safely whenever query confidence drops below a configurable threshold.

---

## Module Architecture

```text
04_AI_Student_Assistant/
├── __init__.py    # Package marker enabling isolated import by root hub (app.py)
├── app.py         # Standalone Streamlit entrypoint (page config + render_app)
├── logic.py       # FAQEntry dataclass, 29-entry DEFAULT_FAQ, HybridFAQRetriever, 12-query IR benchmark
├── ui.py          # 3-tab Streamlit UI (Chat, Retrieval Inspector & Metrics, KB Manager)
└── README.md      # Project documentation
```

---

## Hybrid Retrieval Engine (`logic.py`)

`HybridFAQRetriever` indexes `question + keywords` for each `FAQEntry` and scores incoming queries using three complementary signals:

| Signal | Implementation | Weight | Purpose |
|---|---|---|---|
| **Word TF-IDF** | `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` + cosine similarity | `0.55` | Captures exact terms and two-word academic phrases |
| **Character N-Gram TF-IDF** | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + cosine similarity | `0.30` | Adds resilience to minor typos, plurals, and word-form variations |
| **Keyword / Token Overlap** | Alphanumeric token overlap (`[a-z0-9]+`) against `question` ∪ `keywords`, normalized by `max(1, min(len(q_tokens), 4))` | `0.15` | Boosts concise domain-keyword queries (e.g., `vlsm`, `dora`, `tfidf`) |

$$\text{Hybrid Score} = 0.55 \cdot S_{\text{word}} + 0.30 \cdot S_{\text{char}} + 0.15 \cdot \min(1.0, S_{\text{keyword}})$$

### Confidence Tiers & Safe Fallback (`ui.py`)
- **Threshold Slider:** Configurable from `0.05` to `0.70` (default **`0.18`**).
- **High Confidence:** `score >= max(0.45, threshold + 0.22)`
- **Medium Confidence:** `threshold <= score < max(0.45, threshold + 0.22)`
- **Fallback Triggered:** `score < threshold` — returns an explicit out-of-scope notice prompting the user to rephrase, reset category filtering, or consult faculty.

---

## Built-in Knowledge Base (`29` Entries across `6` Categories)

| Category | ID Range | Count | Topics Covered |
|---|---|---|---|
| **A6 Project & Viva** | `A6-01` – `A6-04` | 4 | A6 objectives, report structure, live demo expectations, viva prep |
| **DAA & Algorithms** | `DAA-01` – `DAA-06` | 6 | Merge vs Quick Sort, randomized/median-of-three pivots, Binary Search, BFS vs Dijkstra, Big-O/Ω/Θ |
| **Computer Networks** | `CN-01` – `CN-07` | 7 | Networking fundamentals, VLAN segmentation, CIDR & VLSM, TCP vs UDP, 3-way handshake, DNS/DHCP/ARP, ACLs |
| **Machine Learning** | `ML-01` – `ML-05` | 5 | Supervised ML, regression vs classification, Pipeline leakage prevention, overfitting/Ridge, Precision vs Recall |
| **Artificial Intelligence** | `AI-01` – `AI-05` | 5 | AI vs ML, TF-IDF & cosine similarity, retrieval QA vs generative LLMs, threshold fallback |
| **Engineering & Git** | `ENG-01` – `ENG-02` | 2 | Separating `logic.py` from `ui.py`, environment setup & running the repository |

---

## Key Features (`ui.py`)

1. **Conversational Assistant Tab:**
   - Sidebar category filter (`All Categories` or any specific domain), similarity threshold slider, and chat history reset.
   - Four one-click quick-starter prompts and contextual clickable follow-up suggestions.
   - Expandable **Why this answer?** inspector showing the Top-3 candidate matches with `Hybrid Score`, `Word TF-IDF`, `Char N-Gram`, and `Shared Terms`.
2. **Retrieval Inspector & Metrics Tab:**
   - Live query analyzer displaying extracted tokens, Top-6 TF-IDF weighted terms/bigrams, and a Top-5 candidate horizontal bar chart with a vertical threshold cutoff line.
   - Built-in **12-Query IR Benchmark** (`EVAL_BENCHMARK_QUERIES`) computing `Top-1 Accuracy`, `Top-3 Hit Rate`, and `Mean Reciprocal Rank (MRR)`. At the default `0.18` threshold on the built-in 29-entry knowledge base, the retriever achieves **`100.0%` Top-1 Accuracy**, **`100.0%` Top-3 Hit Rate**, and **`1.000` MRR**.
3. **Knowledge Base Manager Tab:**
   - Filterable table view of all FAQ entries and one-click JSON export (`a6_student_assistant_kb.json`).
   - Live form to add custom `CUSTOM-XX` FAQ entries into `st.session_state` with instant TF-IDF index rebuilding.

---

## Setup & Run

### Standalone Mode
```bash
cd 04_AI_Student_Assistant
pip install -r ../requirements.txt
streamlit run app.py
```

### Unified Portfolio Hub (From Repository Root)
```bash
streamlit run app.py
```
Select **04 · AI Assistant** from the sidebar.

### Automated Unit Tests (From Repository Root)
```bash
python -m unittest discover -s tests -v
```
`TestAIProject.test_retrieval_accuracy_and_fallback` verifies:
- In-domain query `"What is the difference between regression and classification?"` resolves to `ML-02` with score `>= 0.18`.
- Out-of-scope query `"purple elephant quantum banana recipe"` scores `< 0.18` (triggering safe fallback).
- Built-in 12-query evaluation benchmark maintains `Top-1 Accuracy >= 0.85`.

---

## Test Cases & Viva Demonstration Scenarios

| Test ID | Sample Query / Action | Expected Behaviour |
|---|---|---|
| `AI-01` | `"What is the objective of the A6 project?"` | Matches `A6-01` above threshold with confidence badge & follow-ups |
| `AI-02` | `"What is the difference between regression and classification?"` | Ranks `ML-02` first (`score >= 0.18`) and shows shared terms |
| `AI-03` | `"tcp three way handshake syn ack"` | Matches `CN-05` even with short keyword-style phrasing |
| `AI-04` | `"purple elephant quantum banana recipe"` | Scores below `0.18` and returns `Fallback Triggered` safety message |
| `AI-05` | Add a custom entry in **Knowledge Base Manager** and query it | Assigns `CUSTOM-30`, rebuilds TF-IDF index, and retrieves it immediately |

---

## Viva Walkthrough Notes

- **Why hybrid retrieval?** Word TF-IDF handles exact keywords and bigrams, character n-grams handle typos/stemming variations, and explicit keyword overlap prevents short domain acronyms (`VLSM`, `DORA`, `MRR`) from being diluted.
- **Why retrieval over an external LLM here?** Retrieval guarantees deterministic, auditable citations (`matched_id` + shared TF-IDF terms) and eliminates hallucinated academic policies without external API keys or network dependencies.

## Limitations

- Retrieval-based local NLP prototype; it does not synthesize free-form generative answers via an external LLM.
- Does not connect to live university ERP/LMS systems or student records.
- Custom FAQs added via **Knowledge Base Manager** persist only for the active Streamlit session unless exported to JSON.
