# Project 4 — AI-Powered Student Assistance System

**Course alignment:** DeepLearning.AI / Coursera — *AI For Everyone*.

## Features
- **Conversational Chat UI:** Multi-turn Streamlit chat with category filtering, quick-starter prompts, confidence badges, and clickable follow-up suggestions.
- **Hybrid Retrieval Engine:** Combines Word TF-IDF `(1,2)`, Character N-Gram TF-IDF `(3,5)`, and keyword overlap with an explicit similarity threshold fallback.
- **Explainable Retrieval Inspector & Benchmark:** Inspect extracted query tokens, TF-IDF term weights, top-5 candidate score chart, and built-in IR evaluation metrics (`Top-1 Accuracy`, `Top-3 Hit Rate`, `MRR`).
- **Live Knowledge Base Manager:** Browse 29+ categorized FAQs, export JSON, and add custom Q&A entries with instant index rebuilding.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Limitation
Retrieval-based local NLP prototype; it does not call an external generative LLM or connect to university systems.
