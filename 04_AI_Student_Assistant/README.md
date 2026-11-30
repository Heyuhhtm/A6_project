# Project 4 — AI-Powered Student Assistance System

**Course alignment:** DeepLearning.AI / Coursera — *AI For Everyone*.

## Problem
Students may need help locating basic academic and technical information across multiple resources. This prototype demonstrates a small question-answering assistant grounded in a local FAQ.

## How it works
1. A local FAQ stores approved sample questions and answers.
2. TF-IDF converts each question into a vector.
3. Cosine similarity ranks the FAQ questions against the user's query.
4. The best match is returned only when it exceeds a configurable threshold.
5. Otherwise, the assistant gives a safe fallback.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Demonstration questions
- What is the objective of the A6 project?
- What is DAA?
- What is supervised machine learning?
- What is the difference between regression and classification?
- What is a project demonstration?
- Ask an unrelated question to demonstrate fallback behaviour.

## Limitation
This is a retrieval-based NLP prototype. It does not generate new answers with a large language model, access private student records, or connect to university services. FAQ content must be verified by an authorized content owner.
