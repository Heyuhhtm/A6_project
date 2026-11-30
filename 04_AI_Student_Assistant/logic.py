"""Hybrid TF-IDF + character n-gram FAQ retrieval and evaluation logic for Project 4 (AI)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class FAQEntry:
    """Single structured knowledge-base item."""

    id: str
    category: str
    question: str
    answer: str
    keywords: List[str] = field(default_factory=list)
    follow_ups: List[str] = field(default_factory=list)


DEFAULT_FAQ: List[FAQEntry] = [
    FAQEntry(
        "A6-01",
        "A6 Project & Viva",
        "What is the objective of the A6 project?",
        "The A6 project demonstrates subject-related learning through a project report, presentation, and working demonstration. Always follow the latest guidelines issued by your department.",
        ["a6", "objective", "purpose", "goal", "course", "evaluation"],
        ["What should a project report contain?", "How do I prepare for a viva?"],
    ),
    FAQEntry(
        "A6-02",
        "A6 Project & Viva",
        "What should a project report contain?",
        "A project report commonly includes a cover page, certificate, declaration, acknowledgement, abstract, table of contents, introduction, literature review, proposed system, design, implementation, testing, conclusion, references, and appendix as required by department guidelines.",
        ["report", "sections", "format", "documentation", "chapters"],
        ["What is a project demonstration?", "How do I prepare for a viva?"],
    ),
    FAQEntry(
        "A6-03",
        "A6 Project & Viva",
        "What is a project demonstration?",
        "A project demonstration is a live walkthrough of the working application or simulation. It should show problem context, architecture, inputs, processing steps, outputs, test cases, and known limitations.",
        ["demo", "demonstration", "walkthrough", "presentation", "live"],
        ["How do I prepare for a viva?", "What should a project report contain?"],
    ),
    FAQEntry(
        "A6-04",
        "A6 Project & Viva",
        "How do I prepare for a viva?",
        "Be ready to explain the problem statement, objectives, architecture, technologies, algorithms, dataset or test inputs, evaluation results, limitations, and your individual contribution. Practise running the live app without relying only on slides.",
        ["viva", "oral", "exam", "questions", "defense", "prepare"],
        ["What is a project demonstration?", "What is overfitting and how do we prevent it?"],
    ),
    FAQEntry(
        "DAA-01",
        "DAA & Algorithms",
        "What is DAA?",
        "Design and Analysis of Algorithms (DAA) studies algorithm design paradigms—such as divide and conquer, greedy, and dynamic programming—and evaluates correctness, time complexity, and space complexity.",
        ["daa", "design", "analysis", "algorithms", "complexity"],
        ["What is the difference between Merge Sort and Quick Sort?", "What are Big-O, Big-Omega, and Big-Theta?"],
    ),
    FAQEntry(
        "DAA-02",
        "DAA & Algorithms",
        "What is the difference between Merge Sort and Quick Sort?",
        "Merge Sort always runs in O(n log n) time and is stable, but requires O(n) auxiliary space. Quick Sort sorts in-place with O(log n) expected stack space and O(n log n) average time, though a poor pivot choice can degrade it to O(n²).",
        ["merge sort", "quick sort", "pivot", "divide", "conquer", "sorting"],
        ["Why does randomized or median-of-three pivot help Quick Sort?", "What is Heap Sort?"],
    ),
    FAQEntry(
        "DAA-03",
        "DAA & Algorithms",
        "Why does randomized or median-of-three pivot help Quick Sort?",
        "Choosing the last or first element as pivot yields O(n²) worst-case time on already-sorted or reverse-sorted arrays. Random or median-of-three pivot selection makes balanced partitions highly likely, preserving O(n log n) expected runtime.",
        ["pivot", "randomized", "median", "worst case", "quick sort"],
        ["What is the difference between Merge Sort and Quick Sort?"],
    ),
    FAQEntry(
        "DAA-04",
        "DAA & Algorithms",
        "What is the prerequisite for Binary Search?",
        "Binary Search requires random-access ordered (sorted) data. Each comparison eliminates half of the remaining search space, giving O(log n) time compared to O(n) for Linear Search.",
        ["binary search", "linear search", "sorted", "prerequisite", "log n"],
        ["What is Jump Search?"],
    ),
    FAQEntry(
        "DAA-05",
        "DAA & Algorithms",
        "What is the difference between BFS and Dijkstra's algorithm?",
        "Breadth-First Search (BFS) finds shortest paths by hop count in unweighted graphs in O(V + E). Dijkstra's algorithm uses a priority queue to find minimum-cost paths in graphs with non-negative edge weights in O((V + E) log V).",
        ["bfs", "dfs", "dijkstra", "shortest path", "graph", "weighted"],
        ["What is DAA?"],
    ),
    FAQEntry(
        "DAA-06",
        "DAA & Algorithms",
        "What are Big-O, Big-Omega, and Big-Theta?",
        "Big-O gives an asymptotic upper bound (worst-case growth ceiling), Big-Omega gives a lower bound, and Big-Theta gives a tight bound when upper and lower asymptotic rates match.",
        ["big o", "omega", "theta", "asymptotic", "time complexity"],
        ["What is DAA?"],
    ),
    FAQEntry(
        "CN-01",
        "Computer Networks",
        "What is computer networking?",
        "Computer networking connects devices so they can exchange data and share resources reliably. Core concepts include topologies, VLANs, IPv4/IPv6 addressing, routing, switching, DNS, DHCP, TCP, UDP, and access control.",
        ["computer networking", "network", "lan", "tcp", "udp", "ip"],
        ["Why do we use VLANs in a campus or department network?", "What is the difference between TCP and UDP?"],
    ),
    FAQEntry(
        "CN-02",
        "Computer Networks",
        "Why do we use VLANs in a campus or department network?",
        "VLANs logically segment a physical switch fabric into isolated broadcast domains (e.g., Faculty, Labs, Student Wi-Fi, Management). This reduces broadcast traffic, simplifies administration, and enables least-privilege firewall rules between zones.",
        ["vlan", "segmentation", "broadcast domain", "trunk", "security", "802.1q"],
        ["How do firewall ACL rules enforce least privilege?"],
    ),
    FAQEntry(
        "CN-03",
        "Computer Networks",
        "What is CIDR and VLSM subnetting?",
        "CIDR (Classless Inter-Domain Routing) writes networks with a prefix length like /24. VLSM (Variable Length Subnet Masking) allocates differently sized subnets from one base block—largest requirement first—to minimize wasted IPv4 addresses.",
        ["cidr", "vlsm", "subnet", "subnetting", "mask", "ipv4", "usable hosts"],
        ["Why do we use VLANs in a campus or department network?"],
    ),
    FAQEntry(
        "CN-04",
        "Computer Networks",
        "What is the difference between TCP and UDP?",
        "TCP is connection-oriented (3-way handshake), reliable, ordered, and congestion-controlled—ideal for HTTP/HTTPS and SSH. UDP is connectionless and low-overhead—suited for DNS lookups, streaming, and real-time voice.",
        ["tcp", "udp", "handshake", "reliable", "connectionless", "transport"],
        ["How does the TCP 3-way handshake work?", "What are DNS, DHCP, and ARP?"],
    ),
    FAQEntry(
        "CN-05",
        "Computer Networks",
        "How does the TCP 3-way handshake work?",
        "First, the client sends SYN with an initial sequence number. Second, the server replies with SYN-ACK acknowledging the client and proposing its own sequence number. Third, the client sends ACK, establishing a bidirectional session.",
        ["3-way handshake", "syn", "syn-ack", "ack", "tcp"],
        ["What is the difference between TCP and UDP?"],
    ),
    FAQEntry(
        "CN-06",
        "Computer Networks",
        "What are DNS, DHCP, and ARP?",
        "DNS resolves human-readable domain names to IP addresses. DHCP automatically leases IP configurations (DORA: Discover, Offer, Request, Ack). ARP maps a known IPv4 address on a local subnet to its Layer-2 MAC address.",
        ["dns", "dhcp", "arp", "dora", "mac", "ip resolution"],
        ["What is computer networking?"],
    ),
    FAQEntry(
        "CN-07",
        "Computer Networks",
        "How do firewall ACL rules enforce least privilege?",
        "Access Control Lists (ACLs) evaluate packets top-to-bottom by priority, matching source, destination, and service/port. Specific allow rules appear first, followed by explicit isolation denies and a final implicit deny-all rule.",
        ["acl", "firewall", "least privilege", "allow", "deny", "policy"],
        ["Why do we use VLANs in a campus or department network?"],
    ),
    FAQEntry(
        "ML-01",
        "Machine Learning",
        "What is supervised machine learning?",
        "Supervised machine learning trains a model on labelled input-output pairs so it can generalize to unseen inputs. Regression predicts continuous quantities, while classification predicts discrete categories.",
        ["supervised", "machine learning", "labelled", "training", "ml"],
        ["What is the difference between regression and classification?", "Why do we split data into train and test sets?"],
    ),
    FAQEntry(
        "ML-02",
        "Machine Learning",
        "What is the difference between regression and classification?",
        "Regression predicts a continuous numerical target (e.g., exam score 0–100, evaluated via MAE, RMSE, R²). Classification predicts a discrete class label (e.g., at-risk vs on-track, evaluated via accuracy, precision, recall, F1, and ROC-AUC).",
        ["regression", "classification", "continuous", "discrete", "mae", "rmse", "accuracy"],
        ["When should we prioritize Recall vs Precision?", "What is supervised machine learning?"],
    ),
    FAQEntry(
        "ML-03",
        "Machine Learning",
        "Why do we put imputer and scaler inside a scikit-learn Pipeline?",
        "Keeping imputation and scaling inside a Pipeline ensures statistics (median, mean, standard deviation) are learned strictly from training folds and applied unchanged to validation/test folds, preventing data leakage.",
        ["pipeline", "scaler", "imputer", "data leakage", "preprocessing", "scikit-learn"],
        ["Why do we split data into train and test sets?"],
    ),
    FAQEntry(
        "ML-04",
        "Machine Learning",
        "What is overfitting and how do we prevent it?",
        "Overfitting occurs when a model memorizes training noise and performs poorly on unseen test data. We mitigate it using held-out validation/cross-validation, regularization (e.g., Ridge L2), limiting tree depth, or collecting cleaner data.",
        ["overfitting", "underfitting", "regularization", "ridge", "cross validation", "generalization"],
        ["Why do we put imputer and scaler inside a scikit-learn Pipeline?"],
    ),
    FAQEntry(
        "ML-05",
        "Machine Learning",
        "When should we prioritize Recall vs Precision?",
        "Prioritize Recall when missing a positive case is costly (e.g., missing an at-risk student needing support). Prioritize Precision when false alarms carry a high cost. F1-score balances both via their harmonic mean.",
        ["precision", "recall", "f1", "roc", "auc", "confusion matrix", "threshold"],
        ["What is the difference between regression and classification?"],
    ),
    FAQEntry(
        "AI-01",
        "Artificial Intelligence",
        "What is artificial intelligence?",
        "Artificial intelligence (AI) is the broad discipline of building systems that exhibit capabilities such as reasoning, learning, perception, planning, or natural language processing.",
        ["artificial intelligence", "ai", "definition", "capabilities"],
        ["What is the difference between AI and machine learning?", "What is retrieval-based QA vs generative AI?"],
    ),
    FAQEntry(
        "AI-02",
        "Artificial Intelligence",
        "What is the difference between AI and machine learning?",
        "AI is the overarching field of intelligent systems. Machine learning is a subset of AI where models learn patterns from data instead of relying solely on hand-coded rules.",
        ["ai vs ml", "difference", "artificial intelligence", "machine learning"],
        ["What is supervised machine learning?", "What is retrieval-based QA vs generative AI?"],
    ),
    FAQEntry(
        "AI-03",
        "Artificial Intelligence",
        "How do TF-IDF and cosine similarity work?",
        "TF-IDF weights terms higher when they occur frequently in a document but rarely across the rest of the knowledge base. Cosine similarity measures the angle between two TF-IDF vectors (0 to 1), finding the closest matching FAQ independent of length.",
        ["tf-idf", "tfidf", "cosine similarity", "vector", "nlp", "retrieval"],
        ["Why does the assistant use a similarity threshold and fallback?"],
    ),
    FAQEntry(
        "AI-04",
        "Artificial Intelligence",
        "What is retrieval-based QA vs generative AI?",
        "Retrieval-based QA matches user queries to verified entries in a curated local knowledge base and never invents new text. Generative AI (LLMs) synthesizes novel responses probabilistically and requires external grounding or guardrails to reduce hallucinations.",
        ["retrieval", "generative", "llm", "chatbot", "hallucination", "faq"],
        ["How do TF-IDF and cosine similarity work?", "Why does the assistant use a similarity threshold and fallback?"],
    ),
    FAQEntry(
        "AI-05",
        "Artificial Intelligence",
        "Why does the assistant use a similarity threshold and fallback?",
        "If no FAQ entry meets the minimum similarity threshold, returning a safe fallback prevents misleading off-topic answers. This transparency is essential in academic and institutional tools.",
        ["threshold", "fallback", "confidence", "out of scope", "safe"],
        ["How do TF-IDF and cosine similarity work?"],
    ),
    FAQEntry(
        "ENG-01",
        "Engineering & Git",
        "Why separate logic from UI in Python projects?",
        "Separating pure algorithms/models (`logic.py`) from the Streamlit interface (`ui.py`) improves maintainability, avoids code duplication across standalone and multi-page entrypoints, and enables fast automated unit testing.",
        ["architecture", "modular", "logic", "ui", "testing", "unit test"],
        ["How do I run all projects in this repository?"],
    ),
    FAQEntry(
        "ENG-02",
        "Engineering & Git",
        "How do I run all projects in this repository?",
        "Activate the Python virtual environment, install dependencies from `requirements.txt`, and run `streamlit run app.py` at the repository root for the unified 4-in-1 portal—or inside any individual project folder (`01_...` to `04_...`) to launch it standalone.",
        ["run", "install", "streamlit", "venv", "requirements", "launch"],
        ["What is the objective of the A6 project?"],
    ),
]


EVAL_BENCHMARK_QUERIES: List[Tuple[str, str]] = [
    ("purpose of a6 evaluation project", "A6-01"),
    ("sections needed in project report", "A6-02"),
    ("tips to prepare for viva defense", "A6-04"),
    ("compare merge sort and quicksort space", "DAA-02"),
    ("does binary search need sorted array", "DAA-04"),
    ("difference between bfs and dijkstra shortest path", "DAA-05"),
    ("why segment campus network with vlans", "CN-02"),
    ("vlsm subnetting and cidr mask", "CN-03"),
    ("tcp three way handshake syn ack", "CN-05"),
    ("regression vs classification difference", "ML-02"),
    ("prevent data leakage in sklearn pipeline", "ML-03"),
    ("how does tf idf cosine similarity work", "AI-03"),
]


class HybridFAQRetriever:
    """Combines word n-gram TF-IDF, char_wb TF-IDF, and keyword overlap."""

    def __init__(self, entries: List[FAQEntry]) -> None:
        self.entries = entries
        corpus = [f"{e.question} {' '.join(e.keywords)}" for e in entries]
        self.word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_matrix = self.word_vec.fit_transform(corpus)
        self.char_matrix = self.char_vec.fit_transform(corpus)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
    ) -> Dict[str, object]:
        """Rank FAQ entries against a user query and explain matched tokens."""
        clean_query = query.strip()
        if not clean_query:
            return {"matches": [], "query_tokens": [], "top_terms": []}

        q_word = self.word_vec.transform([clean_query])
        q_char = self.char_vec.transform([clean_query])

        word_scores = cosine_similarity(q_word, self.word_matrix).flatten()
        char_scores = cosine_similarity(q_char, self.char_matrix).flatten()

        q_tokens = set(self._tokenize(clean_query))
        kw_scores = np.zeros(len(self.entries), dtype=float)
        for idx, entry in enumerate(self.entries):
            doc_tokens = set(self._tokenize(entry.question)) | {k.lower() for k in entry.keywords}
            if q_tokens and doc_tokens:
                overlap = len(q_tokens & doc_tokens)
                kw_scores[idx] = overlap / max(1, min(len(q_tokens), 4))

        combined = 0.55 * word_scores + 0.30 * char_scores + 0.15 * np.clip(kw_scores, 0.0, 1.0)

        indices = list(range(len(self.entries)))
        if category and category != "All Categories":
            indices = [i for i in indices if self.entries[i].category == category]

        ranked = sorted(indices, key=lambda i: combined[i], reverse=True)[:top_k]

        feature_names = np.asarray(self.word_vec.get_feature_names_out())
        q_arr = q_word.toarray().ravel()
        top_q_idx = np.argsort(q_arr)[::-1]
        top_q_terms = [(str(feature_names[i]), round(float(q_arr[i]), 3)) for i in top_q_idx if q_arr[i] > 0][:6]

        matches = []
        for idx in ranked:
            entry = self.entries[idx]
            d_arr = self.word_matrix[idx].toarray().ravel()
            shared_weights = q_arr * d_arr
            shared_idx = np.argsort(shared_weights)[::-1]
            shared_terms = [str(feature_names[i]) for i in shared_idx if shared_weights[i] > 0][:5]
            matches.append(
                {
                    "entry": entry,
                    "score": round(float(combined[idx]), 4),
                    "word_score": round(float(word_scores[idx]), 4),
                    "char_score": round(float(char_scores[idx]), 4),
                    "keyword_score": round(float(kw_scores[idx]), 4),
                    "shared_terms": shared_terms,
                }
            )

        return {
            "matches": matches,
            "query_tokens": sorted(q_tokens),
            "top_terms": top_q_terms,
        }

    def evaluate_benchmark(self, threshold: float = 0.18) -> Dict[str, object]:
        """Measure retrieval quality on built-in test queries."""
        top1_hits = 0
        top3_hits = 0
        mrr_sum = 0.0
        rows = []

        for q_text, expected_id in EVAL_BENCHMARK_QUERIES:
            res = self.search(q_text, top_k=3)
            matches = res["matches"]
            ids = [m["entry"].id for m in matches]
            top_score = matches[0]["score"] if matches else 0.0
            rank = ids.index(expected_id) + 1 if expected_id in ids else None

            is_top1 = rank == 1 and top_score >= threshold
            is_top3 = rank is not None and top_score >= threshold
            if is_top1:
                top1_hits += 1
            if is_top3:
                top3_hits += 1
            if rank is not None:
                mrr_sum += 1.0 / rank

            rows.append(
                {
                    "Query": q_text,
                    "Expected ID": expected_id,
                    "Predicted ID": ids[0] if ids else "-",
                    "Top Score": top_score,
                    "Rank": rank if rank is not None else ">3",
                    "Top-1 Pass": "Yes" if is_top1 else "No",
                }
            )

        total = len(EVAL_BENCHMARK_QUERIES)
        return {
            "top1_accuracy": round(top1_hits / total, 3),
            "top3_hit_rate": round(top3_hits / total, 3),
            "mrr": round(mrr_sum / total, 3),
            "details": rows,
        }
