# A6 CSE Projects — Integrated 4-in-1 Portfolio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-9%20passing-2ea44f)

**Student:** Uttam Kumar Gupta  
**Enrollment No.:** `24TEC2CS173`  
**Programme:** B.Tech Computer Science & Engineering (Semester V, Section B)  
**Batch:** 2024–2028  
**University:** Vivekananda Global University, Jaipur  
**Repository:** [github.com/Heyuhhtm/A6_project](https://github.com/Heyuhhtm/A6_project)

---

## Overview

This repository presents four modular, interactive Computer Science & Engineering applications aligned with Coursera certifications for the **A6 Project Evaluation**, unified behind a single multi-page Streamlit portfolio hub ([`app.py`](app.py)) while remaining independently runnable from each project directory.

Every module follows a strict **separation of concerns**:
- **`logic.py`** — Pure Python algorithms, networking math, ML pipelines, and NLP retrieval logic (zero UI dependencies).
- **`ui.py`** — Streamlit presentation layer importing from `logic.py` (works seamlessly whether invoked standalone or dynamically mounted by the root hub).
- **`app.py`** — Standalone Streamlit entrypoint (`set_page_config` + `render_app()`).
- **`tests/test_suite.py`** — Automated `unittest` suite validating core correctness across all four projects.

---

## Course Alignment & Module Summary

| # | Module | Coursera Course Alignment | Core Capabilities | Docs |
|---|---|---|---|---|
| 01 | **DAA Algorithm Visualizer** | Stanford Online — *Divide and Conquer, Sorting and Searching, and Randomized Algorithms* | 6 sorting algorithms (4 Quick Sort pivot modes), 3 searching algorithms, step scrubber, empirical benchmark, BFS/DFS/Dijkstra graph lab | [Project 1 README](01_DAA_Algorithm_Visualizer/README.md) |
| 02 | **Department Network Simulator** | Google — *The Bits and Bytes of Computer Networking* | 5-VLAN hierarchical campus topology, IPv4 CIDR inspector, largest-first VLSM allocator, editable 14-rule firewall ACL tracer, TCP/DHCP/ARP + delay lab | [Project 2 README](02_CN_Network_Simulator/README.md) |
| 03 | **ML Student Performance Workbench** | DeepLearning.AI & Stanford Online — *Supervised Machine Learning: Regression and Classification* | Configurable synthetic EDA, 5-model regression suite (`MAE`, `RMSE`, `R²`, `5-Fold CV`), 5-model classification suite (`ROC-AUC`, `PR`, thresholded confusion matrix), what-if & CSV batch scoring | [Project 3 README](03_ML_Student_Performance/README.md) |
| 04 | **AI Student Assistance System** | DeepLearning.AI — *AI For Everyone* | Multi-turn conversational QA using hybrid Word TF-IDF + Char N-Gram TF-IDF + Keyword Overlap across 29 FAQs (6 categories), explainable scoring, 12-query IR benchmark, live KB manager | [Project 4 README](04_AI_Student_Assistant/README.md) |

---

## Project Details

### 1. DAA Algorithm Visualizer & Performance Analyzer (`01_DAA_Algorithm_Visualizer`)
- **Sorting (6 algorithms):** Merge Sort, Quick Sort (`Last Element`, `First Element`, `Median-of-Three`, `Random` pivots), Heap Sort, Insertion Sort, Selection Sort, and Bubble Sort.
- **Searching (3 algorithms):** Linear Search, Binary Search, and Jump Search.
- **Analysis & Graphs:** Color-coded step-by-step bar visualization with live comparison/write counters, empirical runtime & operation plots across `Random`, `Nearly Sorted`, `Reverse Sorted (Worst Case)`, and `Many Duplicates` inputs, plus BFS, DFS, and Dijkstra shortest-path traversal on sample graphs.

### 2. Department Network Design & Simulation (`02_CN_Network_Simulator`)
- **Topology & VLANs:** Hierarchical Internet → Firewall → Core Switch → Access/Wireless design across 5 VLANs (`Faculty` VLAN 10, `Computer Lab` VLAN 20, `Administration` VLAN 30, `Student Wi-Fi` VLAN 40, `Network Management` VLAN 99).
- **Addressing & Subnetting:** IPv4 CIDR inspector (network, broadcast, wildcard, binary netmask, usable host range, RFC 1918 check) and largest-first non-overlapping VLSM allocator with host utilization tracking.
- **Policy & Protocols:** Stateful packet simulator with an editable 14-rule priority ACL table (ending in `ACL-999` implicit deny-all) and topology path highlighting, plus TCP 3-Way Handshake, DHCP DORA, ARP Resolution walkthroughs, and transmission/propagation RTT modeling.

### 3. Student Performance Prediction Workbench (`03_ML_Student_Performance`)
- **Synthetic Data & EDA:** Deterministic generator producing 5 features (`attendance`, `assignment_rate`, `practice_average`, `study_hours`, `quiz_average`) alongside `final_score` and `at_risk`, with summary stats, correlation heatmap, class-split histogram, and CSV download.
- **Pipelines (`SimpleImputer` + `StandardScaler`):**
  - **Regression (5 models):** Linear Regression, Ridge, Decision Tree, Random Forest, and Gradient Boosting (`MAE`, `RMSE`, `Test R²`, `5-Fold CV R²`, residual & feature-importance plots).
  - **Classification (5 models):** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and calibrated RBF SVC (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, overlaid ROC/PR curves, tunable threshold confusion matrix).
- **Inference:** Real-time interactive what-if simulator across all 10 trained models plus template-validated batch CSV scoring.

### 4. AI-Powered Student Assistance System (`04_AI_Student_Assistant`)
- **Hybrid Retrieval Formula:** Combines `0.55 × Word TF-IDF (1,2)` + `0.30 × Char_wb TF-IDF (3,5)` + `0.15 × Keyword/Token Overlap`, gated by a configurable similarity threshold (default `0.18`) to trigger safe fallback replies on out-of-scope queries.
- **Knowledge Base & Evaluation:** Ships with 29 structured FAQs across 6 academic/project categories (`A6 Project & Viva`, `DAA & Algorithms`, `Computer Networks`, `Machine Learning`, `Artificial Intelligence`, `Engineering & Git`), a live TF-IDF token/weight inspector, a 12-query IR evaluation benchmark (`Top-1 Accuracy`, `Top-3 Hit Rate`, `MRR`), JSON export, and in-session FAQ creation with instant index rebuilding.

---

## Repository Structure

```text
A6_Four_CSE_Projects/
├── app.py                              # Unified 4-in-1 Streamlit portfolio hub
├── requirements.txt                    # Shared Python dependencies
├── README.md                           # Main portfolio documentation
├── STUDENT_DETAILS.txt                 # Student & project metadata
├── 01_DAA_Algorithm_Visualizer/
│   ├── __init__.py
│   ├── app.py                          # Standalone Streamlit entrypoint
│   ├── logic.py                        # Sorting, searching, benchmarking, and graph algorithms
│   ├── ui.py                           # DAA visualization tabs
│   └── README.md
├── 02_CN_Network_Simulator/
│   ├── __init__.py
│   ├── app.py                          # Standalone Streamlit entrypoint
│   ├── logic.py                        # CIDR, VLSM, ACL policy engine, protocol & delay models
│   ├── ui.py                           # Network simulation tabs
│   └── README.md
├── 03_ML_Student_Performance/
│   ├── __init__.py
│   ├── app.py                          # Standalone Streamlit entrypoint
│   ├── logic.py                        # Synthetic dataset generator, 10 ML pipelines, batch scorer
│   ├── ui.py                           # EDA, model comparison, and prediction tabs
│   └── README.md
├── 04_AI_Student_Assistant/
│   ├── __init__.py
│   ├── app.py                          # Standalone Streamlit entrypoint
│   ├── logic.py                        # 29-entry KB, HybridFAQRetriever, 12-query IR benchmark
│   ├── ui.py                           # Chat assistant, retrieval inspector, KB manager tabs
│   └── README.md
└── tests/
    └── test_suite.py                   # 9 automated unit tests covering Projects 01–04
```

---

## Tech Stack

Defined in [`requirements.txt`](requirements.txt):
- **UI Framework:** `streamlit>=1.38`
- **Data & Numerics:** `pandas>=2.0`, `numpy>=1.24`
- **Machine Learning & NLP:** `scikit-learn>=1.3`
- **Visualization & Graphs:** `matplotlib>=3.7`, `networkx>=3.1`

---

## Setup & Usage

Requires **Python 3.10 or newer**.

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell / CMD):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Unified 4-in-1 Portfolio Hub
```bash
streamlit run app.py
```
Use the sidebar **Select Module** radio menu to switch between the Portfolio Overview and Projects `01`–`04`.

### 3. Or Run Any Project Standalone
```bash
cd 04_AI_Student_Assistant
streamlit run app.py
```
Replace `04_AI_Student_Assistant` with `01_DAA_Algorithm_Visualizer`, `02_CN_Network_Simulator`, or `03_ML_Student_Performance` to run any other module individually.

### 4. Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```
Validates all 9 test cases in [`tests/test_suite.py`](tests/test_suite.py):
- `TestDAAProject` (4 tests): sorting correctness across 5 test arrays and all 6 sorters, all 4 Quick Sort pivot strategies, searching algorithms, and BFS/Dijkstra graph routing.
- `TestCNProject` (3 tests): CIDR calculations, non-overlapping VLSM allocation, and all 5 ACL security test cases (`CN-01`–`CN-05`).
- `TestMLProject` (1 test): synthetic data schema, 5-model regression & 5-model classification training/thresholds, and batch CSV scoring.
- `TestAIProject` (1 test): hybrid FAQ retrieval accuracy (`ML-02`), out-of-scope threshold fallback (`< 0.18`), and benchmark `Top-1 Accuracy >= 0.85`.

---

## Viva & Demonstration Walkthrough

1. **Problem & Objectives:** Introduce each project's domain problem and Coursera alignment.
2. **Modular Architecture:** Show how [`app.py`](app.py) isolates and mounts `logic.py` and `ui.py` from each subproject without code duplication, backed by [`tests/test_suite.py`](tests/test_suite.py).
3. **Live Walkthroughs:**
   - *DAA:* Compare `Last Element` vs `Median-of-Three` Quick Sort on `Reverse Sorted (Worst Case)` and inspect Dijkstra vs BFS paths.
   - *CN:* Allocate VLSM subnets from `192.168.0.0/22` and contrast `Student Wi-Fi → Internet` (allowed) vs `Student Wi-Fi → Network Management` (blocked).
   - *ML:* Explain pipeline leakage prevention (`SimpleImputer` + `StandardScaler` inside `make_pipeline`), ROC vs PR tradeoffs, and adjust the classification threshold.
   - *AI:* Test an in-domain query (inspect TF-IDF weights and candidate scores), trigger a fallback with an out-of-scope query, and add a custom FAQ entry live.
4. **Limitations & Evaluation:** Discuss runtime/interpreter variance in DAA, logical-only modeling in CN, synthetic data boundaries in ML, and non-generative retrieval bounds in AI.

---

## Academic Integrity & Scope Notice

- **ML Dataset:** Generated deterministically via a documented weighted formula + Gaussian noise for pedagogical demonstration; it does not contain real student or university records.
- **CN Simulation:** Models logical VLAN segmentation, VLSM addressing, and ordered ACL rules only; it does not configure physical hardware or represent VGU's live campus network.
- **AI Assistant:** Retrieves verified answers strictly from a curated local FAQ knowledge base with an explicit similarity threshold fallback; it does not call external LLMs or access institutional databases.
- **Execution Evidence:** Include screenshots from your own local execution when preparing the final A6 report and presentation.
