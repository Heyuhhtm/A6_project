# A6 CSE Projects — Uttam Kumar Gupta

**Student:** Uttam Kumar Gupta  
**Enrollment:** 24TEC2CS173  
**Programme:** B.Tech CSE, Semester V, Section B  
**Batch:** 2024–2028  
**University:** Vivekananda Global University, Jaipur

This repository contains a unified 4-in-1 Streamlit portfolio (`app.py`) alongside four modular, independently runnable CSE applications aligned with Coursera course certificates for the A6 evaluation. Each project cleanly separates core engineering logic (`logic.py`) from its interactive UI (`ui.py`) and is verified by an automated `unittest` suite.

## Projects
1. **DAA (`01_DAA_Algorithm_Visualizer`):** Step-by-step visualizer for 6 sorting algorithms (including randomized/median-of-three Quick Sort) and 3 searching algorithms, empirical runtime/operation benchmarks, and BFS/DFS/Dijkstra graph pathfinding.
2. **CN (`02_CN_Network_Simulator`):** Hierarchical department LAN topology, IPv4 CIDR & binary netmask inspector, automated VLSM subnet allocator, customizable ordered firewall ACL engine with path highlighting, and TCP/DHCP/ARP protocol + link-delay simulators.
3. **ML (`03_ML_Student_Performance`):** Deterministic synthetic student dataset EDA, 5-model regression suite (`Linear`, `Ridge`, `Decision Tree`, `Random Forest`, `Gradient Boosting`), 5-model at-risk classification suite with ROC & Precision-Recall curves, interactive what-if simulator, and batch CSV scoring.
4. **AI (`04_AI_Student_Assistant`):** Conversational multi-turn assistant powered by hybrid Word TF-IDF + Character N-Gram TF-IDF + Keyword Overlap retrieval across 29+ categorized FAQs, explainable candidate scoring, live NLP inspector & IR benchmark (`Top-1`, `Top-3`, `MRR`), and in-session Knowledge Base manager.

## Setup
Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Unified 4-in-1 Portfolio Hub
```bash
streamlit run app.py
```

### Or Run Any Project Standalone
```bash
cd 01_DAA_Algorithm_Visualizer
streamlit run app.py
```
Replace the folder name for projects `02`–`04`.

### Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```

## Demonstration order
- Explain the problem and objectives.
- Show the modular architecture (`logic.py`, `ui.py`, `app.py`, and `tests/`).
- Run each application with multiple inputs/configurations.
- Explain the algorithm/network/ML/NLP concepts and evaluation metrics.
- Discuss test cases and known limitations.

## Academic integrity and evidence
- The ML data is synthetic and generated with a documented formula + noise for demonstration. It is not real university/student data.
- The CN application models logical VLANs, VLSM, and ACL rules; it does not configure physical switches or represent the university's live network.
- The AI application retrieves answers from a curated local FAQ knowledge base with a similarity threshold fallback. It does not call an external LLM.
- Add screenshots from your own execution to the report and PPT.
