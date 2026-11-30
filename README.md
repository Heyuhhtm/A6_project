# A6 CSE Projects — Uttam Kumar Gupta

**Student:** Uttam Kumar Gupta  
**Enrollment:** 24TEC2CS173
**Programme:** B.Tech CSE, Semester V, Section B  
**Batch:** 2024–2028

This bundle contains four independent, moderate-complexity demonstration projects aligned with the four Coursera course certificates supplied for the A6 evaluation.

## Projects
1. **DAA:** Algorithm Visualizer — sorting and searching algorithms.
2. **CN:** Network Design and Simulation — topology, IPv4 subnet planning, routing and access policy simulation.
3. **ML:** Student Performance Prediction — regression and classification using a deterministic synthetic teaching dataset.
4. **AI:** Student Assistance System — local FAQ retrieval using TF-IDF and cosine similarity. It is a retrieval-based prototype, not a generative AI model.0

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

Each project runs independently from its own folder:

```bash
cd 01_DAA_Algorithm_Visualizer
streamlit run app.py
```

Replace the folder name for the other projects. Streamlit opens the application in a browser.

## Demonstration order
- Explain the problem and objectives.
- Show the architecture and key modules.
- Run the application with at least two inputs.
- Explain the algorithm/model/network concept.
- Show test cases and discuss limitations.

## Academic integrity and evidence
- The ML data is synthetic and generated for demonstration. It is not real university/student data.
- The CN application simulates routing and access decisions; it does not configure physical routers or the university network.
- The AI application retrieves answers from a local, editable FAQ knowledge base. It does not call an external LLM.
- No benchmark scores or deployment claims should be presented as real until you execute the projects and record your own results.
- Add screenshots from your own execution to the report and PPT.

## Student details
The cover pages and report metadata should use:
- Uttam Kumar Gupta
- 24TEC2CS
- B.Tech CSE, Semester V, Section B
- Batch 2024–2028
