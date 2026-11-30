"""Streamlit UI for Project 4: AI-Powered Student Assistance System."""

from __future__ import annotations

import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    from .logic import DEFAULT_FAQ, FAQEntry, HybridFAQRetriever
except ImportError:
    from logic import DEFAULT_FAQ, FAQEntry, HybridFAQRetriever


def _confidence_label(score: float, threshold: float) -> str:
    if score >= max(0.45, threshold + 0.22):
        return "High Confidence"
    if score >= threshold:
        return "Medium Confidence"
    return "Low / Below Threshold"


def render_app() -> None:
    """Render the full AI Student Assistant & Retrieval Lab UI."""
    st.title("💬 AI-Powered Student Assistance System")
    st.caption("A6 Project 4 | AI For Everyone | Uttam Kumar Gupta | 24TEC2CS173")
    st.info(
        "Prototype type: hybrid local knowledge-base retrieval (Word TF-IDF + Character N-Gram TF-IDF + Keyword Overlap). "
        "It does not call an external generative LLM or connect to university student records."
    )

    if "ai_faq_entries" not in st.session_state:
        st.session_state["ai_faq_entries"] = [
            FAQEntry(e.id, e.category, e.question, e.answer, list(e.keywords), list(e.follow_ups))
            for e in DEFAULT_FAQ
        ]
    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your local A6 Academic & CSE Assistant. Ask me about the A6 project, "
                    "DAA algorithms, Computer Networks (VLANs, VLSM, TCP), Supervised ML, or AI/NLP retrieval."
                ),
                "meta": None,
            }
        ]

    entries = st.session_state["ai_faq_entries"]
    retriever = HybridFAQRetriever(entries)
    categories = ["All Categories"] + sorted({e.category for e in entries})

    with st.sidebar:
        st.header("Retrieval Controls")
        selected_cat = st.selectbox("Filter by Category", categories, key="ai_cat_filter")
        threshold = st.slider("Minimum Similarity Threshold", 0.05, 0.70, 0.18, 0.01, key="ai_threshold")
        if st.button("Clear Chat History", use_container_width=True, key="ai_clear_chat"):
            st.session_state["ai_chat_history"] = st.session_state["ai_chat_history"][:1]
            st.rerun()

    tab1, tab2, tab3 = st.tabs(
        [
            "💬 Conversational Assistant",
            "🔬 Retrieval Inspector & Metrics",
            "📚 Knowledge Base Manager",
        ]
    )

    def _submit_query(user_query: str) -> None:
        st.session_state["ai_chat_history"].append({"role": "user", "content": user_query, "meta": None})
        result = retriever.search(user_query, top_k=3, category=selected_cat)
        matches = result["matches"]
        if matches and matches[0]["score"] >= threshold:
            top = matches[0]
            entry = top["entry"]
            st.session_state["ai_chat_history"].append(
                {
                    "role": "assistant",
                    "content": entry.answer,
                    "meta": {
                        "matched_id": entry.id,
                        "matched_question": entry.question,
                        "category": entry.category,
                        "score": top["score"],
                        "confidence": _confidence_label(top["score"], threshold),
                        "shared_terms": top["shared_terms"],
                        "candidates": matches,
                        "follow_ups": entry.follow_ups,
                    },
                }
            )
        else:
            top_score = matches[0]["score"] if matches else 0.0
            st.session_state["ai_chat_history"].append(
                {
                    "role": "assistant",
                    "content": (
                        f"I could not find an approved knowledge-base entry meeting your similarity threshold "
                        f"({threshold:.2f}; best score was {top_score:.3f}). Please rephrase your question, "
                        f"choose 'All Categories', or consult your faculty for authoritative guidance."
                    ),
                    "meta": {
                        "matched_id": None,
                        "score": top_score,
                        "confidence": "Fallback Triggered",
                        "candidates": matches,
                        "follow_ups": ["What is the objective of the A6 project?", "What is DAA?"],
                    },
                }
            )

    # ------------------------------------------------------------------ TAB 1
    with tab1:
        st.caption("Quick starter prompts:")
        q_cols = st.columns(4)
        quick_prompts = [
            "What is the objective of the A6 project?",
            "Difference between Merge Sort and Quick Sort?",
            "How do VLANs and ACLs work?",
            "What is regression vs classification?",
        ]
        for idx, qp in enumerate(quick_prompts):
            if q_cols[idx].button(qp, key=f"ai_qp_{idx}", use_container_width=True):
                _submit_query(qp)
                st.rerun()

        for msg_idx, msg in enumerate(st.session_state["ai_chat_history"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                meta = msg.get("meta")
                if meta:
                    if meta.get("matched_id"):
                        st.caption(
                            f"**Source:** `{meta['matched_id']}` ({meta['category']}) · "
                            f"**Score:** `{meta['score']:.3f}` · **Status:** {meta['confidence']}"
                        )
                    else:
                        st.caption(f"**Status:** {meta['confidence']} (best candidate score: `{meta['score']:.3f}`)")

                    with st.expander("Why this answer? (Top-3 Retrieval Candidates & Term Overlap)"):
                        cand_rows = [
                            {
                                "ID": m["entry"].id,
                                "Question": m["entry"].question,
                                "Hybrid Score": m["score"],
                                "Word TF-IDF": m["word_score"],
                                "Char N-Gram": m["char_score"],
                                "Shared Terms": ", ".join(m["shared_terms"]) or "-",
                            }
                            for m in meta.get("candidates", [])
                        ]
                        st.dataframe(pd.DataFrame(cand_rows), hide_index=True, use_container_width=True)

                    fups = meta.get("follow_ups") or []
                    if fups and msg_idx == len(st.session_state["ai_chat_history"]) - 1:
                        st.caption("Suggested follow-ups:")
                        f_cols = st.columns(len(fups))
                        for f_i, fq in enumerate(fups):
                            if f_cols[f_i].button(fq, key=f"ai_fup_{msg_idx}_{f_i}"):
                                _submit_query(fq)
                                st.rerun()

        user_prompt = st.chat_input("Ask an academic or A6 project question...")
        if user_prompt:
            _submit_query(user_prompt)
            st.rerun()

    # ------------------------------------------------------------------ TAB 2
    with tab2:
        st.subheader("Live TF-IDF & Similarity Inspector")
        probe = st.text_input(
            "Test any query to inspect tokenization and top-5 ranking",
            "How does tf-idf cosine similarity avoid hallucination?",
            key="ai_probe_input",
        )
        if probe.strip():
            insp = retriever.search(probe, top_k=5, category=selected_cat)
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.write("**Extracted Query Tokens:**", insp["query_tokens"])
                if insp["top_terms"]:
                    st.write("**Top TF-IDF Weighted Query Terms:**")
                    st.dataframe(
                        pd.DataFrame(insp["top_terms"], columns=["Term / Bigram", "TF-IDF Weight"]),
                        hide_index=True,
                        use_container_width=True,
                    )
            with c2:
                matches = insp["matches"]
                if matches:
                    labels = [f"{m['entry'].id}: {m['entry'].question[:34]}..." for m in matches][::-1]
                    scores = [m["score"] for m in matches][::-1]
                    fig, ax = plt.subplots(figsize=(6.5, 3.2))
                    bar_colors = ["#10b981" if s >= threshold else "#94a3b8" for s in scores]
                    ax.barh(labels, scores, color=bar_colors)
                    ax.axvline(threshold, color="#ef4444", linestyle="--", label=f"Threshold ({threshold:.2f})")
                    ax.set_xlim(0, 1.0)
                    ax.set_xlabel("Hybrid Similarity Score")
                    ax.set_title("Top-5 Knowledge Base Candidates")
                    ax.legend()
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

        st.divider()
        st.subheader("Retrieval Benchmark Evaluation (12 Curated Test Queries)")
        eval_res = retriever.evaluate_benchmark(threshold=threshold)
        e1, e2, e3 = st.columns(3)
        e1.metric("Top-1 Accuracy", f"{eval_res['top1_accuracy'] * 100:.1f}%")
        e2.metric("Top-3 Hit Rate", f"{eval_res['top3_hit_rate'] * 100:.1f}%")
        e3.metric("Mean Reciprocal Rank (MRR)", f"{eval_res['mrr']:.3f}")
        st.dataframe(pd.DataFrame(eval_res["details"]), hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------ TAB 3
    with tab3:
        st.subheader(f"Knowledge Base ({len(entries)} Entries)")
        kb_df = pd.DataFrame(
            [
                {
                    "ID": e.id,
                    "Category": e.category,
                    "Question": e.question,
                    "Answer": e.answer,
                    "Keywords": ", ".join(e.keywords),
                }
                for e in entries
            ]
        )
        if selected_cat != "All Categories":
            kb_df = kb_df[kb_df["Category"] == selected_cat]
        st.dataframe(kb_df, hide_index=True, use_container_width=True)

        export_payload = [
            {
                "id": e.id,
                "category": e.category,
                "question": e.question,
                "answer": e.answer,
                "keywords": e.keywords,
                "follow_ups": e.follow_ups,
            }
            for e in entries
        ]
        st.download_button(
            "Export Knowledge Base (JSON)",
            json.dumps(export_payload, indent=2).encode("utf-8"),
            file_name="a6_student_assistant_kb.json",
            mime="application/json",
            key="ai_kb_export",
        )

        st.divider()
        st.subheader("Add Custom FAQ Entry (Live Re-Index)")
        with st.form("ai_add_faq_form", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            new_cat = fc1.text_input("Category", "Custom Department FAQ")
            new_kw = fc2.text_input("Keywords (comma-separated)", "attendance, exam, rule")
            new_q = st.text_input("Question")
            new_a = st.text_area("Verified Answer")
            submitted = st.form_submit_button("Add to Knowledge Base", type="primary")
            if submitted:
                if not new_q.strip() or not new_a.strip():
                    st.error("Both Question and Answer are required.")
                else:
                    new_id = f"CUSTOM-{len(entries) + 1:02d}"
                    kws = [k.strip() for k in new_kw.split(",") if k.strip()]
                    st.session_state["ai_faq_entries"].append(
                        FAQEntry(new_id, new_cat.strip() or "General", new_q.strip(), new_a.strip(), kws)
                    )
                    st.success(f"Added `{new_id}` and rebuilt TF-IDF index.")
                    st.rerun()
