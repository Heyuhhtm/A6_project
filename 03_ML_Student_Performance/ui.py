"""Streamlit UI for Project 3: Student Performance Prediction Using Supervised ML."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from .logic import (
        FEATURE_COLUMNS,
        extract_feature_importance,
        generate_synthetic_students,
        score_batch_dataframe,
        train_classification_suite,
        train_regression_suite,
    )
except ImportError:
    from logic import (
        FEATURE_COLUMNS,
        extract_feature_importance,
        generate_synthetic_students,
        score_batch_dataframe,
        train_classification_suite,
        train_regression_suite,
    )


@st.cache_data
def _cached_dataset(n: int, seed: int, noise_std: float, risk_cutoff: float) -> pd.DataFrame:
    return generate_synthetic_students(n=n, seed=seed, noise_std=noise_std, risk_cutoff=risk_cutoff)


@st.cache_resource
def _cached_models(n: int, seed: int, noise_std: float, risk_cutoff: float, test_size: float, ridge_alpha: float, clf_thresh: float):
    df = generate_synthetic_students(n=n, seed=seed, noise_std=noise_std, risk_cutoff=risk_cutoff)
    reg = train_regression_suite(df, test_size=test_size, random_state=seed, ridge_alpha=ridge_alpha)
    clf = train_classification_suite(df, test_size=test_size, random_state=seed, decision_threshold=clf_thresh)
    return reg, clf


def render_app() -> None:
    """Render the full Supervised ML Workbench UI."""
    st.title("🤖 Student Performance Prediction Workbench")
    st.caption("A6 Project 3 | Supervised Machine Learning | Uttam Kumar Gupta | 24TEC2CS173")
    st.warning(
        "Educational demonstration only: all records are synthetically generated with a controlled formula + noise. "
        "Do not use this prototype for grading, academic advising, or disciplinary decisions."
    )

    with st.expander("⚙️ Dataset & Experiment Hyperparameters", expanded=False):
        c1, c2, c3, c4, c5 = st.columns(5)
        n_rows = c1.slider("Synthetic Samples", 200, 1500, 600, 50, key="ml_n")
        noise_std = c2.slider("Noise σ", 1.0, 15.0, 6.0, 0.5, key="ml_noise")
        risk_cutoff = c3.slider("At-Risk Score Cutoff", 40.0, 70.0, 55.0, 1.0, key="ml_cutoff")
        test_size = c4.slider("Test Split", 0.15, 0.35, 0.20, 0.05, key="ml_split")
        ridge_alpha = c5.select_slider("Ridge α", options=[0.1, 1.0, 5.0, 10.0], value=1.0, key="ml_alpha")
        clf_thresh = st.slider("Classification Decision Threshold", 0.10, 0.90, 0.50, 0.05, key="ml_thresh")

    df = _cached_dataset(n_rows, 42, noise_std, risk_cutoff)
    reg_res, clf_res = _cached_models(n_rows, 42, noise_std, risk_cutoff, test_size, ridge_alpha, clf_thresh)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Dataset & EDA",
            "📈 Regression Models",
            "🎯 Classification & ROC/PR",
            "🧪 What-If & Batch Scoring",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab1:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Synthetic Records", len(df))
        m2.metric("Mean Final Score", f"{df['final_score'].mean():.1f}")
        m3.metric("At-Risk Prevalence", f"{df['at_risk'].mean() * 100:.1f}%")
        m4.metric("Features", len(FEATURE_COLUMNS))

        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Sample Records & Summary Statistics")
            st.dataframe(df.head(12), use_container_width=True, hide_index=True)
            st.dataframe(df.describe().round(2), use_container_width=True)
            st.download_button(
                "Download Synthetic Dataset (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                file_name="synthetic_student_performance.csv",
                mime="text/csv",
                key="ml_dl_csv",
            )
        with right:
            st.subheader("Correlation Matrix")
            corr = df.corr(numeric_only=True)
            fig_corr, ax_corr = plt.subplots(figsize=(5.6, 4.6))
            im = ax_corr.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
            ax_corr.set_xticks(range(len(corr.columns)))
            ax_corr.set_yticks(range(len(corr.columns)))
            ax_corr.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8)
            ax_corr.set_yticklabels(corr.columns, fontsize=8)
            for i in range(len(corr.columns)):
                for j in range(len(corr.columns)):
                    ax_corr.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
            fig_corr.colorbar(im, ax=ax_corr, fraction=0.046)
            fig_corr.tight_layout()
            st.pyplot(fig_corr)
            plt.close(fig_corr)

        st.subheader("Score Distribution by At-Risk Class")
        fig_hist, ax_hist = plt.subplots(figsize=(9, 3))
        ax_hist.hist(df[df["at_risk"] == 0]["final_score"], bins=20, alpha=0.65, label="Not At-Risk (0)", color="#0ea5e9")
        ax_hist.hist(df[df["at_risk"] == 1]["final_score"], bins=20, alpha=0.65, label="At-Risk (1)", color="#f43f5e")
        ax_hist.axvline(risk_cutoff, color="#1e293b", linestyle="--", label=f"Cutoff ({risk_cutoff})")
        ax_hist.set_xlabel("Synthetic Final Score")
        ax_hist.set_ylabel("Count")
        ax_hist.legend()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    # ------------------------------------------------------------------ TAB 2
    with tab2:
        st.subheader("Regression Benchmark (Held-Out Test Set + 5-Fold CV)")
        st.dataframe(reg_res["metrics_df"], hide_index=True, use_container_width=True)

        selected_reg = st.selectbox("Inspect Regression Model", list(reg_res["models"].keys()), key="ml_reg_select")
        preds = reg_res["predictions"][selected_reg]
        y_test = reg_res["y_test"]
        residuals = y_test - preds

        c_p1, c_p2, c_p3 = st.columns(3)
        with c_p1:
            fig_avp, ax_avp = plt.subplots(figsize=(4.5, 4))
            ax_avp.scatter(y_test, preds, alpha=0.55, color="#2563eb", edgecolor="none")
            ax_avp.plot([0, 100], [0, 100], linestyle="--", color="#ef4444")
            ax_avp.set_title(f"Actual vs Predicted ({selected_reg})", fontsize=10)
            ax_avp.set_xlabel("Actual Score")
            ax_avp.set_ylabel("Predicted Score")
            st.pyplot(fig_avp)
            plt.close(fig_avp)

        with c_p2:
            fig_res, ax_res = plt.subplots(figsize=(4.5, 4))
            ax_res.hist(residuals, bins=20, color="#14b8a6", edgecolor="#0f172a", alpha=0.8)
            ax_res.axvline(0, color="#ef4444", linestyle="--")
            ax_res.set_title("Test Residual Distribution", fontsize=10)
            ax_res.set_xlabel("Actual - Predicted")
            ax_res.set_ylabel("Frequency")
            st.pyplot(fig_res)
            plt.close(fig_res)

        with c_p3:
            imp_df = extract_feature_importance(reg_res["models"][selected_reg])
            fig_imp, ax_imp = plt.subplots(figsize=(4.5, 4))
            ax_imp.barh(imp_df["Feature"][::-1], imp_df["Relative Importance (%)"][::-1], color="#f59e0b")
            ax_imp.set_title("Relative Feature Importance (%)", fontsize=10)
            ax_imp.set_xlabel("Importance (%)")
            fig_imp.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

    # ------------------------------------------------------------------ TAB 3
    with tab3:
        st.subheader("At-Risk Classification Benchmark")
        st.dataframe(clf_res["metrics_df"], hide_index=True, use_container_width=True)

        selected_clf = st.selectbox("Inspect Classifier", list(clf_res["models"].keys()), key="ml_clf_select")
        cm = clf_res["conf_matrices"][selected_clf]

        cl1, cl2, cl3 = st.columns(3)
        with cl1:
            fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.8))
            ax_cm.imshow(cm, cmap="Blues")
            ax_cm.set_xticks([0, 1])
            ax_cm.set_yticks([0, 1])
            ax_cm.set_xticklabels(["Pred Safe", "Pred Risk"])
            ax_cm.set_yticklabels(["Actual Safe", "Actual Risk"])
            for i in range(2):
                for j in range(2):
                    ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13, fontweight="bold")
            ax_cm.set_title(f"Confusion Matrix (t={clf_thresh:.2f})", fontsize=10)
            fig_cm.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with cl2:
            fig_roc, ax_roc = plt.subplots(figsize=(4.5, 3.8))
            for name, (fpr, tpr, auc_val) in clf_res["roc_curves"].items():
                ax_roc.plot(fpr, tpr, label=f"{name} ({auc_val:.2f})")
            ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax_roc.set_title("ROC Curves (All Models)", fontsize=10)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(fontsize=7.5)
            fig_roc.tight_layout()
            st.pyplot(fig_roc)
            plt.close(fig_roc)

        with cl3:
            fig_pr, ax_pr = plt.subplots(figsize=(4.5, 3.8))
            for name, (rec_c, prec_c) in clf_res["pr_curves"].items():
                ax_pr.plot(rec_c, prec_c, label=name)
            ax_pr.set_title("Precision-Recall Curves", fontsize=10)
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.legend(fontsize=7.5)
            fig_pr.tight_layout()
            st.pyplot(fig_pr)
            plt.close(fig_pr)

    # ------------------------------------------------------------------ TAB 4
    with tab4:
        st.subheader("Interactive What-If Simulator")
        s1, s2, s3, s4, s5 = st.columns(5)
        att = s1.slider("Attendance (%)", 0, 100, 82, key="ml_in_att")
        ass = s2.slider("Assignments (%)", 0, 100, 76, key="ml_in_ass")
        prac = s3.slider("Practice Avg (%)", 0, 100, 72, key="ml_in_prac")
        hrs = s4.slider("Study Hrs/Wk", 1, 30, 14, key="ml_in_hrs")
        quiz = s5.slider("Quiz Avg (%)", 0, 100, 74, key="ml_in_quiz")

        sample = pd.DataFrame([[att, ass, prac, hrs, quiz]], columns=FEATURE_COLUMNS)
        pred_rows = []
        for name, pipe in reg_res["models"].items():
            pred_rows.append({"Regression Model": name, "Predicted Score (/100)": round(float(pipe.predict(sample)[0]), 2)})

        clf_rows = []
        for name, pipe in clf_res["models"].items():
            prob = float(pipe.predict_proba(sample)[0][1])
            clf_rows.append(
                {
                    "Classifier": name,
                    "At-Risk Probability (%)": round(prob * 100, 1),
                    "Label": "At-Risk" if prob >= clf_thresh else "On Track",
                }
            )

        out_l, out_r = st.columns(2)
        with out_l:
            st.dataframe(pd.DataFrame(pred_rows), hide_index=True, use_container_width=True)
        with out_r:
            st.dataframe(pd.DataFrame(clf_rows), hide_index=True, use_container_width=True)

        st.divider()
        st.subheader("Batch CSV Scoring (Synthetic Template)")
        template_df = df[FEATURE_COLUMNS].head(8)
        st.download_button(
            "Download Sample Input CSV Template",
            template_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_prediction_template.csv",
            mime="text/csv",
            key="ml_batch_tpl",
        )
        uploaded = st.file_uploader("Upload CSV with student feature columns", type=["csv"], key="ml_batch_up")
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            best_reg_name = str(reg_res["metrics_df"].iloc[0]["Model"])
            best_clf_name = str(clf_res["metrics_df"].iloc[0]["Model"])
            scored, err_msg = score_batch_dataframe(
                up_df,
                reg_res["models"][best_reg_name],
                clf_res["models"][best_clf_name],
                threshold=clf_thresh,
            )
            if err_msg:
                st.error(err_msg)
            else:
                st.success(f"Scored {len(scored)} rows using `{best_reg_name}` and `{best_clf_name}`.")
                st.dataframe(scored, use_container_width=True)
                st.download_button(
                    "Download Scored Predictions (CSV)",
                    scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_synthetic_predictions.csv",
                    mime="text/csv",
                    key="ml_batch_dl",
                )
