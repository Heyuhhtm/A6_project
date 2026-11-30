# Project 3 — Student Performance Prediction Using Supervised ML

**Course alignment:** DeepLearning.AI and Stanford Online / Coursera — *Supervised Machine Learning: Regression and Classification*.

## Features
- **Synthetic Dataset & EDA:** Configurable synthetic generator (`attendance`, `assignment_rate`, `practice_average`, `study_hours`, `quiz_average`), summary statistics, correlation heatmap, class-split histogram, and CSV export.
- **5-Model Regression Suite:** Linear, Ridge, Decision Tree, Random Forest, and Gradient Boosting pipelines evaluated via MAE, RMSE, Test $R^2$, 5-Fold CV $R^2$, residual plots, and feature importance.
- **5-Model Classification Suite:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and RBF SVC evaluated via Accuracy, Precision, Recall, F1, ROC-AUC, overlaid ROC & Precision-Recall curves, and tunable decision-threshold confusion matrix.
- **What-If & Batch Scoring:** Real-time multi-model predictions plus CSV template upload/scoring.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Limitation
Synthetic data is strictly for demonstrating ML workflows and model evaluation, not for assessing real students.
