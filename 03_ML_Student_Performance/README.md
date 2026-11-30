# Project 3 — Student Performance Prediction Using Supervised ML

**Course alignment:** DeepLearning.AI and Stanford Online / Coursera — *Supervised Machine Learning: Regression and Classification*.

## Problem
Demonstrate how supervised learning can estimate a continuous academic score (regression) and classify a predefined support category (classification).

## Dataset
The app generates 500 synthetic records using attendance, assignment completion and practice average. The final score is generated from a documented formula plus random noise. The at-risk label is defined as a synthetic score below 50. This is not real student data.

## Models
- Linear Regression predicts a continuous score.
- Logistic Regression predicts the probability of the synthetic at-risk class.
- Imputation and scaling are kept inside scikit-learn pipelines.
- Evaluation uses a held-out 20% test split.

## Metrics
- Regression: MAE, RMSE and R².
- Classification: accuracy, precision, recall and confusion matrix.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Demonstration
1. Show the generated dataset and explain its features.
2. Explain regression vs classification.
3. Show the test-set metrics and actual-vs-predicted plot.
4. Explain the confusion matrix.
5. Change the sample input sliders and inspect the model output.

## Limitation
Synthetic data is suitable for demonstrating a workflow, not for drawing conclusions about real students. Real deployment would require authorization, privacy protection, fairness assessment and human oversight.
