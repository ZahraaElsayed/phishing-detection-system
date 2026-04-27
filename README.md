# Phishing URL Detection System

## Overview

This project detects phishing URLs using machine learning models (Random Forest \& XGBoost).
It combines **lexical, host-based, and content features** with **Explainable AI (SHAP \& LIME)** for transparency.
A **Gradio dashboard** is provided for interactive analysis.

---

## Project Structure

phishing-detection/
│
├── notebook.ipynb              # Original notebook (for reference)
│
├── src/
│   ├── data\_loader.py          # Dataset loading and leaky feature removal
│   ├── preprocessing.py        # Feature engineering and preprocessing
│   ├── model\_rf.py             # Random Forest training and evaluation
│   ├── model\_xgb.py            # XGBoost training and evaluation
│   ├── evaluation.py           # Unified evaluation metrics
│   ├── visualization.py        # Plotly charts and confusion matrices
│   ├── explainability.py       # SHAP and LIME explainability
│   └── feature\_extraction.py  # Real-time URL feature extraction
│
├── gui/
│   └── app.py                  # Gradio web dashboard
│
├── models/
│   ├── models.py               # Save and load model utilities
│   └── (saved .joblib files)   # Saved models after training
│
├── main.py                     # Main pipeline entry point
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/USERNAME/phishing-detection.git
cd phishing-detection
pip install -r requirements.txt
```

---

## Dataset

This project uses the **PhiUSIIL Phishing URL Dataset**.

Place the dataset file in the project root:

PhiUSIIL\_Phishing\_URL\_Dataset.csv

Or in one of these locations (auto-detected):

* `~/Downloads/PhiUSIIL\_Phishing\_URL\_Dataset.csv`
* `~/Desktop/PhiUSIIL\_Phishing\_URL\_Dataset.csv`

---

## Usage

Run the full pipeline:

```bash
python main.py
```

This will:

1. Load and preprocess the dataset
2. Train Random Forest and XGBoost models
3. Evaluate and compare models
4. Run Stratified 5-Fold Cross-Validation
5. Generate visualizations (ROC curves, confusion matrices, feature importance)
6. Run SHAP and LIME explainability
7. Save the best model to `models/`
8. Launch the Gradio dashboard

---

## Models

|Model|Description|
|-|-|
|Random Forest|Ensemble of decision trees with regularization|
|XGBoost|Gradient boosting with tuned hyperparameters|

**Best model** is selected based on F1-Score (tie-break: ROC-AUC).

---

## Features

|Group|Count|Examples|
|-|-|-|
|Lexical|18|URLLength, IsHTTPS, ObfuscationRatio|
|Host-based|3|IsDomainIP, TLDLegitimateProb, URLCharProb|
|Content|23|HasTitle, NoOfJS, HasPasswordField|
|Engineered|7|url\_entropy, has\_suspicious\_kw, path\_depth|
|**Total**|**51**||

---

## &nbsp;Explainability

* **SHAP** — Global and local feature importance using game theory
* **LIME** — Local linear approximation for individual predictions
* Both are displayed side-by-side in the Gradio dashboard

---

## Gradio Dashboard

After running `main.py`, a local web dashboard will launch automatically.

Enter any URL to get:

* &nbsp;Phishing / Safe prediction
* &nbsp;Risk level (Low / Medium / High)
* &nbsp;SHAP explanation
* &nbsp;LIME explanation

---

## Requirements

See `requirements.txt` for full list. Main dependencies:
pandas
numpy
scikit-learn
xgboost
shap
lime
gradio
plotly
requests
beautifulsoup4
joblib



---



\## Notes



\- The model relies on \*\*real-time web scraping\*\* for content features.

&nbsp; If a URL is unreachable, the model falls back to \*\*lexical features only\*\*.

\- SSL errors are handled gracefully and treated as suspicious signals.

\- Leaky features are removed before training to prevent data leakage.

