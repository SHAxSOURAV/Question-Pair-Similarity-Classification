# Question Pair Similarity Classification

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20Linear-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **lightweight (~7 MB)** production-structured NLP web application that detects whether two questions are semantically duplicate (trained on the Quora Question Pairs dataset).

---

## Model Benchmarks (Quora Test Split, ~80.8k Pairs)

From [`notebooks/train_model.ipynb`](notebooks/train_model.ipynb):

| Model | Accuracy | Precision (Dup) | Recall (Dup) | F1-Score (Dup) | Shipped in Git? |
|---|---:|---:|---:|---:|---|
| **Siamese LSTM (Learned Embeddings)** | **82.0%** | **76.0%** | **77.0%** | **76.0%** | No (heavy weights) |
| **Siamese LSTM (GloVe 300d)** | **76.0%** | 62.0% | **85.0%** | 72.0% | No (101 MB excluded) |
| **Logistic Regression (TF-IDF)** | **75.12%** | 72.31% | 52.90% | 61.10% | **Yes (0.8 MB)** |
| **Linear SVM (TF-IDF, balanced)** | **71.92%** | 59.80% | 73.12% | 65.79% | **Yes (0.8 MB)** |
| **Random Forest (TF-IDF)** | **67.39%** | — | — | — | No (24 MB excluded) |

> **Why lightweight?** Heavy artifacts (`Siamese_glove_model.h5`, `random_forest_model.pkl`, `X.npz`, `y.npy`, `train.csv`) were removed so cloning, testing, and Streamlit deployment take seconds with **no TensorFlow runtime required**.

---

## Features

- **Compare Two Questions:** Choose `Logistic Regression` or `Linear SVM`, adjust the duplicate threshold, and inspect **Duplicate Score**, **Jaccard word overlap**, and **shared keywords**.
- **Sample Presets:** One-click Duplicate / Not Duplicate examples in the sidebar.
- **Batch CSV Scoring:** Upload a CSV with `question1` & `question2`, view KPIs, and download scored predictions.
- **Model Benchmarks Tab:** Built-in comparison table plus saved ROC & confusion-matrix plots from `images/model_evaluation/`.
- **Zero NLTK runtime downloads:** Uses bundled `artifacts/english_stopwords.pkl` + regex tokenization.

---

## Project Structure

```text
Question-Pair-Similarity-Classification/
├── app.py                               # Streamlit web application
├── src/
│   ├── __init__.py
│   ├── preprocess.py                    # Text cleaning & lexical overlap helpers
│   └── predict.py                       # TF-IDF + LR/SVM loader & batch predictor
├── artifacts/
│   ├── tfidf_vectorizer.pkl             # Fitted TF-IDF vectorizer (1.8 MB)
│   ├── logistic_regression_model.pkl    # Logistic Regression classifier (0.8 MB)
│   ├── svm_model.pkl                    # Balanced LinearSVC classifier (0.8 MB)
│   └── english_stopwords.pkl            # Bundled stopword set
├── images/
│   ├── correlations/                    # Correlation & feature plots
│   ├── data_analysis/                   # EDA & wordcloud plots
│   └── model_evaluation/                # ROC curves & confusion matrices
├── notebooks/
│   └── train_model.ipynb                # Full 5-model training & comparison notebook
├── tests/
│   └── test_predict.py                  # Automated unit & live inference tests
├── requirements.txt                     # Lightweight runtime deps (no TensorFlow!)
├── requirements-dev.txt                 # Full training/DL/notebook deps
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/SHAxSOURAV/Question-Pair-Similarity-Classification.git
cd Question-Pair-Similarity-Classification

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## Run Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

To reproduce the deep-learning models in `notebooks/train_model.ipynb`, download `train.csv` (Quora Question Pairs) and `glove.6B.300d.txt` from [Kaggle](https://www.kaggle.com/datasets/thanakomsn/glove6b300dtxt) (gitignored).

---

## Security & Notes

- Renamed `requirements.py` → `requirements.txt` (fixed broken README install command).
- Removed `Image/.ipynb_checkpoints/`, leftover `.vscode/` files, and purged legacy malware commits from Git history.
- Fixed typo: `roc_curve_Siamese Globe.png` → `roc_curve_Siamese GloVe.png`.

## License

Released under the [MIT License](LICENSE).
