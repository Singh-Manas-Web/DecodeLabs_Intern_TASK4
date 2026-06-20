# 🧠 NLP & Sentiment Analysis Pipeline
### DecodeLabs Industrial Training Kit — Project 4 | Batch 2026

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![NLTK](https://img.shields.io/badge/NLTK-3.8.1-green)](https://nltk.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)](https://streamlit.io)

---

## 📌 Project Overview

This project implements a **production-grade NLP pipeline** that transforms raw, unstructured product/movie reviews into mathematical representations using **TF-IDF**, then classifies sentiment as **Positive** or **Negative** using trained **Multinomial Naive Bayes** and **Linear SVM** classifiers.

> _"Machine learning does not operate on raw text. It operates on mathematics. This pipeline is the strict assembly line that bridges the two."_  — DecodeLabs Project 4 Blueprint

---

## 🏗️ Architecture

```
Raw Text Input
     │
     ▼
┌─────────────────────────────────────────┐
│  STAGE 1: Character Normalization        │
│  • Remove HTML tags (<br>, <p>)          │
│  • Remove URLs                           │
│  • Strip special characters              │
│  • Lowercase                             │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  STAGE 2: NLTK Tokenization              │
│  • word_tokenize() from NLTK punkt       │
│  • Handles contractions + punctuation    │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  STAGE 3: Custom Stop-Word Removal       │
│  • NLTK default list - negation words   │
│  • Preserves: not, no, never, nor...    │  ← Key Engineering Rule
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  STAGE 4: POS-Guided Lemmatization       │
│  • Penn Treebank → WordNet POS mapping   │
│  • NLTK WordNetLemmatizer                │
│  • "went" + POS('v') → "go" ✅           │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  TF-IDF Vectorization                    │
│  • ngram_range=(1,2) — Unigrams+Bigrams  │
│  • max_features=10,000                   │
│  • SciPy CSR Sparse Matrix output        │
└─────────────────┬───────────────────────┘
                  │
         ┌────────┴────────┐
         ▼                 ▼
  Multinomial NB      Linear SVM
  (Probabilistic)    (Margin-based)
         │                 │
         └────────┬────────┘
                  ▼
         Positive / Negative
```

---

## 📂 Project Structure

```
nlp_sentiment_project/
│
├── notebooks/
│   └── sentiment_analysis.ipynb    # Main notebook (15 cells)
│
├── models/
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   ├── mnb_model.pkl               # Trained Multinomial NB
│   └── svm_model.pkl               # Trained Linear SVM
│
├── reports/
│   ├── eda_charts.png              # EDA visualizations
│   ├── cm_mnb.png                  # Confusion Matrix — NB
│   ├── cm_svm.png                  # Confusion Matrix — SVM
│   ├── model_comparison.png        # Side-by-side metric comparison
│   └── model_results.csv           # Tabular results
│
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone / Download the project
```bash
git clone <repo-url>
cd nlp_sentiment_project
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook
```bash
jupyter notebook notebooks/sentiment_analysis.ipynb
```
Run all cells in order. This will:
- Train both models
- Generate all charts in `/reports/`
- Save `.pkl` files in `/models/`

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 🧪 Key Engineering Decisions

| Decision | Detail |
|---|---|
| **Negation preservation** | Removed `not`, `no`, `never` from NLTK stop-word list using set-difference |
| **POS-guided lemmatization** | Maps Treebank tags → WordNet constants for accurate verb/adjective reduction |
| **Bigrams in TF-IDF** | `ngram_range=(1,2)` captures `"not good"`, `"not happy"` as single features |
| **`max_features=10000`** | Prevents dimensionality explosion (Curse of Dimensionality) |
| **CSR Sparse Matrix** | SciPy CSR format stores only non-zero values — saves gigabytes of RAM |
| **Laplace Smoothing** | `alpha=1.0` in NB prevents zero-probability crashes on unseen words |
| **Train-only fit** | `tfidf.fit_transform(X_train)` then `tfidf.transform(X_test)` — prevents data leakage |

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Multinomial Naive Bayes | — | — | — | — |
| Linear SVM | — | — | — | — |

*(Run notebook to fill in actual values)*

---

## 🔑 Skills Demonstrated

- ✅ Text Pre-Processing Pipeline (NLTK)
- ✅ Tokenization, Stop-Word Removal, POS-Aware Lemmatization
- ✅ TF-IDF Vectorization with N-grams
- ✅ Sparse Matrix Handling (SciPy CSR)
- ✅ Multinomial Naive Bayes + Linear SVM
- ✅ Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
- ✅ Model Serialization (Pickle)
- ✅ Production Inference Function
- ✅ Streamlit Web App Deployment
- ✅ Industry-standard code documentation

---

## 📞 Contact

**DecodeLabs** | decodelabs.tech@gmail.com | www.decodelabs.tech | Greater Lucknow, India
