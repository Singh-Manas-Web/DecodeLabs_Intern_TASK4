# PROJECT REPORT
## DecodeLabs Industrial Training Kit — Batch 2026
## Project 4: NLP & Sentiment Analysis

---

**Submitted by:** [Manas singh]  
**Date:** June 2026  
**Program:** Data Science — Industrial Training  
**Organization:** DecodeLabs (www.decodelabs.tech)

---

## 1. ABSTRACT

This report documents the design and implementation of a production-grade Natural Language Processing (NLP) pipeline for binary sentiment classification of product reviews. The system transforms raw, unstructured textual data into mathematical vector representations using Term Frequency-Inverse Document Frequency (TF-IDF), and trains two machine learning classifiers — Multinomial Naive Bayes and Linear Support Vector Machine — to predict whether a given review expresses positive or negative sentiment. The complete pipeline is exposed via a Streamlit web application and all trained artifacts are serialized using Python's pickle module for deployment.

---

## 2. PROBLEM STATEMENT

Approximately 80% of all enterprise data exists in unstructured, qualitative formats — including product reviews, support tickets, and email correspondence. This data is effectively invisible to traditional numerical analytics. The challenge is to bridge the gap between human language and mathematical computation by building a pipeline that:

1. Cleans and normalizes noisy text
2. Extracts linguistically meaningful tokens
3. Converts tokens into a numerical vector space
4. Trains a classifier to infer emotional polarity (Positive / Negative)

---

## 3. INTRODUCTION TO KEY CONCEPTS

### 3.1 Natural Language Processing (NLP)
NLP is the subfield of artificial intelligence concerned with enabling computers to understand, interpret, and generate human language. Unlike structured data, text is inherently ambiguous, context-dependent, and variably formatted.

### 3.2 Text Pre-Processing
Raw text must be sanitized before any machine learning algorithm can operate on it. Syntactic variance (capitalization, punctuation, verb tenses) is noise that inflates the feature space without adding information. Standardization reduces the number of unique features a model must learn.

### 3.3 TF-IDF (Term Frequency-Inverse Document Frequency)
TF-IDF is the industry-standard method for converting text into numerical vectors:

- **Term Frequency (TF):** How often does word `t` appear in document `d`?
- **Inverse Document Frequency (IDF):** How rare is word `t` across the entire corpus?
- **Result:** Common words like "the" receive low weight; sentiment-bearing words like "terrible" receive high weight.

**Formula:** `TF-IDF(t, d) = TF(t, d) × log(N / df(t))`

### 3.4 N-Grams
N-grams are contiguous sequences of N tokens. Bigrams (2-word sequences) are critical for capturing negated sentiment:
- Unigram tokenization of "not good" → `['not', 'good']` → model reads 'good' → predicts POSITIVE (incorrect)
- Bigram tokenization → `['not good']` → correct negative feature captured

### 3.5 The Curse of Dimensionality
A TF-IDF matrix of 10,000 reviews × 20,000 unique terms = 200,000,000 matrix cells. Over 99% of these cells are zeros. Storing this as a dense array rapidly exhausts RAM. Solution: SciPy CSR (Compressed Sparse Row) format stores only non-zero values, saving gigabytes of memory.

---

## 4. SYSTEM DESIGN & PIPELINE ARCHITECTURE

The pipeline consists of four sequential processing stages followed by vectorization and classification.

```
[Raw Text Input]
       ↓
[Stage 1: Character Normalization]
  • HTML tag removal (regex: <[^>]+>)
  • URL removal
  • Non-alphabetical character stripping
  • Lowercasing
       ↓
[Stage 2: NLTK Tokenization]
  • word_tokenize() — punkt tokenizer
  • Handles contractions properly
       ↓
[Stage 3: Custom Stop-Word Removal]
  • Base: NLTK English stop-words (179 words)
  • Modification: Exclude negation words (not, no, never, etc.)
  • Engineering Rule: set_difference operation preserves sentiment inverters
       ↓
[Stage 4: POS-Guided Lemmatization]
  • pos_tag() — Penn Treebank POS tagging
  • get_wordnet_pos() — maps Treebank → WordNet POS constants
  • WordNetLemmatizer.lemmatize(word, pos=wordnet_pos)
  • Example: "went" + POS('v') → "go"
       ↓
[TF-IDF Vectorization]
  • ngram_range=(1,2): Unigrams + Bigrams
  • max_features=10,000: Controls dimensionality
  • min_df=2: Excludes rare typos
  • sublinear_tf=True: log(1+TF) dampening
  • Output: SciPy CSR Sparse Matrix
       ↓
  ┌────────────────┐     ┌───────────────┐
  │ Multinomial NB │     │  Linear SVM   │
  │ P(y) × P(x|y) │     │ Max-margin    │
  │ Laplace α=1.0  │     │ C=1.0 penalty │
  └────────┬───────┘     └──────┬────────┘
           └─────────┬──────────┘
                     ↓
            [Positive / Negative]
```

---

## 5. THE STOP-WORD TRAP — ENGINEERING SOLUTION

A critical pitfall in NLP for sentiment analysis is the naive removal of negation words. NLTK's default English stop-word dictionary includes words like "not", "no", and "never" — which are precisely the words that invert sentiment.

**Demonstration:**

| Input | Filter Applied | Resulting Tokens | Prediction |
|---|---|---|---|
| "I am not happy" | Default NLTK | ["happy"] | POSITIVE ❌ |
| "I am not happy" | Custom (negation-aware) | ["not", "happy"] | NEGATIVE ✅ |

**Solution implemented:**
```python
NEGATION_WORDS = {'not', 'no', 'never', 'nor', 'neither', ...}
CUSTOM_STOPWORDS = set(stopwords.words('english')) - NEGATION_WORDS
```

---

## 6. POS-GUIDED LEMMATIZATION — ENGINEERING DETAIL

Lemmatization reduces words to their dictionary base form (lemma). Without providing a Part-of-Speech (POS) tag, the WordNetLemmatizer defaults to treating every word as a noun — producing incorrect reductions.

**Comparison:**

| Token | No POS (default noun) | With POS tag 'v' |
|---|---|---|
| went | went | go ✅ |
| running | running | run ✅ |
| studies | study ✅ | study ✅ |
| happily | happily | happily |

The Treebank-to-WordNet POS mapping function is the mandatory engineering bridge:

```python
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'): return wordnet.ADJ
    elif treebank_tag.startswith('V'): return wordnet.VERB
    elif treebank_tag.startswith('N'): return wordnet.NOUN
    elif treebank_tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN  # fallback
```

---

## 7. CLASSIFIERS

### 7.1 Multinomial Naive Bayes
Naive Bayes applies Bayes' Theorem with the naive assumption that all features (TF-IDF scores) are conditionally independent given the class label. For each class, it multiplies the prior probability P(y) by the conditional probability of each feature P(x|y). Laplace smoothing (alpha=1.0) prevents zero-probability collapse when unseen words appear at test time.

**Appropriate when:** Dataset is balanced (50/50 class distribution).

### 7.2 Linear SVM (LinearSVC)
Linear SVM finds the optimal hyperplane in the TF-IDF vector space that maximally separates the two sentiment classes. It maximizes the margin between the nearest training points (support vectors) of each class.

**Advantages for text:** High-dimensional TF-IDF spaces are linearly separable; LinearSVC is extremely fast and memory-efficient; consistently achieves state-of-the-art results on text classification benchmarks.

**Appropriate when:** Dataset has moderate imbalance; high-dimensional feature space; speed is required.

---

## 8. EVALUATION METRICS

| Metric | Formula | Interpretation |
|---|---|---|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP/(TP+FP) | Of predicted positives, how many are correct? |
| **Recall** | TP/(TP+FN) | Of all actual positives, how many did we catch? |
| **F1 Score** | 2×(P×R)/(P+R) | Harmonic mean of Precision and Recall |

The **Confusion Matrix** provides a full breakdown of True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN).

---

## 9. RESULTS & DISCUSSION

*(Complete with actual values after running the notebook)*

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Multinomial Naive Bayes | — | — | — | — |
| Linear SVM | — | — | — | — |

**Analysis:**  
Linear SVM typically outperforms Naive Bayes on text classification because TF-IDF data is inherently high-dimensional and linearly separable. NB's assumption of feature independence is violated when using bigrams (adjacent words are obviously correlated). However, NB is significantly faster to train and performs surprisingly well given its simplicity.

---

## 10. DEPLOYMENT

### Streamlit Web Application
The trained pipeline is exposed via a Streamlit application (`app.py`) that provides:
- Single review sentiment prediction with pipeline trace visualization
- Batch prediction mode (multiple reviews, one per line)
- Model selection (SVM or NB)
- Real-time processing with result confidence display

### Model Serialization
All artifacts are saved using Python's `pickle` module:
- `tfidf_vectorizer.pkl` — fitted vocabulary + IDF weights
- `mnb_model.pkl` — trained Naive Bayes parameters
- `svm_model.pkl` — trained SVM decision boundary weights

---

## 11. CONCLUSION

This project successfully demonstrates the complete workflow of an NLP engineer: from raw unstructured text to a deployable sentiment classifier. The key engineering achievements are:

1. A 4-stage pre-processing pipeline that handles real-world noisy text
2. Negation-aware stop-word removal that prevents the most common NLP failure mode
3. POS-guided lemmatization for linguistically accurate word normalization
4. Memory-efficient TF-IDF vectorization using SciPy CSR sparse format
5. Comparative evaluation of probabilistic (NB) vs geometric (SVM) classifiers
6. A production-ready Streamlit application with serialized model artifacts

---

## 12. REFERENCES

1. Manning, C., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
2. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
3. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825-2830.
4. Rennie, J. D. M., et al. (2003). *Tackling the Poor Assumptions of Naive Bayes Text Classifiers*. ICML.
5. DecodeLabs. (2026). *Project 4: NLP & Sentiment Analysis — Industrial Training Kit*.

---

*Submitted to DecodeLabs portal for final verification.*  
*© 2026 DecodeLabs, Greater Lucknow, India*
