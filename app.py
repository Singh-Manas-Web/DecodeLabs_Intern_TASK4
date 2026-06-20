"""
app.py — DecodeLabs Project 4: NLP Sentiment Analysis
Streamlit Web Application

Run with: streamlit run app.py
"""

import re
import os
import pickle
import streamlit as st
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# ── Download NLTK assets silently ─────────────────────────────────────────────
for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet',
                 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'omw-1.4']:
    nltk.download(resource, quiet=True)

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Sentiment Analyzer | DecodeLabs Project 4",
    page_icon="🧠",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 100%); }
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(90deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
    }
    .subtitle { text-align: center; color: #8b949e; font-size: 1rem; margin-bottom: 1.5rem; }
    .positive-box {
        background: linear-gradient(135deg, #0d3a2a, #155734);
        border: 2px solid #2ecc71; border-radius: 12px;
        padding: 1.5rem; text-align: center; margin: 1rem 0;
    }
    .negative-box {
        background: linear-gradient(135deg, #3a0d0d, #5c1212);
        border: 2px solid #e74c3c; border-radius: 12px;
        padding: 1.5rem; text-align: center; margin: 1rem 0;
    }
    .metric-card {
        background: #21262d; border: 1px solid #30363d;
        border-radius: 8px; padding: 0.8rem 1rem; margin: 0.3rem 0;
    }
    .pipeline-step {
        background: #161b22; border-left: 3px solid #00d4ff;
        padding: 0.5rem 1rem; margin: 0.3rem 0; border-radius: 0 8px 8px 0;
        font-family: monospace; font-size: 0.85rem; color: #c9d1d9;
    }
</style>
""", unsafe_allow_html=True)

# ── Pre-processing Pipeline (mirrors notebook exactly) ────────────────────────
NEGATION_WORDS = {
    'not', 'no', 'never', 'nor', 'neither', 'none', 'nobody', 'nothing',
    'nowhere', 'cannot', "can't", "won't", "don't", "doesn't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "shouldn't", "wouldn't",
    "couldn't", "hadn't", "haven't", "hasn't", 'without', 'hardly',
    'scarcely', 'barely'
}
CUSTOM_STOPWORDS = set(stopwords.words('english')) - NEGATION_WORDS
lemmatizer = WordNetLemmatizer()


def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'): return wordnet.ADJ
    elif treebank_tag.startswith('V'): return wordnet.VERB
    elif treebank_tag.startswith('N'): return wordnet.NOUN
    elif treebank_tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN


def preprocess_text(text):
    """Full 4-stage NLP pipeline."""
    # Stage 1: Clean
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r"[^a-zA-Z']", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    # Stage 2: Tokenize
    tokens = word_tokenize(text)
    # Stage 3: Remove stop words (preserve negations)
    tokens = [t for t in tokens if t not in CUSTOM_STOPWORDS and len(t) > 1]
    # Stage 4: POS-Guided Lemmatize
    pos_tagged = pos_tag(tokens)
    tokens = [lemmatizer.lemmatize(w, get_wordnet_pos(t)) for w, t in pos_tagged]
    return ' '.join(tokens)


# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Cache models so they are not reloaded on every interaction."""
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    try:
        with open(f'{model_dir}/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open(f'{model_dir}/mnb_model.pkl', 'rb') as f:
            mnb = pickle.load(f)
        with open(f'{model_dir}/svm_model.pkl', 'rb') as f:
            svm = pickle.load(f)
        return tfidf, mnb, svm, True
    except FileNotFoundError:
        return None, None, None, False


tfidf, mnb, svm, models_loaded = load_models()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🧠 NLP Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">DecodeLabs Industrial Training · Project 4 | TF-IDF + Naive Bayes + SVM</div>',
            unsafe_allow_html=True)
st.markdown("---")

if not models_loaded:
    st.error("⚠️ Model files not found in `/models/`. Please run the notebook first to train and save the models.")
    st.info("Run all cells in `notebooks/sentiment_analysis.ipynb` — this will create `models/*.pkl` files.")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    model_choice = st.radio(
        "Select Classifier",
        ["Linear SVM (Recommended)", "Multinomial Naive Bayes"],
        help="SVM generally outperforms NB on text classification tasks."
    )
    selected_model = svm if "SVM" in model_choice else mnb

    st.markdown("---")
    st.markdown("## 📊 Pipeline Steps")
    steps = [
        "1. HTML / Noise Removal",
        "2. Lowercasing",
        "3. NLTK Tokenization",
        "4. Stop-Word Removal\n   (negations preserved)",
        "5. POS Tagging",
        "6. WordNet Lemmatization",
        "7. TF-IDF Vectorization\n   (Unigrams + Bigrams)",
        "8. Classifier Inference"
    ]
    for step in steps:
        st.markdown(f'<div class="pipeline-step">{step}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Made by:** Aryan  \n**Batch:** 2026 | DecodeLabs")

# ── Main Input Area ───────────────────────────────────────────────────────────
st.markdown("### 📝 Enter a Product / Movie Review")
user_input = st.text_area(
    label="",
    placeholder='e.g. "This product is absolutely fantastic and works perfectly!" or "Worst purchase ever. Do not buy this."',
    height=130,
    key="review_input"
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_btn = st.button("🔍 Analyze Sentiment", use_container_width=True, type="primary")

# ── Prediction ────────────────────────────────────────────────────────────────
if analyze_btn:
    if not user_input.strip():
        st.warning("Please enter some review text first.")
    else:
        with st.spinner("Running NLP pipeline..."):
            processed = preprocess_text(user_input)
            vec       = tfidf.transform([processed])
            pred      = selected_model.predict(vec)[0]
            is_pos    = pred == 1

        # Result Card
        if is_pos:
            st.markdown(f"""
            <div class="positive-box">
                <h1>😊 POSITIVE</h1>
                <p style="color:#2ecc71; font-size:1.1rem;">The model predicts a <b>positive</b> sentiment in this review.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="negative-box">
                <h1>😠 NEGATIVE</h1>
                <p style="color:#e74c3c; font-size:1.1rem;">The model predicts a <b>negative</b> sentiment in this review.</p>
            </div>""", unsafe_allow_html=True)

        # Pipeline trace
        st.markdown("#### 🔬 Pipeline Trace")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Original Input:**")
            st.code(user_input[:300], language=None)
        with col_b:
            st.markdown("**After Full Pipeline:**")
            st.code(processed[:300] if processed else "(no tokens remained)", language=None)

        # Metrics display
        st.markdown("#### 📈 Model Info")
        m1, m2, m3 = st.columns(3)
        m1.metric("Classifier", type(selected_model).__name__)
        m2.metric("Vectorizer", "TF-IDF (1,2)-gram")
        m3.metric("Prediction", "POSITIVE" if is_pos else "NEGATIVE")

# ── Batch Prediction Section ──────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📦 Batch Prediction")
st.markdown("Enter one review per line:")
batch_input = st.text_area("", height=120, key="batch_input",
                           placeholder="Review one\nReview two\nReview three")

if st.button("Run Batch Analysis"):
    if batch_input.strip():
        lines = [l.strip() for l in batch_input.strip().split('\n') if l.strip()]
        results = []
        for line in lines:
            proc = preprocess_text(line)
            vec  = tfidf.transform([proc])
            pred = selected_model.predict(vec)[0]
            results.append({
                'Review'    : line[:80] + ('...' if len(line) > 80 else ''),
                'Prediction': '😊 Positive' if pred == 1 else '😠 Negative'
            })
        import pandas as pd
        df_results = pd.DataFrame(results)
        st.dataframe(df_results, use_container_width=True)
        st.success(f"Processed {len(results)} reviews.")
    else:
        st.warning("Please enter at least one review.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>DecodeLabs Industrial Training Kit · Batch 2026 · Project 4: NLP & Sentiment Analysis</small></center>",
    unsafe_allow_html=True
)
