# ==========================================
# AMAZON REVIEW SENTIMENT ANALYSIS APP
# ==========================================

import streamlit as st
import pandas as pd
import joblib
from tinydb import TinyDB, Query
from hashlib import sha256
import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ------------------------------
# DOWNLOAD NLP DATA (SAFE)
# ------------------------------
nltk.download("stopwords")
nltk.download("wordnet")

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="Amazon Review Sentiment",
    page_icon="🛒",
    layout="wide"
)

# ------------------------------
# 🎨 CUSTOM BACKGROUND COLOR
# ------------------------------
st.markdown(
    """
    <style>
    /* Entire app background */
    html, body, .stApp {
        background-color: #eaf3ff !important;
    }

    /* Main content container */
    .block-container {
        background-color: #e9f7ef !important;
        padding-top: 2rem;
    }

    /* Cards / widgets */
    div[data-testid="stVerticalBlock"] {
        background-color: transparent;
    }

    /* Text area & input background */
    textarea, input {
        background-color: #ffffff !important;
        border-radius: 10px;
    }

    /* File uploader background */
    section[data-testid="stFileUploader"] {
        background-color: #f4f9ff !important;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Buttons */
    div.stButton > button {
        background-color: #ff9900 !important;
        color: white !important;
        border-radius: 10px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------
# LOAD MODELS
# ------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "ModelFiles"
REPORT_DIR = PROJECT_DIR / "Reports"
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ------------------------------
# NLP CLEANING (🔥 REQUIRED FIX)
# ------------------------------
stop_words = set(stopwords.words("english"))

NEGATIONS = [
    "not good", "not bad", "not great", "not worth",
    "not useful", "not satisfied", "not happy"
]

def handle_negations(text):
    for phrase in NEGATIONS:
        text = text.replace(phrase, phrase.replace(" ", "_"))
    return text
def clean_text(text):
    text = str(text).lower()
    text = handle_negations(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z_ ]", "", text)
    words = [
        w for w in text.split()
        if w not in stop_words and len(w) > 2
    ]
    return " ".join(words)

# ------------------------------
# TINYDB AUTH
# ------------------------------
db = TinyDB(str(PROJECT_DIR / "WebApp" / "users.json"))
User = Query()

def hash_password(password):
    return sha256(password.encode()).hexdigest()

# ------------------------------
# UI STYLES
# ------------------------------
st.markdown(
    """
    <style>
    body, .stApp { background-color: #f4f6f9; }

    .title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #232f3e;
    }

    .subtitle {
        color: #555;
        margin-bottom: 1.2rem;
    }

    .card {
        background: #ffffff;
        padding: 2rem;
        border-radius: 14px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.12);
        margin-bottom: 1.5rem;
    }

    div.stButton > button {
        background-color: #ff9900 !important;
        color: white !important;
        border-radius: 10px;
        font-weight: 700;
        border: none;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# SESSION STATE
# ------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ------------------------------
# AUTH PAGES
# ------------------------------
def login_page():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">🔐 Login</div>', unsafe_allow_html=True)

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login", use_container_width=True):
        user = db.search(User.username == username)
        if user and user[0]["password"] == hash_password(password):
            st.session_state.logged_in = True
            st.session_state.user = username
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")
    st.markdown('</div>', unsafe_allow_html=True)


def register_page():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">📝 Register</div>', unsafe_allow_html=True)

    username = st.text_input("New Username")
    password = st.text_input("New Password", type="password")

    if st.button("Register", use_container_width=True):
        if db.search(User.username == username):
            st.error("User already exists")
        else:
            db.insert({"username": username, "password": hash_password(password)})
            st.success("Registration successful. Please login.")
    st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------
# ✅ FIXED PREDICTION LOGIC
# ------------------------------
STRONG_NEGATIVE = {
    "worst", "useless", "waste", "terrible", "awful",
    "very bad", "pathetic", "disappointed"
}

STRONG_POSITIVE = {
    "excellent", "amazing", "highly recommend",
    "worth every penny", "fantastic", "perfect"
}

def predict_sentiment(texts):
    results = []

    for text in texts:
        text_clean = clean_text(text)
        text_lower = text.lower()

        # ---------- RULE BASED ----------
        if any(p in text_lower for p in STRONG_NEGATIVE):
            results.append("negative")
            continue

        if any(p in text_lower for p in STRONG_POSITIVE):
            results.append("positive")
            continue

        # ---------- ML PROBABILITIES ----------
        vec = tfidf.transform([text_clean])

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            labels = label_encoder.inverse_transform(range(len(probs)))
            prob_map = dict(zip(labels, probs))

            if "neutral" in prob_map and prob_map["neutral"] > 0.65:
                results.append("neutral")
            else:
                results.append(max(prob_map, key=prob_map.get))
        else:
            pred = model.predict(vec)[0]
            results.append(label_encoder.inverse_transform([pred])[0])

    return results


# ------------------------------
# DASHBOARD
# ------------------------------
def dashboard():
    st.markdown('<div class="title">🛒 Amazon Review Sentiment Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered sentiment prediction</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🔍 Single Review Prediction")
        review = st.text_area("Enter review text")

        if st.button("Predict Sentiment"):
            if review.strip():
                result = predict_sentiment([review])[0]
                st.success(f"Sentiment: **{result.upper()}**")
            else:
                st.warning("Please enter a review")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📂 Batch Prediction")
        file = st.file_uploader("Upload CSV (review column)", type=["csv"])

        if file:
            df = pd.read_csv(file)
            text_col = st.selectbox("Select review column", df.columns)

            if st.button("Run Batch Prediction"):
                df["Sentiment"] = predict_sentiment(df[text_col].astype(str).tolist())
                st.dataframe(df.head())

                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Results", csv, "sentiment_results.csv")
        st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------
    # 📊 MODEL PERFORMANCE VISUALS
    # ------------------------------
    st.markdown("---")
    st.subheader("📈 Model Performance Analysis")

    col1, col2 = st.columns(2)

    # Accuracy comparison
    with col1:
        st.markdown("### 🔍 Accuracy Comparison")
        st.image(
            str(REPORT_DIR / "accuracy_comparison.png"),
            use_container_width=True
        )

    # Confusion Matrices
    with col2:
        st.markdown("### 📉 Confusion Matrices")

        model_choice = st.selectbox(
            "Select Model",
            [
                "Logistic Regression",
                "Linear SVM",
                "Random Forest",
                "Naive Bayes"
            ]
        )

        cm_paths = {
            "Logistic Regression": str(REPORT_DIR / "Logistic Regression_confusion_matrix.png"),
            "Linear SVM": str(REPORT_DIR / "Linear SVM_confusion_matrix.png"),
            "Random Forest": str(REPORT_DIR / "Random Forest_confusion_matrix.png"),
            "Naive Bayes": str(REPORT_DIR / "Naive Bayes_confusion_matrix.png"),
        }

        st.image(cm_paths[model_choice], use_container_width=True)

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ------------------------------
# ROUTING
# ------------------------------
if not st.session_state.logged_in:
    tab1, tab2 = st.tabs(["Login", "Register"])
    with tab1:
        login_page()
    with tab2:
        register_page()
else:
    dashboard()
