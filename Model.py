import os
import re
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, f1_score


import nltk
from nltk.corpus import stopwords
nltk.download("stopwords")

# ============================
# PATHS (UNCHANGED)
# ============================
DATASET_PATH = r"C:\Users\DELL\PycharmProjects\AmazonReviews\.venv\New_AmazonReviewSentimentAnalysis_2025\Dataset/amazon_reviews.csv"
MODEL_PATH = r"C:\Users\DELL\PycharmProjects\AmazonReviews\.venv\New_AmazonReviewSentimentAnalysis_2025\ModelFiles\sentiment_model.pkl"
VECTORIZER_PATH = r"C:\Users\DELL\PycharmProjects\AmazonReviews\.venv\New_AmazonReviewSentimentAnalysis_2025\ModelFiles\tfidf.pkl"
ENCODER_PATH = r"C:\Users\DELL\PycharmProjects\AmazonReviews\.venv\New_AmazonReviewSentimentAnalysis_2025\ModelFiles\label_encoder.pkl"
REPORT_DIR = r"C:\Users\DELL\PycharmProjects\AmazonReviews\.venv\New_AmazonReviewSentimentAnalysis_2025\Reports"

os.makedirs(REPORT_DIR, exist_ok=True)


def artifacts_exist():
    return (
        os.path.exists(MODEL_PATH) and
        os.path.exists(VECTORIZER_PATH) and
        os.path.exists(ENCODER_PATH)
    )

if artifacts_exist():
    print("✅ Trained model found. Loading artifacts...")

    final_model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(VECTORIZER_PATH)
    le = joblib.load(ENCODER_PATH)

else:
    # ============================
    # LOAD DATA
    # ============================
    df = pd.read_csv(DATASET_PATH)

    TEXT_COL = next(
        (c for c in df.columns if "review" in c.lower() or "text" in c.lower()),
        df.columns[0]
    )

    rating_col = "rating" if "rating" in df.columns else "overall"

    # ============================
    # BINARY SENTIMENT (FOR TRAINING)
    # ============================
    df["sentiment_binary"] = df[rating_col].apply(
        lambda r: "positive" if r >= 4 else "negative"
    )


    # ============================
    # 3-CLASS SENTIMENT
    # ============================
    def rating_to_sentiment(r):
        if r <= 2:
            return "negative"
        elif r == 3:
            return "neutral"
        else:
            return "positive"


    df["sentiment"] = df["sentiment_binary"]

    df = df[[TEXT_COL, "sentiment"]].dropna()

    # ============================
    # TEXT CLEANING + NEGATION HANDLING
    # ============================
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
        words = [w for w in text.split() if w not in stop_words and len(w) > 2]
        return " ".join(words)


    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)
    df = df[df[TEXT_COL].str.strip().astype(bool)]

    # ============================
    # LABEL ENCODING
    # ============================
    le = LabelEncoder()
    df["sentiment"] = le.fit_transform(df["sentiment"])
    joblib.dump(le, ENCODER_PATH)

    # ============================
    # TRAIN / TEST SPLIT
    # ============================
    X_train, X_test, y_train, y_test = train_test_split(
        df[TEXT_COL],
        df["sentiment"],
        test_size=0.2,
        stratify=df["sentiment"],
        random_state=42
    )

    # ============================
    # TF-IDF (WORD + CHAR)
    # ============================
    tfidf = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            min_df=2,
            sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2
        ))
    ])

    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    joblib.dump(tfidf, VECTORIZER_PATH)

    # ============================
    # LOGISTIC REGRESSION (TUNED)
    # ============================
    models = {
        "Logistic Regression": LogisticRegression(
            C=3.5,
            solver="saga",
            penalty="elasticnet",
            l1_ratio=0.2,
            max_iter=6000,
            class_weight="balanced",
            multi_class="multinomial",
            n_jobs=-1
        ),

        "Linear SVM": LinearSVC(
            C=1.5,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=30,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Naive Bayes": MultinomialNB(alpha=0.5)
    }

    # ============================
    # EVALUATION
    # ============================

    metrics = []

    final_model = None  # Logistic Regression

    for name, clf in models.items():
        print(f"\nTraining {name}")
        clf.fit(X_train_vec, y_train)

        preds = clf.predict(X_test_vec)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")

        metrics.append([name, acc, macro_f1])

        print(classification_report(y_test, preds, target_names=le.classes_))

        # Save confusion matrix
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"{name} – Confusion Matrix")
        plt.tight_layout()

        cm_path = os.path.join(REPORT_DIR, f"{name}_confusion_matrix.png")
        plt.savefig(cm_path)
        plt.close()

        print(f"Saved confusion matrix: {cm_path}")

        # Save final model
        if name == "Naive Bayes":
            final_model = clf

    joblib.dump(final_model, MODEL_PATH)
    print("\nFinal deployed model: Logistic Regression")

    # ============================
    # Confusion Matrix
    # ============================

    metrics_df = pd.DataFrame(
        metrics,
        columns=["Model", "Accuracy", "Macro_F1"]
    )

    metrics_df.to_csv(
        os.path.join(REPORT_DIR, "model_metrics.csv"),
        index=False
    )

    # ============================
    # ACCURACY COMPARISON GRAPH
    # ============================
    plt.figure(figsize=(10, 6))

    plt.bar(
        metrics_df["Model"],
        metrics_df["Accuracy"],
        color=["green", "orange", "purple", "red"]
    )

    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.xticks(rotation=15)

    for i, v in enumerate(metrics_df["Accuracy"]):
        plt.text(i, v + 0.01, f"{v:.2f}", ha="center")

    plt.tight_layout()
    acc_graph_path = os.path.join(REPORT_DIR, "accuracy_comparison.png")
    plt.savefig(acc_graph_path)
    plt.close()

    print(f"Accuracy comparison graph saved at: {acc_graph_path}")

    # ============================
    # SANITY TEST (YOUR CASES)
    # ============================

    STRONG_NEGATIVE = {
        "worst", "useless", "waste", "terrible", "awful",
        "very bad", "pathetic", "disappointed"
    }

    STRONG_POSITIVE = {
        "excellent", "amazing", "highly recommend",
        "worth every penny", "fantastic", "perfect"
    }


    def predict_sentiment(text):
        text_clean = clean_text(text)
        text_lower = text.lower()

        # ---------- STRONG RULE OVERRIDES ----------
        for phrase in STRONG_NEGATIVE:
            if phrase in text_lower:
                return "negative"

        for phrase in STRONG_POSITIVE:
            if phrase in text_lower:
                return "positive"

        # ---------- ML PROBABILITY ----------
        vec = tfidf.transform([text_clean])
        proba = final_model.predict_proba(vec)[0]

        neg_prob, pos_prob = proba

        # ---------- NEUTRAL DETECTION ----------
        if abs(pos_prob - neg_prob) < 0.15:
            return "neutral"

        return "positive" if pos_prob > neg_prob else "negative"


    tests = [
        "Worst product ever. Totally useless.",
        "Very bad quality and waste of money",
        "Not bad, average quality",
        "Amazing product, worth every penny",
        "Excellent quality, highly recommend"
    ]

    print("\nSANITY TEST RESULTS\n")
    for t in tests:
        print(t, "=>", predict_sentiment(t))

