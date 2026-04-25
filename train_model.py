"""
train_model.py
--------------
Training pipeline for the Fake News Detection System.

- Loads dataset from ./data/  (Fake.csv + True.csv  OR  news.csv)
- Falls back to a small built-in seed dataset so the project always runs
- TF-IDF feature extraction (capped for speed)
- Trains a single Multinomial Naive Bayes model
- Saves model.pkl and vectorizer.pkl

Run:
    python train_model.py
"""

from __future__ import annotations

import os
import pickle
import time
from typing import Tuple

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

from utils import clean_text

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")


# ---------------------------------------------------------------------------
# Built-in seed dataset (used when ./data/ is empty or missing)
# Keeps the project runnable out-of-the-box for demos / judges.
# ---------------------------------------------------------------------------

_SEED_FAKE = [
    "Narendra Modi died in a tragic accident last night sources confirm",
    "Government secretly banning the internet nationwide starting tomorrow",
    "Shocking miracle cure for cancer discovered hidden by big pharma",
    "Aliens have landed in the white house lawn officials silent",
    "Drinking bleach proven to cure all diseases doctors stunned",
    "Secret plan revealed to microchip every citizen through vaccines",
    "Celebrity caught faking own death in massive global conspiracy",
    "Earth confirmed flat by leaked NASA documents whistleblower says",
    "President resigns after being exposed as a robot from the future",
    "New law forces all citizens to surrender their phones immediately",
    "Massive cover up exposes that the moon landing never happened",
    "Doctors hate this one weird trick that melts belly fat overnight",
    "Government admits chemtrails are mind control experiment finally",
    "Famous actor secretly arrested for unspeakable crime media silent",
    "Banks collapsing tomorrow withdraw all your money immediately warning",
    "Schools closing forever new emergency law shocks parents nation",
    "Scientists confirm the sun will not rise next monday panic spreads",
    "Leaked footage shows politicians shapeshifting into reptiles live",
    "Free money giveaway click here to claim your one million dollars",
    "Vaccine causes people to grow horns within seventy two hours study",
    "Internet to be shut down permanently next week leaked memo says",
    "Prime minister secretly replaced with body double for years",
    "World ending confirmed by ancient prophecy on december twenty one",
    "Eating raw onions every hour cures every virus known to man",
    "Government hiding planet x crash date from the public outrage",
]

_SEED_REAL = [
    "India launches new satellite mission to study solar atmosphere",
    "Government announces new education policy to improve school access",
    "Reserve bank keeps interest rates unchanged in latest policy meeting",
    "Parliament passes budget bill after extensive debate this week",
    "Health ministry releases updated guidelines for hospital safety",
    "Stock market closes higher led by gains in technology sector",
    "Election commission announces schedule for upcoming state polls",
    "Supreme court delivers verdict on long pending land dispute case",
    "City municipal body approves new metro line to ease congestion",
    "Indian cricket team wins series after strong batting performance",
    "Finance minister presents annual budget focusing on infrastructure",
    "World health organization publishes report on global vaccination",
    "Researchers at university publish study on renewable energy storage",
    "Foreign ministry confirms diplomatic talks scheduled for next month",
    "Rainfall above normal across northern states meteorological department",
    "New highway project inaugurated to connect two major industrial zones",
    "Tech company announces quarterly earnings beating analyst expectations",
    "Education board releases examination results on official website",
    "Police arrest suspect after thorough investigation in fraud case",
    "Public transport fares revised by transport authority effective july",
    "Court orders inquiry into industrial accident at chemical factory",
    "Space agency successfully tests new reusable rocket engine prototype",
    "Government launches scheme to support small farmers with subsidies",
    "Air quality improves in capital after rainfall over the weekend",
    "International summit on climate change concludes with joint statement",
]


def _load_seed_dataset() -> pd.DataFrame:
    rows = [(t, "FAKE") for t in _SEED_FAKE] + [(t, "REAL") for t in _SEED_REAL]
    return pd.DataFrame(rows, columns=["text", "label"])


def load_dataset() -> pd.DataFrame:
    """
    Try common dataset shapes. Fall back to the seed dataset.

    Supported on disk:
      data/Fake.csv  +  data/True.csv   (Kaggle "Fake and Real News")
      data/news.csv  with columns [text, label]   (label in {FAKE,REAL,0,1})
    """
    fake_csv = os.path.join(DATA_DIR, "Fake.csv")
    true_csv = os.path.join(DATA_DIR, "True.csv")
    news_csv = os.path.join(DATA_DIR, "news.csv")

    if os.path.exists(fake_csv) and os.path.exists(true_csv):
        print("[data] Loading Kaggle Fake.csv + True.csv")
        df_fake = pd.read_csv(fake_csv)
        df_true = pd.read_csv(true_csv)
        text_col = "text" if "text" in df_fake.columns else df_fake.columns[0]
        df_fake = df_fake[[text_col]].rename(columns={text_col: "text"})
        df_true = df_true[[text_col]].rename(columns={text_col: "text"})
        df_fake["label"] = "FAKE"
        df_true["label"] = "REAL"
        df = pd.concat([df_fake, df_true], ignore_index=True)
        return df.dropna(subset=["text"])

    if os.path.exists(news_csv):
        print("[data] Loading data/news.csv")
        df = pd.read_csv(news_csv)
        if "label" not in df.columns or "text" not in df.columns:
            raise ValueError("news.csv must have columns: text, label")
        df["label"] = df["label"].map(
            lambda v: "FAKE" if str(v).upper() in ("FAKE", "1") else "REAL"
        )
        return df.dropna(subset=["text"])

    print("[data] No dataset found in ./data — using built-in seed dataset.")
    return _load_seed_dataset()


def train() -> Tuple[float, str]:
    df = load_dataset()
    print(f"[data] {len(df)} rows | "
          f"FAKE={int((df.label=='FAKE').sum())} "
          f"REAL={int((df.label=='REAL').sum())}")

    df["clean"] = df["text"].astype(str).map(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english",
        sublinear_tf=True,
    )
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.3)

    t0 = time.time()
    model.fit(Xtr, y_train)
    train_secs = time.time() - t0

    preds = model.predict(Xte)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, digits=3)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\n[train] done in {train_secs:.2f}s | accuracy={acc:.3f}")
    print(report)
    print(f"[save] {MODEL_PATH}")
    print(f"[save] {VECTORIZER_PATH}")
    return acc, report


if __name__ == "__main__":
    train()
