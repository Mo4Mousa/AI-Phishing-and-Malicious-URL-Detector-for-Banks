import os
import math
import re
import zipfile
import urllib.request
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)
RANDOM_SEED = 42

CSV_PATH = "data/PhiUSIIL_Phishing_URL_Dataset.csv"
ZIP_PATH = "data/phiusiil.zip"
UCI_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"

print("[1/6] Loading PhiUSIIL Phishing URL Dataset (UCI ID: 967, License: CC BY 4.0)...")
if not os.path.exists(CSV_PATH):
    if not os.path.exists(ZIP_PATH):
        print("Downloading dataset archive directly from UCI...")
        urllib.request.urlretrieve(UCI_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall("data")

raw_df = pd.read_csv(CSV_PATH, usecols=["URL", "label"])

# In PhiUSIIL: orig label 0 = Phishing, 1 = Legitimate.
# Remap so Positive Class (1) = Phishing, Negative Class (0) = Legitimate.
raw_df["is_phishing"] = (raw_df["label"] == 0).astype(int)

print(f"Raw rows: {len(raw_df):,}")
df = raw_df.dropna(subset=["URL", "is_phishing"]).drop_duplicates(subset=["URL"]).copy()
print(f"After deduplication & null removal: {len(df):,} unique URLs")

# 2. Lexical & Shannon Entropy Feature Extraction
def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    probs = [text.count(c) / length for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)

SUSPICIOUS_KEYWORDS = ("login", "verify", "secure", "account", "update", "bank", "signin", "confirm", "wallet")

def extract_features(url: str) -> dict:
    u = str(url).strip()
    parsed = urlparse(u if "://" in u else "http://" + u)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    lower_u = u.lower()

    num_digits = sum(c.isdigit() for c in u)
    num_letters = sum(c.isalpha() for c in u)
    length = max(len(u), 1)

    return {
        "url_length": len(u),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": u.count("."),
        "num_hyphens": u.count("-"),
        "num_underscores": u.count("_"),
        "num_at": u.count("@"),
        "num_question": u.count("?"),
        "num_equals": u.count("="),
        "num_slashes": u.count("/"),
        "digit_ratio": num_digits / length,
        "letter_ratio": num_letters / length,
        "is_https": int(lower_u.startswith("https://")),
        "has_ip": int(bool(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", host))),
        "suspicious_kw_count": sum(kw in lower_u for kw in SUSPICIOUS_KEYWORDS),
        "url_entropy": shannon_entropy(u),
        "host_entropy": shannon_entropy(host),
    }

print("[2/6] Extracting lexical & entropy features from raw URLs...")
X = pd.DataFrame([extract_features(u) for u in df["URL"]])
y = df["is_phishing"].values
urls = df["URL"].values

# 3. Exploratory Data Analysis (EDA) Plots
print("[3/6] Generating EDA plots in outputs/ ...")
eda_df = X.copy()
eda_df["Label"] = np.where(y == 1, "Phishing (1)", "Legitimate (0)")

plt.figure(figsize=(6, 4))
sns.countplot(data=eda_df, x="Label", hue="Label", palette=["#2ecc71", "#e74c3c"], legend=False)
plt.title("Class Distribution (Deduplicated Dataset)")
plt.ylabel("Number of URLs")
plt.tight_layout()
plt.savefig("outputs/01_class_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4))
sns.boxplot(data=eda_df[eda_df["url_length"] < 200], x="Label", y="url_length", hue="Label", palette=["#2ecc71", "#e74c3c"], legend=False)
plt.title("URL Length Distribution by Class (< 200 chars)")
plt.tight_layout()
plt.savefig("outputs/02_url_length_boxplot.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Engineered URL Features Correlation Matrix")
plt.tight_layout()
plt.savefig("outputs/03_feature_correlation.png", dpi=150)
plt.close()

# 4. Stratified Split BEFORE Any Fitting + Explicit Leakage Check
print("[4/6] Performing Stratified 80/20 Split & Data Leakage Check...")
X_train, X_test, y_train, y_test, urls_train, urls_test = train_test_split(
    X, y, urls, test_size=0.20, stratify=y, random_state=RANDOM_SEED
)

url_overlap = set(urls_train).intersection(set(urls_test))
assert len(url_overlap) == 0, f"DATA LEAKAGE DETECTED: {len(url_overlap)} overlapping URLs!"
print(f"Leakage Check PASSED: {len(url_overlap)} overlapping URLs | Train: {len(X_train):,} | Test: {len(X_test):,}")

# 5. Leak-Free Pipeline + Baseline Model
print("[5/6] Training Leak-Free Pipeline (StandardScaler + Balanced Logistic Regression)...")
baseline_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED))
])

baseline_pipeline.fit(X_train, y_train)
y_pred = baseline_pipeline.predict(X_test)
y_prob = baseline_pipeline.predict_proba(X_test)[:, 1]

# 6. Evaluation & Business Metric Calculation
print("\n[6/6] === PHASE 1 BASELINE RESULTS (TEST SET) ===")
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Confusion Matrix:\n  TN (Legit Correct): {tn:,} | FP (False Alarm): {fp:,}\n  FN (Missed Phish):  {fn:,} | TP (Phish Caught): {tp:,}")
print(f"\nPrecision (Phishing): {precision:.4f}")
print(f"Recall    (Phishing): {recall:.4f}")
print(f"F1-Score  (Phishing): {f1:.4f}")
print(f"ROC-AUC             : {roc_auc:.4f}")
print("\nDetailed Classification Report:\n", classification_report(y_test, y_pred, target_names=["Legitimate (0)", "Phishing (1)"], digits=4))

# Business Metric (Assumptions: $500 loss per missed phishing attack, $5 SOC review cost per false positive)
COST_PER_MISSED_PHISH = 500
COST_PER_FALSE_POSITIVE = 5
loss_avoided = tp * COST_PER_MISSED_PHISH
remaining_fraud_loss = fn * COST_PER_MISSED_PHISH
fp_review_cost = fp * COST_PER_FALSE_POSITIVE

print("=== BUSINESS IMPACT ESTIMATE (ON TEST SET) ===")
print(f"Phishing Attacks Blocked (TP) : {tp:,} -> Fraud Loss Avoided: ${loss_avoided:,.0f}")
print(f"Phishing Attacks Missed  (FN) : {fn:,} -> Residual Fraud Loss: ${remaining_fraud_loss:,.0f}")
print(f"False Positives Triaged  (FP) : {fp:,} -> Analyst Review Cost: ${fp_review_cost:,.0f}")
