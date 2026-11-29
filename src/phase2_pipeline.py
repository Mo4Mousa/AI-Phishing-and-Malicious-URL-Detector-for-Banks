import os
import sys
import time
import json
import random
from urllib.parse import urlparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, precision_recall_curve
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import extract_features_df, FEATURE_COLUMNS

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("[1/7] Loading & Deduplicating PhiUSIIL Dataset...")
raw_df = pd.read_csv("data/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
raw_df["is_phishing"] = (raw_df["label"] == 0).astype(int)
df = raw_df.dropna(subset=["URL", "is_phishing"]).drop_duplicates(subset=["URL"]).copy()

X = extract_features_df(df["URL"])
y = df["is_phishing"].values
urls = df["URL"].values

X_train, X_test, y_train, y_test, urls_train, urls_test = train_test_split(
    X, y, urls, test_size=0.20, stratify=y, random_state=RANDOM_SEED
)
assert len(set(urls_train).intersection(set(urls_test))) == 0, "Data leakage detected!"
print(f"Dataset Ready | Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {X.shape[1]}")

# ---------------------------------------------------------
# 2. 5-Fold Cross-Validation & Multi-Algorithm Benchmark
# ---------------------------------------------------------
print("\n[2/7] Running 5-Fold Stratified CV & Benchmarking 4 Model Families...")
models = {
    "Logistic Regression (Baseline)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED))
    ]),
    "Random Forest (Tuned)": Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=180, max_depth=20, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED
        ))
    ]),
    "HistGradientBoosting (LightGBM-Style)": Pipeline([
        ("clf", HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.07, max_leaf_nodes=45,
            min_samples_leaf=25, l2_regularization=2.5, random_state=RANDOM_SEED
        ))
    ]),
    "MLP Neural Network": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=25,
            early_stopping=True, random_state=RANDOM_SEED
        ))
    ])
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
comparison_rows = []
fitted_models = {}

for name, pipe in models.items():
    cv_res = cross_validate(
        pipe, X_train, y_train, cv=cv,
        scoring=["precision", "recall", "f1", "roc_auc"], n_jobs=-1
    )
    pipe.fit(X_train, y_train)
    fitted_models[name] = pipe

    t0 = time.perf_counter()
    y_prob = pipe.predict_proba(X_test)[:, 1]
    latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000 * 1000
    y_pred = (y_prob >= 0.50).astype(int)

    comparison_rows.append({
        "Model": name,
        "CV_F1_Mean": round(cv_res["test_f1"].mean(), 4),
        "CV_F1_Std": round(cv_res["test_f1"].std(), 4),
        "Test_Precision": round(precision_score(y_test, y_pred), 4),
        "Test_Recall": round(recall_score(y_test, y_pred), 4),
        "Test_F1": round(f1_score(y_test, y_pred), 4),
        "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Test_PR_AUC": round(average_precision_score(y_test, y_prob), 4),
        "Latency_ms_per_1k": round(latency_ms, 2)
    })

comp_df = pd.DataFrame(comparison_rows)
comp_df.to_csv("outputs/phase2_model_comparison.csv", index=False)
print("\n=== MODEL COMPARISON TABLE (5-FOLD CV & TEST SET) ===")
print(comp_df.to_string(index=False))

best_pipe = fitted_models["HistGradientBoosting (LightGBM-Style)"]

plt.figure(figsize=(8, 5))
for name, pipe in fitted_models.items():
    probs = pipe.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    plt.plot(rec, prec, lw=2, label=f"{name} (PR-AUC={ap:.4f})")
plt.xlabel("Recall (Phishing Detection Rate)")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison Across Models")
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/04_pr_curve_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Business Cost-Optimal Threshold Calibration
# ---------------------------------------------------------
print("\n[3/7] Optimizing Decision Threshold for Retail Banking Cost Matrix...")
COST_FN = 500.0
COST_FP = 5.0

X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.20, stratify=y_train, random_state=RANDOM_SEED
)
cal_base = HistGradientBoostingClassifier(
    max_iter=220, learning_rate=0.07, max_leaf_nodes=45,
    min_samples_leaf=25, l2_regularization=2.5, random_state=RANDOM_SEED
)
cal_base.fit(X_tr_sub, y_tr_sub)
val_probs = cal_base.predict_proba(X_val_sub)[:, 1]

thresholds = np.linspace(0.05, 0.95, 91)
costs = []
for th in thresholds:
    preds = (val_probs >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val_sub, preds).ravel()
    costs.append((fn * COST_FN) + (fp * COST_FP))

opt_idx = int(np.argmin(costs))
optimal_threshold = float(round(thresholds[opt_idx], 2))

plt.figure(figsize=(8, 4.5))
plt.plot(thresholds, [c / 1000 for c in costs], color="#0284c7", lw=2.5)
plt.axvline(optimal_threshold, color="#ef4444", linestyle="--", lw=2,
            label=f"Cost-Optimal Threshold = {optimal_threshold:.2f}")
plt.axvline(0.50, color="#64748b", linestyle=":", lw=1.5, label="Default Threshold = 0.50")
plt.xlabel("Decision Probability Threshold")
plt.ylabel("Validation Business Cost ($ Thousands)")
plt.title("Banking Fraud & Triage Cost Optimization Curve ($500 FN vs $5 FP)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/05_cost_threshold_curve.png", dpi=150)
plt.close()

test_probs = best_pipe.predict_proba(X_test)[:, 1]
default_preds = (test_probs >= 0.50).astype(int)
opt_preds = (test_probs >= optimal_threshold).astype(int)

tn_d, fp_d, fn_d, tp_d = confusion_matrix(y_test, default_preds).ravel()
tn_o, fp_o, fn_o, tp_o = confusion_matrix(y_test, opt_preds).ravel()
cost_default = fn_d * COST_FN + fp_d * COST_FP
cost_opt = fn_o * COST_FN + fp_o * COST_FP

print(f"Optimal Threshold: {optimal_threshold:.2f} (vs Default 0.50)")
print(f"Default (0.50) -> TP: {tp_d:,}, FN: {fn_d:,}, FP: {fp_d:,} | Total Cost: ${cost_default:,.0f}")
print(f"Optimal ({optimal_threshold:.2f}) -> TP: {tp_o:,}, FN: {fn_o:,}, FP: {fp_o:,} | Total Cost: ${cost_opt:,.0f} (Saved: ${cost_default - cost_opt:,.0f})")

# ---------------------------------------------------------
# 4. SHAP Explainability (Global + Specific FN & FP Cases)
# ---------------------------------------------------------
print("\n[4/7] Computing SHAP Explanations (Global, False Negative & False Positive)...")
hgb_clf = best_pipe.named_steps["clf"]
explainer = shap.TreeExplainer(hgb_clf)

rng = np.random.default_rng(RANDOM_SEED)
sample_idx = rng.choice(len(X_test), size=2000, replace=False)
X_shap_sample = X_test.iloc[sample_idx]
shap_values_sample = explainer.shap_values(X_shap_sample)

plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values_sample, X_shap_sample, plot_type="bar", show=False, max_display=12)
plt.title("Global Feature Importance (Mean |SHAP Value|)")
plt.tight_layout()
plt.savefig("outputs/06_shap_global_importance.png", dpi=150)
plt.close()

fn_indices = np.where((y_test == 1) & (opt_preds == 0))[0]
fp_indices = np.where((y_test == 0) & (opt_preds == 1))[0]
fn_idx = int(fn_indices[0])
fp_idx = int(fp_indices[0])

def save_local_shap_plot(idx: int, title: str, out_path: str):
    row_df = X_test.iloc[[idx]]
    sv = explainer.shap_values(row_df)[0]
    contrib = pd.Series(sv, index=FEATURE_COLUMNS)
    top_contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:10])[::-1]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in top_contrib.values]
    plt.figure(figsize=(8.5, 4.5))
    plt.barh(top_contrib.index, top_contrib.values, color=colors)
    plt.axvline(0, color="#334155", lw=1)
    plt.xlabel("SHAP Impact (+ pushes Phishing, - pushes Legitimate)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

fn_url = urls_test[fn_idx]
fp_url = urls_test[fp_idx]
fn_prob = test_probs[fn_idx]
fp_prob = test_probs[fp_idx]

save_local_shap_plot(fn_idx, f"False Negative SHAP Analysis (Score={fn_prob:.3f})\nURL: {fn_url[:65]}", "outputs/07_shap_false_negative.png")
save_local_shap_plot(fp_idx, f"False Positive SHAP Analysis (Score={fp_prob:.3f})\nURL: {fp_url[:65]}", "outputs/08_shap_false_positive.png")

# ---------------------------------------------------------
# 5. Balanced Adversarial Evasion + Benign Subpath Hardening
# ---------------------------------------------------------
print("\n[5/7] Running Adversarial URL Evasion & Benign-Subpath Hardening...")
def obfuscate_phishing_url(url: str) -> str:
    u = str(url).strip()
    parsed = urlparse(u if "://" in u else "http://" + u)
    host = parsed.netloc if parsed.netloc else "secure-auth-portal.xyz"
    return f"https://www.support-portal.{host}/en-us/help/privacy-policy/about/index.html?utm_source=bing&ref=home"

BENIGN_SUBPATHS = [
    "/en/personal", "/ar/retail/accounts", "/about-us", "/contact",
    "/services/cards", "/en-us/security-center", "/help/faq", "/products"
]

def augment_benign_url(url: str, idx: int) -> str:
    u = str(url).strip().rstrip("/")
    return u + BENIGN_SUBPATHS[idx % len(BENIGN_SUBPATHS)]

phish_test_urls = urls_test[y_test == 1][:2000]
evasion_urls = [obfuscate_phishing_url(u) for u in phish_test_urls]
X_evasion = extract_features_df(evasion_urls)

clean_recall = recall_score(np.ones(len(phish_test_urls)), (best_pipe.predict_proba(extract_features_df(phish_test_urls))[:, 1] >= optimal_threshold).astype(int))
evasion_recall_before = recall_score(np.ones(len(evasion_urls)), (best_pipe.predict_proba(X_evasion)[:, 1] >= optimal_threshold).astype(int))

phish_train_urls = urls_train[y_train == 1]
legit_train_urls = urls_train[y_train == 0]

aug_phish_sample = rng.choice(phish_train_urls, size=int(len(phish_train_urls) * 0.15), replace=False)
aug_legit_sample = rng.choice(legit_train_urls, size=int(len(legit_train_urls) * 0.15), replace=False)

X_aug_phish = extract_features_df([obfuscate_phishing_url(u) for u in aug_phish_sample])
X_aug_legit = extract_features_df([augment_benign_url(u, i) for i, u in enumerate(aug_legit_sample)])

X_train_hardened = pd.concat([X_train, X_aug_phish, X_aug_legit], ignore_index=True)
y_train_hardened = np.concatenate([
    y_train,
    np.ones(len(X_aug_phish), dtype=int),
    np.zeros(len(X_aug_legit), dtype=int)
])

base_hardened = HistGradientBoostingClassifier(
    max_iter=220, learning_rate=0.07, max_leaf_nodes=45,
    min_samples_leaf=25, l2_regularization=2.5, random_state=RANDOM_SEED
)
base_hardened.fit(X_train_hardened, y_train_hardened)

calibrated_model = CalibratedClassifierCV(base_hardened, method="sigmoid", cv=3)
calibrated_model.fit(X_train_hardened, y_train_hardened)

evasion_recall_after = recall_score(np.ones(len(evasion_urls)), (calibrated_model.predict_proba(X_evasion)[:, 1] >= optimal_threshold).astype(int))
clean_f1_hardened = f1_score(y_test, (calibrated_model.predict_proba(X_test)[:, 1] >= optimal_threshold).astype(int))

print(f"Clean Phishing Recall (Standard Model)   : {clean_recall:.4f}")
print(f"Under URL Obfuscation (Before Hardening) : {evasion_recall_before:.4f}")
print(f"Under URL Obfuscation (After Hardening)  : {evasion_recall_after:.4f}")
print(f"Clean Test Set F1 (Calibrated Hardened)  : {clean_f1_hardened:.4f}")

sanity_urls = [
    "https://www.cibeg.com/en/personal",
    "https://www.nbe.com.eg/NBE/E/",
    "http://cib-eg-secure-login.verify-account.xyz/auth?id=9941",
    "https://www.support-portal.paypal-security-update.top/en-us/help/privacy/index.html?utm_source=bing"
]
print("\n=== REAL-WORLD BANKING URL SANITY CHECK ===")
for su, sp in zip(sanity_urls, calibrated_model.predict_proba(extract_features_df(sanity_urls))[:, 1]):
    print(f"  Risk: {sp*100:6.2f}% | {su}")

plt.figure(figsize=(7.5, 4.5))
bars = plt.bar(
    ["Clean Phishing\n(Standard Model)", "Obfuscated Evasion\n(Before Hardening)", "Obfuscated Evasion\n(After Hardening)"],
    [clean_recall * 100, evasion_recall_before * 100, evasion_recall_after * 100],
    color=["#0284c7", "#ef4444", "#22c55e"], width=0.55
)
plt.ylim(0, 108)
plt.ylabel("Phishing Detection Recall (%)")
plt.title("Adversarial Evasion Robustness: Before vs. After Hardening")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/09_adversarial_robustness.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Export Production Artifacts
# ---------------------------------------------------------
print("\n[6/7] Exporting Calibrated Hardened Model & SHAP Explainer to models/ ...")
hardened_explainer = shap.TreeExplainer(base_hardened)

artifact = {
    "model": calibrated_model,
    "tree_model": base_hardened,
    "explainer": hardened_explainer,
    "feature_columns": FEATURE_COLUMNS,
    "optimal_threshold": optimal_threshold,
    "cost_fn": COST_FN,
    "cost_fp": COST_FP,
    "model_name": "Calibrated Adversarially-Hardened HistGradientBoosting"
}
joblib.dump(artifact, "models/bankshield_phishing_model.joblib")

summary_metrics = {
    "optimal_threshold": optimal_threshold,
    "clean_recall": round(float(clean_recall), 4),
    "evasion_recall_before": round(float(evasion_recall_before), 4),
    "evasion_recall_after": round(float(evasion_recall_after), 4),
    "hardened_clean_f1": round(float(clean_f1_hardened), 4),
    "sample_fn_url": fn_url,
    "sample_fp_url": fp_url
}
with open("outputs/phase2_summary.json", "w") as f:
    json.dump(summary_metrics, f, indent=2)

print("[7/7] Phase 2 Upgraded Pipeline Completed Successfully!")
