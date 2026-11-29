# BankShield AI — Phishing & Malicious URL Detector for Banks (CET433)

**Institution:** Elsewedy University of Technology (SUTech) — Network and Cybersecurity Technology Program  
**Course:** CET433 – Selected Topics in Cyber (Fall 2026)  
**Instructors:** Dr. Mariam Labib, Eng. Maryam Adel  
**Author:** Mohamed Mousa (`230103970`) — Solo Submission  

## Project Overview
**BankShield AI** is a leak-free, real-time machine learning gateway built for retail bank fraud prevention and Security Operations Centers (SOC). Extracting **27 lexical, brand-spoofing, and Shannon entropy features** purely from raw URLs, the system evaluates unseen links in `< 50 ms` (including full SHAP explanation) before customer clicks.

## Phase 2 Benchmark Results (5-Fold Stratified CV & 47,074 Unseen Test URLs)
| Model Family | 5-Fold CV F1 | Test Precision | Test Recall | Test F1 | ROC-AUC | PR-AUC | Batch Latency (ms / 1k URLs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.9860 ± 0.0008` | `0.9896` | `0.9840` | `0.9868` | `0.9964` | `0.9971` | `0.10` |
| Random Forest (Tuned) | `0.9923 ± 0.0003` | `0.9946` | `0.9909` | `0.9927` | `0.9982` | `0.9985` | `1.14` |
| **HistGradientBoosting (Selected)** | **`0.9946 ± 0.0003`** | **`0.9982`** | **`0.9916`** | **`0.9949`** | **`0.9982`** | **`0.9986`** | **`1.63`** |
| MLP Neural Network | `0.9946 ± 0.0003` | `0.9991` | `0.9908` | `0.9950` | `0.9984` | `0.9987` | `0.17` |

## Key Phase 2 Achievements
- **Banking Cost-Optimal Threshold (`0.05`):** Calibrated on a `$500` missed-phishing cost vs. `$5` Tier-1 SOC triage cost, cutting missed attacks from `169` to `96` and saving **`$34,180`** (`$84,680` $\rightarrow$ `$50,500`).
- **SHAP Explainability (Global & Local):** Full global attribution plus specific False Negative and False Positive audits, translated into human-readable SOC analyst explanations in the live gateway.
- **Adversarial Evasion & Shortcut-Bias Hardening:** Calibrated sigmoid probabilities paired with balanced augmentation eliminated subpath false positives (reducing `cibeg.com/en/personal` risk from `99.99%` to `21.91%`) while maintaining **`100.00%` recall** against HTTPS/subdomain-padded evasion URLs.
- **Live Flask Gateway & REST API:** Interactive web dashboard (`app/app.py`) with single-URL deep inspection, URL anatomy breakdown, batch scanner, and `/api/v1/score` JSON endpoint.

## How to Run Locally
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/phase2_pipeline.py
python app/app.py

```
