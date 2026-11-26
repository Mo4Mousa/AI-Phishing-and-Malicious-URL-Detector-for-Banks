# Phase 1 Proposal: AI Phishing & Malicious URL Detector for Banks

**Course:** CET433 – Selected Topics in Cyber (Fall 2026)  
**Institution:** Elsewedy University of Technology (SUTech)  
**Supervisors:** Dr. Mariam Labib, Eng. Maryam Adel  
**Student:** Mohamed Mousa (ID: `230103970`) + Team Members  

## 1. Problem Statement & Market Case
- **Target Customer:** Retail Bank Fraud Prevention & Security Operations Center (SOC) Team.
- **Cost of the Threat:** Phishing links bypass reactive blocklists because attackers register new domains continuously. Each successful credential-harvesting incident costs a retail bank an assumed **$500** in direct fraud reimbursement and incident handling, compared to **$5** for Tier-1 analyst triage of a false alarm.
- **Why AI Helps:** Machine learning evaluates lexical structure and Shannon entropy of unseen URLs in milliseconds prior to user clicks, stopping zero-day phishing attacks proactively.
- **Upfront Success Metrics:**
  - **Technical Metrics:** Primary focus on **Recall** ($\ge 90\%$) on the Phishing class to prevent missed attacks, paired with **F1-Score** to minimize false-positive customer friction.
  - **Business Metric:** Estimated Fraud Loss Avoided (`TP × $500`) vs. Residual Fraud Loss (`FN × $500`) and False-Alarm Triage Cost (`FP × $5`).

## 2. Dataset & Leak-Free Methodology
- **Dataset:** PhiUSIIL Phishing URL Dataset (UCI ML Repository, ID: `967`), licensed under **CC BY 4.0** (`235,795` raw records -> `235,370` unique deduplicated URLs).
- **Anti-Leakage Pipeline:** Exact URL deduplication prior to splitting, stratified 80/20 train-test split (`188,296` train / `47,074` test, `random_state=42`) executed before fitting `StandardScaler` inside `sklearn.pipeline.Pipeline`, and an automated assertion confirming **0 overlapping URLs**.

## 3. Baseline Results & Phase 2 Plan
- **Phase 1 Baseline (`LogisticRegression`):** Precision `0.9991`, Recall `0.9863`, F1-Score `0.9927`, ROC-AUC `0.9965` (`$9,914,500` estimated fraud loss avoided on test set).
- **Phase 2 Roadmap:** Compare Random Forest, XGBoost, and LightGBM via 5-fold CV; calibrate decision thresholds for banking cost; explain False Negatives (`275`) and False Positives (`18`) with **SHAP**; execute an adversarial URL-obfuscation evasion test; deploy a live **Flask** URL-scoring demo.
- **Key Risks:** Dataset shortcut bias (over-reliance on `https://` or short root paths) and temporal drift in attacker URL patterns.
