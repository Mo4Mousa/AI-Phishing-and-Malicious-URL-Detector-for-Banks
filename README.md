# AI Phishing and Malicious URL Detector for Banks (CET433)

**Institution:** Elsewedy University of Technology (SUTech) — Network and Cybersecurity Technology Program  
**Course:** CET433 – Selected Topics in Cyber (Fall 2026)  
**Instructors:** Dr. Mariam Labib, Eng. Maryam Adel  

## Team Members
- **Mohamed Mousa** (ID: `230103970`) — Data Pipeline, Feature Engineering & Baseline Modeling
- *(أضف أسماء باقي أعضاء التيم الـ 3-4 وأرقامهم الجامعية وأدوارهم هنا)*

## Dataset & License
- **Source:** PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, ID: 967)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Usage:** Only raw URL strings and ground-truth labels are extracted; all lexical and entropy features are engineered from scratch inside a leak-free `scikit-learn` Pipeline.

## How to Run Phase 1
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/phase1_baseline.py


ودلوقتي أنشئ ملف الـ **One-Page Proposal** المطلوب في Phase 1[span_5](start_span)[span_5](end_span):

```bash
cat << 'EOF' > proposal/Phase1_Proposal.md
# Phase 1 Proposal: AI Phishing & Malicious URL Detector for Banks

**Course:** CET433 – Selected Topics in Cyber | **University:** Elsewedy University of Technology (SUTech)  
**Supervisors:** Dr. Mariam Labib, Eng. Maryam Adel  
**Student:** Mohamed Mousa (ID: 230103970) + Team Members

## 1. Problem Statement & Market Case
- **Target Customer:** Retail Bank Fraud Prevention & Security Operations Center (SOC) Team[span_6](start_span)[span_6](end_span).
- **Cost of the Threat:** Phishing URLs bypass traditional signature blocklists because attackers generate fresh domains daily[span_7](start_span)[span_7](end_span). Each successful credential-harvesting attack costs a retail bank an average of **$500** in direct fraud reimbursement, account recovery, and Tier-1 SOC/call-center triage overhead.
- **Why AI Helps:** Machine learning evaluates structural, lexical, and entropy patterns of an unseen URL in milliseconds before a customer clicks or submits credentials, stopping zero-day phishing links without waiting for blocklist updates[span_8](start_span)[span_8](end_span).
- **Upfront Success Metrics:**
  - **Technical Primary Metrics:** High **Recall** ($\ge 90\%$) on the Phishing class to minimize missed attacks, paired with **F1-Score** to control False Positives so legitimate banking/merchant links are not blocked[span_9](start_span)[span_9](end_span)[span_10](start_span)[span_10](end_span).
  - **Business Metric:** Estimated monthly fraud loss avoided based on detected phishing attempts at $500 per prevented breach[span_11](start_span)[span_11](end_span).

## 2. Dataset & Leak-Free Methodology
- **Dataset:** PhiUSIIL Phishing URL Dataset (UCI ML Repository, ID 967), licensed under **CC BY 4.0** (235,795 raw URLs).
- **Anti-Leakage Controls:** Exact URL deduplication before splitting, stratified 80/20 train-test split (`random_state=42`) executed prior to any scaling/fitting, and an automated assertion verifying zero URL overlap between training and testing sets[span_12](start_span)[span_12](end_span).

## 3. Phase 2 Roadmap & Key Risks
- **Phase 2 Plan:** Compare tuned Random Forest, XGBoost, and LightGBM via 5-fold CV; calibrate decision threshold for banking false-positive tolerance; generate SHAP explanations for False Negatives/Positives; run an obfuscated-URL evasion test; deploy a live Flask URL-scoring demo[span_13](start_span)[span_13](end_span)[span_14](start_span)[span_14](end_span).
- **Key Risks:** Attackers using free HTTPS certificates and URL shorteners/subdomains (adversarial obfuscation) and temporal drift in newly registered TLDs[span_15](start_span)[span_15](end_span).
