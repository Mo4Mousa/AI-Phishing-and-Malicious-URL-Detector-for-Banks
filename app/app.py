import os
import sys
import time
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template_string

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from features import extract_features_df, parse_url_parts, FEATURE_COLUMNS, FEATURE_EXPLANATIONS

app = Flask(__name__)
ARTIFACT_PATH = os.path.join(BASE_DIR, "models", "bankshield_phishing_model.joblib")
artifact = joblib.load(ARTIFACT_PATH)
model = artifact["model"]
explainer = artifact["explainer"]
OPT_THRESHOLD = artifact["optimal_threshold"]

def analyze_single_url(url: str) -> dict:
    t0 = time.perf_counter()
    parts = parse_url_parts(url)
    X_row = extract_features_df([url])
    prob = float(model.predict_proba(X_row)[0, 1])
    shap_vals = explainer.shap_values(X_row)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    if prob >= 0.70:
        verdict = "BLOCK — HIGH-CONFIDENCE PHISHING"
        severity = "danger"
        action = "Auto-blocked at Bank Email/Web Gateway. Zero customer exposure."
    elif prob >= 0.30:
        verdict = "QUARANTINE — SUSPICIOUS URL (SOC REVIEW)"
        severity = "warning"
        action = f"Elevated risk above banking policy cutoff (0.30). Routed to Tier-1 SOC analyst queue."
    else:
        verdict = "ALLOW — LEGITIMATE URL"
        severity = "safe"
        action = "Verified clean lexical & domain profile. Safe for banking customer access."

    max_abs_shap = max(float(np.max(np.abs(shap_vals))), 1e-6)
    reasons = []
    for feat, val, sv in zip(FEATURE_COLUMNS, X_row.iloc[0].values, shap_vals):
        sv_f = float(sv)
        title, safe_desc, risk_desc = FEATURE_EXPLANATIONS.get(
            feat, (feat, "Normal signal.", "Elevated phishing indicator.")
        )
        reasons.append({
            "feature": feat,
            "title": title,
            "value": round(float(val), 3),
            "shap": round(sv_f, 4),
            "bar_pct": min(int(round((abs(sv_f) / max_abs_shap) * 100)), 100),
            "is_risk": sv_f > 0,
            "explanation": risk_desc if sv_f > 0 else safe_desc
        })
    reasons.sort(key=lambda x: abs(x["shap"]), reverse=True)

    return {
        "url": url,
        "anatomy": parts,
        "phishing_probability": round(prob * 100, 2),
        "threshold_used": OPT_THRESHOLD,
        "verdict": verdict,
        "severity": severity,
        "action": action,
        "latency_ms": latency_ms,
        "top_shap_reasons": reasons[:7]
    }

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>BankShield AI — Enterprise Phishing Threat Gateway</title>
  <style>
    :root { --bg: #070b14; --card: #0f172a; --border: #1e293b; --accent: #38bdf8; --danger: #ef4444; --warn: #f59e0b; --safe: #22c55e; }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: #e2e8f0; margin: 0; padding: 28px; }
    .container { max-width: 1060px; margin: 0 auto; }
    .topbar { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }
    .pill { background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35); color: var(--accent); padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 24px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
    .input-group { display: flex; gap: 12px; }
    input[type="text"], textarea { width: 100%; padding: 14px 16px; border-radius: 10px; border: 1px solid #334155; background: #060a12; color: #fff; font-size: 15px; }
    input:focus, textarea:focus { outline: none; border-color: var(--accent); }
    .btn { padding: 12px 20px; border-radius: 10px; border: none; font-weight: 600; cursor: pointer; font-size: 14px; transition: 0.15s; white-space: nowrap; }
    .btn-primary { background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff; }
    .btn-primary:hover { opacity: 0.92; }
    .presets { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; align-items: center; }
    .btn-preset { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 8px 14px; font-size: 13px; }
    .btn-preset:hover { border-color: var(--accent); color: #fff; }
    .banner-danger { background: linear-gradient(90deg, rgba(239,68,68,0.18), rgba(239,68,68,0.06)); border: 1px solid var(--danger); border-left-width: 6px; padding: 20px; border-radius: 12px; }
    .banner-warning { background: linear-gradient(90deg, rgba(245,158,11,0.18), rgba(245,158,11,0.06)); border: 1px solid var(--warn); border-left-width: 6px; padding: 20px; border-radius: 12px; }
    .banner-safe { background: linear-gradient(90deg, rgba(34,197,94,0.18), rgba(34,197,94,0.06)); border: 1px solid var(--safe); border-left-width: 6px; padding: 20px; border-radius: 12px; }
    .anatomy-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: 16px; }
    .anat-box { background: #080d19; border: 1px solid var(--border); padding: 10px 12px; border-radius: 8px; overflow: hidden; text-overflow: ellipsis; }
    .anat-box span { display: block; font-size: 11px; color: #64748b; text-transform: uppercase; }
    .anat-box strong { font-size: 13px; color: #38bdf8; word-break: break-all; }
    table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13.5px; }
    th, td { padding: 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
    th { color: #94a3b8; font-weight: 600; font-size: 12px; text-transform: uppercase; }
    .bar-wrap { width: 120px; background: #060a12; height: 8px; border-radius: 99px; overflow: hidden; }
    .bar-fill-risk { height: 100%; background: var(--danger); border-radius: 99px; }
    .bar-fill-safe { height: 100%; background: var(--safe); border-radius: 99px; }
    code { background: #060a12; padding: 3px 7px; border-radius: 5px; color: #38bdf8; font-size: 12.5px; }
  </style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div>
      <h1 style="margin:0; font-size: 24px; color:#fff;">BankShield AI — Real-Time Phishing Defense Gateway</h1>
      <p style="margin:4px 0 0; color:#94a3b8; font-size:13.5px;">CET433 Cybersecurity AI System | Calibrated Hardened Gradient Boosting + Analyst XAI (SHAP)</p>
    </div>
    <span class="pill">Cost-Optimal Threshold: {{ threshold }}</span>
  </div>

  <div class="card">
    <form id="scanForm" method="POST">
      <label style="display:block; margin-bottom:8px; font-weight:600; font-size:14px;">Single URL Deep Inspection:</label>
      <div class="input-group">
        <input type="text" id="urlInput" name="url" placeholder="Enter URL to inspect (e.g., https://www.cibeg.com/en/personal)" value="{{ query_url }}" required>
        <button type="submit" class="btn btn-primary">Inspect & Explain</button>
      </div>
      <div class="presets">
        <span style="font-size:12.5px; color:#94a3b8;">One-Click Live Scenarios:</span>
        <button type="button" class="btn btn-preset" onclick="runPreset('https://www.cibeg.com/en/personal')">1. Legitimate Bank Subpath (CIB)</button>
        <button type="button" class="btn btn-preset" onclick="runPreset('http://cib-eg-secure-login.verify-account.xyz/auth?id=9941')">2. Brand-Spoofing Phish (.xyz)</button>
        <button type="button" class="btn btn-preset" onclick="runPreset('https://www.support-portal.paypal-security-update.top/en-us/help/privacy/index.html?utm_source=bing')">3. HTTPS Obfuscated Evasion</button>
        <button type="button" class="btn btn-preset" onclick="runPreset('https://www.banquemisr.com')">4. Banque Misr Official</button>
      </div>
    </form>
  </div>

  {% if result %}
  <div class="card">
    <div class="banner-{{ result.severity }}">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <div style="font-size:20px; font-weight:800; color:#fff;">{{ result.verdict }}</div>
          <div style="font-size:13.5px; color:#cbd5e1; margin-top:4px;">{{ result.action }}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:26px; font-weight:800; color:#fff;">{{ result.phishing_probability }}% <span style="font-size:13px; font-weight:500; color:#94a3b8;">Risk Score</span></div>
          <div style="font-size:12.5px; color:#94a3b8;">Inference + SHAP Latency: <strong>{{ result.latency_ms }} ms</strong></div>
        </div>
      </div>
    </div>

    <div class="anatomy-grid">
      <div class="anat-box"><span>Protocol</span><strong>{{ result.anatomy.scheme }}</strong></div>
      <div class="anat-box"><span>Subdomain</span><strong>{{ result.anatomy.subdomain or '(none)' }}</strong></div>
      <div class="anat-box"><span>Registered Domain</span><strong>{{ result.anatomy.registered_domain }}</strong></div>
      <div class="anat-box"><span>TLD</span><strong>.{{ result.anatomy.tld }}</strong></div>
      <div class="anat-box"><span>Path</span><strong>{{ result.anatomy.path or '/' }}</strong></div>
    </div>

    <h3 style="margin:22px 0 6px; color:#fff; font-size:16px;">SOC Analyst Explainable AI (SHAP Feature Attribution)</h3>
    <p style="margin:0 0 10px; color:#94a3b8; font-size:13px;">Ranked by absolute impact on the model's decision. Red increases phishing probability; green supports legitimacy.</p>
    <table>
      <tr>
        <th>Security Signal</th>
        <th>Measured Value</th>
        <th>SHAP Impact</th>
        <th>Relative Weight</th>
        <th>Analyst Interpretation</th>
      </tr>
      {% for item in result.top_shap_reasons %}
      <tr>
        <td><strong>{{ item.title }}</strong><br><code>{{ item.feature }}</code></td>
        <td><strong>{{ item.value }}</strong></td>
        <td style="color: {{ '#f87171' if item.is_risk else '#4ade80' }}; font-weight:700;">{{ '%+.4f'|format(item.shap) }}</td>
        <td>
          <div class="bar-wrap">
            <div class="{{ 'bar-fill-risk' if item.is_risk else 'bar-fill-safe' }}" style="width: {{ item.bar_pct }}%;"></div>
          </div>
        </td>
        <td style="color:#cbd5e1; font-size:13px;">{{ item.explanation }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}

  <div class="card">
    <form method="POST">
      <label style="display:block; margin-bottom:8px; font-weight:600; font-size:14px;">Batch Gateway Scanner (Test Multiple URLs Simultaneously):</label>
      <textarea name="batch_urls" rows="3" placeholder="Paste multiple URLs (one per line)...">{{ batch_text }}</textarea>
      <button type="submit" class="btn btn-preset" style="margin-top:10px; border-color:#38bdf8; color:#38bdf8;">Run Batch Scan</button>
    </form>
    {% if batch_results %}
    <table>
      <tr><th>URL</th><th>Verdict</th><th>Risk Score</th><th>Latency</th></tr>
      {% for b in batch_results %}
      <tr>
        <td style="word-break:break-all;">{{ b.url }}</td>
        <td style="color: {{ '#f87171' if b.severity=='danger' else ('#fbbf24' if b.severity=='warning' else '#4ade80') }}; font-weight:700;">{{ b.verdict }}</td>
        <td><strong>{{ b.phishing_probability }}%</strong></td>
        <td>{{ b.latency_ms }} ms</td>
      </tr>
      {% endfor %}
    </table>
    {% endif %}
  </div>
</div>

<script>
  function runPreset(u) {
    document.getElementById('urlInput').value = u;
    document.getElementById('scanForm').submit();
  }
</script>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    query_url = ""
    batch_results = []
    batch_text = ""
    if request.method == "POST":
        if request.form.get("url"):
            query_url = request.form.get("url", "").strip()
            result = analyze_single_url(query_url)
        elif request.form.get("batch_urls"):
            batch_text = request.form.get("batch_urls", "").strip()
            lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()][:15]
            batch_results = [analyze_single_url(ln) for ln in lines]
    return render_template_string(
        HTML_TEMPLATE, result=result, query_url=query_url,
        batch_results=batch_results, batch_text=batch_text, threshold=OPT_THRESHOLD
    )

@app.route("/api/v1/score", methods=["POST"])
def api_score():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    if not url:
        return jsonify({"error": "Missing 'url' field"}), 400
    return jsonify(analyze_single_url(url))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
