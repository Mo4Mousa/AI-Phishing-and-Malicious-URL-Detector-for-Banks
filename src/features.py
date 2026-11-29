import math
import re
from urllib.parse import urlparse
import pandas as pd

SUSPICIOUS_KEYWORDS = (
    "login", "verify", "secure", "account", "update", "bank", "signin",
    "confirm", "wallet", "auth", "billing", "recover", "unlock", "webscr", "security"
)

TARGET_BRANDS = (
    "paypal", "apple", "microsoft", "google", "amazon", "netflix", "chase",
    "wellsfargo", "bankofamerica", "citibank", "hsbc", "barclays", "binance",
    "coinbase", "cib", "nbe", "qnb", "banquemisr", "instapay", "fawry"
)

RISKY_TLDS = {
    "xyz", "top", "club", "online", "site", "info", "tk", "ml", "ga", "cf",
    "gq", "buzz", "work", "click", "link", "support", "live", "icu", "vip"
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "cutt.ly", "rb.gy", "shorturl.at"
}

FEATURE_COLUMNS = [
    "url_length", "host_length", "query_length",
    "dots_in_host", "hyphens_in_host", "underscores_in_url", "num_at",
    "num_question", "num_equals", "num_ampersand", "num_percent",
    "subdomain_count", "deep_path_flag", "digit_ratio", "digits_in_host",
    "letter_ratio", "special_char_ratio", "is_https", "has_ip",
    "has_punycode", "is_shortener", "risky_tld", "suspicious_kw_count",
    "brand_spoofing_in_domain", "url_entropy", "host_entropy", "path_entropy"
]

FEATURE_EXPLANATIONS = {
    "is_https": ("Transport Security (HTTPS)", "Encrypted TLS connection reduces risk, though modern phishers also use free TLS.", "Unencrypted HTTP transport is a major red flag for credential theft."),
    "hyphens_in_host": ("Domain Hyphenation", "Clean single-token domain without deceptive hyphens.", "Multiple hyphens in domain/subdomain are commonly used to spoof legitimate brands."),
    "risky_tld": ("Top-Level Domain (TLD) Reputation", "Standard or regulated TLD (.com, .org, .eg, etc.).", "High-abuse cheap TLD (.xyz, .top, .tk, etc.) frequently used in disposable phishing kits."),
    "brand_spoofing_in_domain": ("Brand Impersonation Signal", "No deceptive brand-keyword stuffing detected in subdomains or hyphenated host.", "Trusted brand name embedded inside a hyphenated domain or subdomain to deceive users."),
    "suspicious_kw_count": ("Social-Engineering Lure Keywords", "No high-risk credential-harvesting keywords (login, verify, update) found.", "Contains urgent action/authentication keywords designed to trigger user panic."),
    "host_entropy": ("Hostname Shannon Entropy", "Natural, human-readable domain character distribution.", "High character randomness in hostname suggests algorithmically generated phishing domains."),
    "url_entropy": ("Full URL Shannon Entropy", "Balanced character distribution across the URL.", "Elevated randomness indicates encoded payloads, random tokens, or obfuscated paths."),
    "path_entropy": ("URL Path Entropy", "Clean or minimal path structure.", "High randomness in path segments often points to randomized phishing kit directories."),
    "subdomain_count": ("Subdomain Nesting Depth", "Standard root or www subdomain structure.", "Deeply nested subdomains used to push the real domain out of mobile browser view."),
    "digits_in_host": ("Numeric Characters in Hostname", "Domain name contains no suspicious numeric sequences.", "Digits embedded inside domain name often indicate auto-generated lookalike domains."),
    "digit_ratio": ("Overall URL Digit Density", "Low proportion of numeric characters.", "High ratio of numbers in URL suggests session IDs, IP masks, or generated URLs."),
    "has_ip": ("Raw IP Address Host", "Uses a registered domain name rather than a raw IP.", "Direct IPv4 address used instead of domain name to evade domain reputation checks."),
    "has_punycode": ("IDN Homograph (Punycode)", "Standard ASCII domain characters.", "Punycode (xn--) detected—potential homograph attack mimicking Latin letters."),
    "is_shortener": ("URL Shortener Service", "Direct destination URL (not masked by a redirector).", "Known URL shortener hides the true destination server from the user."),
    "dots_in_host": ("Hostname Dot Count", "Normal domain segmentation.", "Excessive dots in hostname indicate multi-level subdomain spoofing."),
    "url_length": ("Total URL Length", "Concise URL length typical of legitimate navigation.", "Abnormally long URL used to obscure the true host on smaller screens."),
    "host_length": ("Hostname Length", "Standard concise hostname length.", "Overly long hostname engineered to hide the registered apex domain."),
    "query_length": ("Query String Length", "Minimal or clean URL query parameters.", "Long query string carrying tracking tokens or pre-filled victim email parameters."),
    "deep_path_flag": ("Deep Directory Nesting", "Normal directory depth (<= 4 path levels).", "Deeply nested directory tree (> 4 levels) used to mimic complex enterprise portals."),
    "special_char_ratio": ("Special Symbol Density", "Normal punctuation and delimiter balance.", "Elevated density of special characters (@, %, =, &) indicating obfuscation."),
    "num_at": ("'@' Redirection Symbol", "No '@' credential-masking symbol present.", "Contains '@' symbol, which browsers interpret by ignoring everything before it."),
    "num_question": ("Query Delimiter Count", "Standard query structure.", "Multiple '?' delimiters indicating chained redirects or parameter injection."),
    "num_equals": ("Parameter Assignment Count", "Minimal parameter assignments.", "Multiple '=' key-value pairs typical of credential-harvesting redirect links."),
    "num_ampersand": ("Chained Parameter Count", "Minimal parameter chaining.", "Multiple '&' parameters often used to pass victim tracking identifiers."),
    "num_percent": ("URL Percent-Encoding", "No hex-encoded characters.", "Percent-encoded (%xx) characters used to evade keyword-based security filters."),
    "underscores_in_url": ("Underscore Usage", "No underscores in URL.", "Underscores used in paths/subdomains to mimic legitimate file structures."),
    "letter_ratio": ("Alphabetic Character Ratio", "Balanced alphabetic composition.", "Abnormal alphabetic ratio relative to symbols and digits.")
}

def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    probs = [text.count(c) / length for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)

def parse_url_parts(url: str) -> dict:
    u = str(url).strip()
    parsed = urlparse(u if "://" in u else "http://" + u)
    scheme = parsed.scheme.lower() if parsed.scheme else "http"
    host = parsed.netloc.lower().split(":")[0]
    path = parsed.path
    query = parsed.query
    host_parts = [p for p in host.split(".") if p]
    tld = host_parts[-1] if len(host_parts) >= 2 else ""
    registered_domain = ".".join(host_parts[-2:]) if len(host_parts) >= 2 else host
    subdomain = ".".join(host_parts[:-2]) if len(host_parts) > 2 else ""
    return {
        "scheme": scheme,
        "host": host,
        "subdomain": subdomain,
        "registered_domain": registered_domain,
        "tld": tld,
        "path": path,
        "query": query
    }

def extract_url_features(url: str) -> dict:
    u = str(url).strip()
    lower_u = u.lower()
    parts = parse_url_parts(u)
    host = parts["host"]
    path = parts["path"].lower()
    query = parts["query"].lower()
    subdomain_part = parts["subdomain"]
    reg_domain = parts["registered_domain"]
    tld = parts["tld"]

    host_parts = [p for p in host.split(".") if p]
    subdomain_count = max(len(host_parts) - 2, 0)
    path_segments = [s for s in path.split("/") if s]

    length = max(len(u), 1)
    num_digits = sum(c.isdigit() for c in u)
    num_letters = sum(c.isalpha() for c in u)
    num_special = length - num_digits - num_letters

    # Brand spoofing: brand keyword appears in subdomain OR inside a hyphenated multi-word domain
    brand_in_sub = any(b in subdomain_part for b in TARGET_BRANDS)
    brand_in_hyphen_reg = ("-" in reg_domain) and any(b in reg_domain for b in TARGET_BRANDS)
    brand_spoof = int(brand_in_sub or brand_in_hyphen_reg)

    return {
        "url_length": len(u),
        "host_length": len(host),
        "query_length": len(query),
        "dots_in_host": host.count("."),
        "hyphens_in_host": host.count("-"),
        "underscores_in_url": u.count("_"),
        "num_at": u.count("@"),
        "num_question": u.count("?"),
        "num_equals": u.count("="),
        "num_ampersand": u.count("&"),
        "num_percent": u.count("%"),
        "subdomain_count": subdomain_count,
        "deep_path_flag": int(len(path_segments) > 4),
        "digit_ratio": num_digits / length,
        "digits_in_host": sum(c.isdigit() for c in host),
        "letter_ratio": num_letters / length,
        "special_char_ratio": num_special / length,
        "is_https": int(lower_u.startswith("https://")),
        "has_ip": int(bool(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", host))),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(host in SHORTENERS),
        "risky_tld": int(tld in RISKY_TLDS),
        "suspicious_kw_count": sum(kw in lower_u for kw in SUSPICIOUS_KEYWORDS),
        "brand_spoofing_in_domain": brand_spoof,
        "url_entropy": shannon_entropy(u),
        "host_entropy": shannon_entropy(host),
        "path_entropy": shannon_entropy(path),
    }

def extract_features_df(urls) -> pd.DataFrame:
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
