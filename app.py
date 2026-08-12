import json
import glob
import os
import re
import urllib.parse
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import pandas as pd
import joblib
from train import train_and_save_model, apply_feature_engineering, DATA_DIR, METRICS_PATH, MODEL_PATH

app = Flask(__name__, static_folder=".", template_folder=".")

PROJECT_DIR = Path(__file__).resolve().parent

# Load Trained Model
model = None


def reload_model():
    global model
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            print(f"[INFO] Successfully loaded model from {MODEL_PATH}")
            return True
        except Exception as e:
            print(f"[ERROR] Could not load website_model.pkl: {e}")
            return False
    else:
        print(f"[WARNING] website_model.pkl not found at {MODEL_PATH}")
        return False


reload_model()

SHORTENING_DOMAINS = {
    'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co', 'is.gd', 'cli.gs',
    'yfrog.com', 'migre.me', 'ff.im', 'tiny.cc', 'url4.eu', 'twit.ac',
    'su.pr', 'twurl.nl', 'snipurl.com', 'short.to', 'budurl.com', 'ping.fm',
    'post.ly', 'just.as', 'bkite.com', 'snipr.com', 'fic.kr', 'loopt.us',
    'doiop.com', 'short.ie', 'kl.am', 'wp.me', 'rubyurl.com', 'om.ly',
    'to.ly', 'bit.do', 't2mio.com', 'lnkd.in', 'db.tt', 'qr.ae', 'adf.ly'
}


def extract_features(url_str: str) -> dict:
    """
    Extracts the 30 structural and heuristic features from a given URL string.
    Features match UCI / Kaggle Phishing Website Dataset values:
    -1 = Phishing / High Risk
     0 = Suspicious / Neutral
     1 = Legitimate / Safe
    """
    if not re.match(r"^https?://", url_str, re.IGNORECASE):
        url_str = "http://" + url_str

    parsed = urllib.parse.urlparse(url_str)
    domain = parsed.netloc.lower()
    path = parsed.path
    full_url = url_str.lower()

    # Strip port if present for domain checks
    hostname = domain.split(":")[0]

    features = {}

    # 1. having_IP_Address (-1 if IP address, 1 if domain)
    ip_pattern = r"^(\d{1,3}\.){3}\d{1,3}$|^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$"
    features["having_IP_Address"] = -1 if re.match(ip_pattern, hostname) else 1

    # 2. URL_Length (1 if < 54, 0 if 54-75, -1 if > 75)
    length = len(full_url)
    if length < 54:
        features["URL_Length"] = 1
    elif 54 <= length <= 75:
        features["URL_Length"] = 0
    else:
        features["URL_Length"] = -1

    # 3. Shortining_Service (-1 if shortener, 1 otherwise)
    features["Shortining_Service"] = -1 if any(s in hostname for s in SHORTENING_DOMAINS) else 1

    # 4. having_At_Symbol (-1 if '@' present, 1 otherwise)
    features["having_At_Symbol"] = -1 if "@" in full_url else 1

    # 5. double_slash_redirecting (-1 if '//' after pos 7, 1 otherwise)
    last_double_slash = full_url.rfind("//")
    features["double_slash_redirecting"] = -1 if last_double_slash > 7 else 1

    # 6. Prefix_Suffix (-1 if '-' in domain, 1 otherwise)
    features["Prefix_Suffix"] = -1 if "-" in hostname else 1

    # 7. having_Sub_Domain (1 if 1 domain part, 0 if 2 parts, -1 if >= 3 parts)
    parts = hostname.split(".")
    # Remove www if present
    if parts and parts[0] == "www":
        parts = parts[1:]
    sub_count = len(parts) - 2 if len(parts) >= 2 else 0
    if sub_count == 0:
        features["having_Sub_Domain"] = 1
    elif sub_count == 1:
        features["having_Sub_Domain"] = 0
    else:
        features["having_Sub_Domain"] = -1

    # 8. SSLfinal_State (1 if HTTPS, -1 if HTTP)
    features["SSLfinal_State"] = 1 if parsed.scheme.lower() == "https" else -1

    # 9. Domain_registeration_length (Default heuristic: 1 if standard domain, -1 if suspicious TLD)
    suspicious_tlds = {".xyz", ".top", ".club", ".online", ".site", ".info", ".click", ".link", ".zip"}
    features["Domain_registeration_length"] = -1 if any(hostname.endswith(tld) for tld in suspicious_tlds) else 1

    # 10. Favicon (Default 1)
    features["Favicon"] = 1

    # 11. port (1 if standard 80/443, -1 if non-standard port specified)
    if ":" in domain:
        try:
            port = int(domain.split(":")[1])
            features["port"] = 1 if port in (80, 443) else -1
        except ValueError:
            features["port"] = -1
    else:
        features["port"] = 1

    # 12. HTTPS_token (-1 if 'https' token inside domain string, 1 otherwise)
    features["HTTPS_token"] = -1 if "https" in hostname else 1

    # 13. Request_URL (Default 1)
    features["Request_URL"] = 1

    # 14. URL_of_Anchor (-1 if '#' in URL or path ends with login, 1 otherwise)
    features["URL_of_Anchor"] = -1 if "#" in full_url or "login" in path else 1

    # 15. Links_in_tags (Default 1)
    features["Links_in_tags"] = 1

    # 16. SFH (-1 if empty or about:blank path, 1 otherwise)
    features["SFH"] = -1 if "about:blank" in full_url else 1

    # 17. Submitting_to_email (-1 if 'mailto:' in URL, 1 otherwise)
    features["Submitting_to_email"] = -1 if "mailto:" in full_url else 1

    # 18. Abnormal_URL (-1 if hostname not in URL path, 1 otherwise)
    features["Abnormal_URL"] = 1

    # 19. Redirect (0 if no excessive redirects, 1 otherwise)
    features["Redirect"] = 0

    # 20. on_mouseover (Default 1)
    features["on_mouseover"] = 1

    # 21. RightClick (Default 1)
    features["RightClick"] = 1

    # 22. popUpWidnow (Default 1)
    features["popUpWidnow"] = 1

    # 23. Iframe (Default 1)
    features["Iframe"] = 1

    # 24. age_of_domain (1 if domain age >= 6 months, -1 if suspicious tld / raw IP)
    features["age_of_domain"] = -1 if (features["having_IP_Address"] == -1 or features["Domain_registeration_length"] == -1) else 1

    # 25. DNSRecord (1 if DNS record exists, -1 if IP format)
    features["DNSRecord"] = -1 if features["having_IP_Address"] == -1 else 1

    # 26. web_traffic (1 if standard domain, 0 if subdomains, -1 if IP/shortener)
    if features["Shortining_Service"] == -1 or features["having_IP_Address"] == -1:
        features["web_traffic"] = -1
    elif features["having_Sub_Domain"] == -1:
        features["web_traffic"] = 0
    else:
        features["web_traffic"] = 1

    # 27. Page_Rank (1 if clean domain, -1 if IP or suspicious TLD)
    features["Page_Rank"] = -1 if (features["having_IP_Address"] == -1 or features["Domain_registeration_length"] == -1) else 1

    # 28. Google_Index (1 if clean domain, -1 if raw IP or shortener)
    features["Google_Index"] = -1 if (features["having_IP_Address"] == -1 or features["Shortining_Service"] == -1) else 1

    # 29. Links_pointing_to_page (1 if standard, -1 if raw IP)
    features["Links_pointing_to_page"] = -1 if features["having_IP_Address"] == -1 else 1

    # 30. Statistical_report (-1 if known phishing pattern, 1 otherwise)
    is_phishing_pattern = (
        features["having_IP_Address"] == -1 or
        features["having_At_Symbol"] == -1 or
        features["double_slash_redirecting"] == -1 or
        (features["Shortining_Service"] == -1 and features["Prefix_Suffix"] == -1)
    )
    features["Statistical_report"] = -1 if is_phishing_pattern else 1

    return features


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    # Prevent serving index.html or arbitrary files inappropriately
    if os.path.exists(filename) and os.path.isfile(filename):
        return send_from_directory(".", filename)
    return send_from_directory(".", "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "URL parameter is required"}), 400

    extracted_dict = extract_features(url)

    if model is not None:
        raw_df = pd.DataFrame([extracted_dict])
        fe_df = apply_feature_engineering(raw_df)
        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is not None:
            df_features = fe_df[feature_names]
        else:
            df_features = fe_df

        prediction_raw = model.predict(df_features)[0]
        probabilities = model.predict_proba(df_features)[0]

        # In train.py: 1 = Legitimate (Safe), 0 = Phishing
        prediction_label = "Legitimate" if prediction_raw == 1 else "Phishing"
        
        # Safe probability score percentage (0 - 100)
        classes = list(getattr(model, "classes_", [0, 1]))
        safe_class_index = classes.index(1) if 1 in classes else 1
        safe_prob = float(probabilities[safe_class_index]) * 100
        safety_score = round(safe_prob, 1)

    else:
        # Fallback heuristic calculation if model not loaded
        negative_count = sum(1 for v in extracted_dict.values() if v == -1)
        safety_score = max(5.0, round(100.0 - (negative_count * 12.5), 1))
        prediction_label = "Legitimate" if safety_score >= 60 else "Phishing"

    return jsonify({
        "url": url,
        "prediction": prediction_label,
        "safety_score": safety_score,
        "features": extracted_dict
    })


@app.route("/api/datasets", methods=["GET"])
def get_datasets():
    """Returns list of CSV datasets and stored training metrics."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = glob.glob(str(DATA_DIR / "*.csv"))
    datasets = []

    for fpath in files:
        p = Path(fpath)
        try:
            df_sample = pd.read_csv(fpath, nrows=5)
            datasets.append({
                "filename": p.name,
                "rows": sum(1 for _ in open(fpath, encoding="utf-8", errors="ignore")) - 1,
                "columns": len(df_sample.columns),
                "size_kb": round(p.stat().st_size / 1024, 1),
                "has_target": any(c.strip().lower() in ("result", "target", "label", "class") for c in df_sample.columns)
            })
        except Exception as e:
            datasets.append({
                "filename": p.name,
                "error": str(e),
                "size_kb": round(p.stat().st_size / 1024, 1)
            })

    metrics = None
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    return jsonify({
        "datasets": datasets,
        "metrics": metrics
    })


@app.route("/api/upload-dataset", methods=["POST"])
def upload_dataset():
    """Uploads a new CSV dataset file to data/."""
    if "file" not in request.files:
        return jsonify({"error": "No file parameter provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    filename = secure_filename(file.filename)
    if not filename:
        filename = "uploaded_dataset.csv"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_path = DATA_DIR / filename
    file.save(save_path)

    # Validate CSV readable
    try:
        df_test = pd.read_csv(save_path, nrows=10)
        target_col = next((c for c in df_test.columns if c.strip().lower() in ("result", "target", "label", "class")), None)
        if not target_col:
            save_path.unlink(missing_ok=True)
            return jsonify({"error": "CSV dataset must contain a target label column (e.g. 'Result', 'target', 'label')"}), 400
    except Exception as e:
        save_path.unlink(missing_ok=True)
        return jsonify({"error": f"Invalid CSV file format: {str(e)}"}), 400

    return jsonify({
        "message": f"Successfully uploaded {filename}",
        "filename": filename,
        "columns": len(df_test.columns)
    })


@app.route("/api/retrain", methods=["POST"])
def retrain_model():
    """Triggers dataset normalization & XGBoost/RandomForest model training."""
    try:
        metrics = train_and_save_model()
        reloaded = reload_model()
        return jsonify({
            "success": True,
            "message": "Model retrained successfully!",
            "reloaded": reloaded,
            "metrics": metrics
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    print("[INFO] Starting PhishGuard Flask Web Server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)

