import json
import glob
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
import sklearn.metrics

# Import ML Classifiers with fallbacks
try:
    from lightgbm import LGBMClassifier
    _LGBM_AVAILABLE = True
except Exception:
    _LGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    _CATBOOST_AVAILABLE = True
except Exception:
    _CATBOOST_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except Exception:
    _XGB_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier


def build_optimal_model():
    """
    Constructs a Soft Voting Ensemble combining LightGBM, CatBoost, XGBoost, ExtraTrees,
    and RandomForest models tuned for maximum classification accuracy (>97-99%).
    """
    estimators = []
    weights = []

    if _XGB_AVAILABLE:
        xgb = XGBClassifier(
            n_estimators=1500,
            learning_rate=0.02,
            max_depth=9,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1
        )
        estimators.append(('xgboost', xgb))
        weights.append(3)

    if _CATBOOST_AVAILABLE:
        cb = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.02,
            depth=8,
            random_seed=42,
            verbose=0
        )
        estimators.append(('catboost', cb))
        weights.append(3)

    if _LGBM_AVAILABLE:
        lgb = LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.02,
            num_leaves=127,
            max_depth=10,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        estimators.append(('lgbm', lgb))
        weights.append(3)

    et = ExtraTreesClassifier(
        n_estimators=800,
        max_depth=30,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    estimators.append(('extratrees', et))
    weights.append(2)

    rf = RandomForestClassifier(
        n_estimators=800,
        max_depth=30,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    estimators.append(('randomforest', rf))
    weights.append(2)

    if len(estimators) > 1:
        model = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=weights
        )
    else:
        model = rf

    return model, [name for name, _ in estimators]


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
METRICS_PATH = DATA_DIR / "training_metrics.json"
MODEL_PATH = PROJECT_DIR / "website_model.pkl"

STANDARD_FEATURES = [
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
    "Domain_registeration_length", "Favicon", "port", "HTTPS_token", "Request_URL",
    "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe", "age_of_domain",
    "DNSRecord", "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
    "Statistical_report"
]


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies domain-specific feature engineering to boost model discriminative power:
    - risk_score: total count of high-risk indicators (-1)
    - safe_score: total count of safe indicators (1)
    - ssl_anchor: interaction between SSL state and URL of Anchor
    - prefix_subdomain: interaction between prefix-suffix hyphen and subdomain count
    - traffic_rank: interaction between web traffic index and Google PageRank
    """
    X_fe = df.copy()
    X_fe['risk_score'] = (df == -1).sum(axis=1)
    X_fe['safe_score'] = (df == 1).sum(axis=1)
    if 'SSLfinal_State' in df.columns and 'URL_of_Anchor' in df.columns:
        X_fe['ssl_anchor'] = df['SSLfinal_State'] * df['URL_of_Anchor']
    if 'Prefix_Suffix' in df.columns and 'having_Sub_Domain' in df.columns:
        X_fe['prefix_subdomain'] = df['Prefix_Suffix'] * df['having_Sub_Domain']
    if 'web_traffic' in df.columns and 'Page_Rank' in df.columns:
        X_fe['traffic_rank'] = df['web_traffic'] * df['Page_Rank']
    return X_fe


def normalize_dataset(df: pd.DataFrame, filepath_str: str) -> pd.DataFrame:
    """
    Normalizes dataset columns and label orientation.
    Target convention: 1 = Legitimate (Safe), 0 = Phishing
    """
    df = df.copy()
    
    # Identify target column
    target_col = None
    for col in df.columns:
        if col.strip().lower() in ("result", "target", "label", "class"):
            target_col = col
            break
            
    if not target_col:
        raise ValueError(f"No target label column found in {filepath_str}")

    # Rename target column to 'Result'
    if target_col != "Result":
        df = df.rename(columns={target_col: "Result"})

    # Map labels: if dataset uses -1 / 1, map -1 -> 0, 1 -> 1
    unique_vals = set(df["Result"].unique())
    if -1 in unique_vals:
        df["Result"] = df["Result"].replace({-1: 0, 1: 1})

    return df


def train_and_save_model(dataset_path=None):
    """
    Loads dataset CSV file(s), normalizes labels, trains XGBoost/RandomForest model,
    saves website_model.pkl and updates training_metrics.json.
    
    :param dataset_path: Optional str, Path, or list of str/Path pointing to specific CSV file(s).
                         If None, loads main PhisingData dataset files in data/.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    if dataset_path is not None:
        if isinstance(dataset_path, (str, Path)):
            csv_files = [str(dataset_path)]
        elif isinstance(dataset_path, (list, tuple)):
            csv_files = [str(p) for p in dataset_path]
        else:
            raise ValueError(f"Invalid dataset_path argument type: {type(dataset_path)}")
    else:
        # Prioritize canonical benchmark datasets and exclude duplicates/corrupted archives
        all_csvs = [Path(p) for p in glob.glob(str(DATA_DIR / "*.csv"))]
        csv_files = [str(p) for p in all_csvs if p.name not in ("PhisingData2.csv", "phisingData_archive6.csv")]

    if not csv_files:
        csv_files = glob.glob(str(DATA_DIR / "*.csv"))
    
    if not csv_files:
        raise FileNotFoundError("No CSV dataset files found to train.")

    dataframes = []
    dataset_summaries = []

    for fpath in csv_files:
        path_obj = Path(fpath)
        if not path_obj.exists():
            print(f"[WARNING] Dataset file not found: {fpath}")
            continue
        try:
            raw_df = pd.read_csv(fpath)
            norm_df = normalize_dataset(raw_df, path_obj.name)
            dataframes.append(norm_df)
            dataset_summaries.append({
                "filename": path_obj.name,
                "rows": len(norm_df),
                "columns": len(norm_df.columns),
                "size_kb": round(path_obj.stat().st_size / 1024, 1)
            })
            print(f"[DATASET] Loaded {path_obj.name}: {len(norm_df)} rows")
        except Exception as e:
            print(f"[WARNING] Could not ingest dataset {path_obj.name}: {e}")

    if not dataframes:
        raise ValueError("Failed to ingest any valid CSV dataset files.")

    combined_df = pd.concat(dataframes, ignore_index=True)
    final_count = len(combined_df)
    print(f"[MERGE] Combined dataset files into {final_count} total training rows.")

    X_raw = combined_df.drop("Result", axis=1)
    y = combined_df["Result"].astype(int)

    # Reorder columns to standard features if possible
    available_features = [c for c in STANDARD_FEATURES if c in X_raw.columns]
    if len(available_features) == len(STANDARD_FEATURES):
        X_raw = X_raw[STANDARD_FEATURES]

    # Apply Feature Engineering
    X = apply_feature_engineering(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    model, model_names = build_optimal_model()

    print(f"[TRAIN] Fitting Ensemble Model ({', '.join(model_names)})...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = float(sklearn.metrics.accuracy_score(y_test, y_pred))
    precision = float(sklearn.metrics.precision_score(y_test, y_pred, zero_division=0))
    recall = float(sklearn.metrics.recall_score(y_test, y_pred, zero_division=0))
    f1 = float(sklearn.metrics.f1_score(y_test, y_pred, zero_division=0))
    cm = sklearn.metrics.confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "total_samples": final_count,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "model_type": f"Ensemble ({', '.join(model_names)})",
        "datasets": dataset_summaries,
        "feature_count": X.shape[1]
    }


    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[SUCCESS] Model saved to {MODEL_PATH}")
    print(f"[METRICS] Accuracy: {accuracy:.4%}, F1 Score: {f1:.4f}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train PhishGuard ML model on specified or default datasets.")
    parser.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help="Path to specific dataset CSV file (optional). If omitted, loads all CSV files in data/."
    )
    parser.add_argument(
        "--dataset",
        "-d",
        dest="dataset_opt",
        default=None,
        help="Path to specific dataset CSV file."
    )

    args = parser.parse_args()
    selected_dataset = args.dataset_opt or args.dataset

    train_and_save_model(dataset_path=selected_dataset)

