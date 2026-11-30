"""Shared data validation, MongoDB connection, timezone, and ML utilities for NusaInsight.

Centralizes server-side secret reading, cached MongoDB Atlas access, consistent
UTC/UTC+7 timestamps, reusable dataset quality/outlier validation, leakage-free
scikit-learn preprocessing pipelines, and community sentiment/admin helpers.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DB_DEFAULT = "datasphere"
WIB_TZ = timezone(timedelta(hours=7))


# ---------------------------------------------------------------------------
# Model & Dataset Registries (Single Source of Truth)
# ---------------------------------------------------------------------------
MODEL_CATALOG: dict[str, list[str]] = {
    "Regression": [
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression",
        "Decision Tree",
        "Random Forest",
    ],
    "Classification": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
    ],
    "Clustering": [
        "K-Means",
    ],
    "Deep Learning (ANN)": [
        "Neural Network (MLP Classifier)",
        "Neural Network (MLP Regressor)",
    ],
}

RETRAINING_MODEL_CATALOG: dict[str, list[str]] = {
    "Regression": [
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression",
        "Decision Tree",
        "Random Forest",
        "Neural Network (MLP Regressor)",
    ],
    "Classification": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Neural Network (MLP Classifier)",
    ],
    "Clustering": [
        "K-Means",
    ],
}


def get_algorithm_counts() -> tuple[int, int]:
    """Return (total task-model options, unique algorithm families)."""
    total_choices = sum(len(models) for models in MODEL_CATALOG.values())
    unique_algorithms = len({m for models in MODEL_CATALOG.values() for m in models})
    return total_choices, unique_algorithms


BUILTIN_DATASET_METADATA: list[dict[str, Any]] = [
    {
        "name": "Breast Cancer",
        "provider": "scikit-learn (University of Wisconsin Diagnostic Dataset)",
        "source_url": "https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset",
        "category": "Static / Benchmark",
        "task": "Classification",
        "records": 569,
        "features": 30,
        "target": "Diagnosis (malignant / benign)",
        "period": "1995 (original UCI publication)",
        "update_frequency": "Static (bundled in scikit-learn)",
        "collection_method": "sklearn.datasets.load_breast_cancer()",
        "dl_suitable": True,
        "dl_reason": "569 records with 30 continuous numeric features and a clean binary target.",
    },
    {
        "name": "Iris",
        "provider": "scikit-learn (R.A. Fisher, 1936 / UCI ID 53)",
        "source_url": "https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset",
        "category": "Static / Benchmark",
        "task": "Classification / Clustering",
        "records": 150,
        "features": 4,
        "target": "Species (setosa / versicolor / virginica)",
        "period": "1936",
        "update_frequency": "Static (bundled in scikit-learn)",
        "collection_method": "sklearn.datasets.load_iris()",
        "dl_suitable": False,
        "dl_reason": "Excluded: only 150 records (too small for multi-layer neural network splits).",
    },
    {
        "name": "Diabetes",
        "provider": "scikit-learn (Bradley Efron et al., 2004)",
        "source_url": "https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset",
        "category": "Static / Benchmark",
        "task": "Regression",
        "records": 442,
        "features": 10,
        "target": "Quantitative disease progression score",
        "period": "2004",
        "update_frequency": "Static (bundled in scikit-learn)",
        "collection_method": "sklearn.datasets.load_diabetes()",
        "dl_suitable": False,
        "dl_reason": "Excluded: 442 records is small; regularized linear models are more reliable.",
    },
    {
        "name": "California Housing",
        "provider": "scikit-learn / StatLib (1990 US Census)",
        "source_url": "https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset",
        "category": "Historical",
        "task": "Regression",
        "records": 20640,
        "features": 8,
        "target": "MedHouseVal (median house value in $100,000s)",
        "period": "1990 US Census",
        "update_frequency": "Historical (downloaded & cached via scikit-learn)",
        "collection_method": "sklearn.datasets.fetch_california_housing()",
        "dl_suitable": True,
        "dl_reason": "20,640 records with 8 continuous numeric features for neural regression.",
    },
    {
        "name": "Wine (UCI)",
        "provider": "UCI Machine Learning Repository (ID 109)",
        "source_url": "https://archive.ics.uci.edu/dataset/109/wine",
        "category": "Historical / Benchmark",
        "task": "Classification / Clustering",
        "records": 178,
        "features": 13,
        "target": "Class (3 Italian wine cultivars)",
        "period": "1991",
        "update_frequency": "Static (fetched via ucimlrepo API)",
        "collection_method": "ucimlrepo.fetch_ucirepo(id=109)",
        "dl_suitable": False,
        "dl_reason": "Excluded: only 178 records (insufficient samples for neural network validation).",
    },
    {
        "name": "Wine Quality (UCI)",
        "provider": "UCI Machine Learning Repository (ID 186)",
        "source_url": "https://archive.ics.uci.edu/dataset/186/wine+quality",
        "category": "Historical",
        "task": "Regression",
        "records": 6497,
        "features": 11,
        "target": "Quality (numeric score 3–9)",
        "period": "2009 (Cortez et al., Vinho Verde Portugal)",
        "update_frequency": "Static (fetched via ucimlrepo API)",
        "collection_method": "ucimlrepo.fetch_ucirepo(id=186)",
        "dl_suitable": True,
        "dl_reason": "6,497 records with 11 physicochemical numeric features for neural regression.",
    },
    {
        "name": "Heart Disease (UCI)",
        "provider": "UCI Machine Learning Repository (ID 45 — Cleveland)",
        "source_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "category": "Historical",
        "task": "Classification",
        "records": 303,
        "features": 13,
        "target": "Binary: No disease (num=0) vs Heart disease (num>0)",
        "period": "1988 (Cleveland Clinic Foundation)",
        "update_frequency": "Static (fetched via ucimlrepo API)",
        "collection_method": "ucimlrepo.fetch_ucirepo(id=45)",
        "dl_suitable": False,
        "dl_reason": "Excluded: 303 clinical records is too small for stable neural generalization.",
    },
    {
        "name": "Bank Marketing (UCI)",
        "provider": "UCI Machine Learning Repository (ID 222)",
        "source_url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "category": "Historical",
        "task": "Classification",
        "records": 45211,
        "features": 16,
        "target": "y (yes / no term deposit subscription)",
        "period": "2008–2010 (Portuguese banking campaign)",
        "update_frequency": "Static (fetched via ucimlrepo API)",
        "collection_method": "ucimlrepo.fetch_ucirepo(id=222)",
        "dl_suitable": True,
        "dl_reason": "45,211 records with mixed numeric and categorical features for neural classification.",
    },
]


# ---------------------------------------------------------------------------
# Secrets & Shared MongoDB Atlas Connection
# ---------------------------------------------------------------------------
def read_secret(name: str, default: str = "") -> str:
    """Read a secret from st.secrets or environment variables without exposing it."""
    value: Any = None
    try:
        if name in st.secrets:
            value = st.secrets[name]
    except Exception:
        value = None
    if not value:
        value = os.getenv(name) or os.getenv(name.upper()) or default
    return str(value or "").strip()


@st.cache_resource(show_spinner=False, ttl=120)
def get_mongo_client(uri: str):
    """Return a cached, ping-verified PyMongo MongoClient."""
    from pymongo import MongoClient

    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=6000,
        connectTimeoutMS=6000,
        retryWrites=True,
    )
    client.admin.command("ping")
    return client


def get_mongo_config() -> tuple[str, str]:
    """Return (mongo_uri, database_name) from secrets/env."""
    uri = read_secret("mongo_uri") or read_secret("MONGODB_URI")
    database_name = (
        read_secret("mongo_database")
        or read_secret("MONGODB_DATABASE")
        or DB_DEFAULT
    )
    return uri, database_name


def get_database():
    """Return the active MongoDB Database handle or None when unavailable."""
    uri, database_name = get_mongo_config()
    if not uri:
        return None
    try:
        return get_mongo_client(uri)[database_name]
    except Exception:
        return None


def get_database_status() -> tuple[Any | None, str, str, str]:
    """Return (db_or_None, status_label, database_name, safe_error_hint)."""
    uri, database_name = get_mongo_config()
    if not uri:
        return (
            None,
            "Unavailable",
            database_name,
            "Configure `mongo_uri` in `.streamlit/secrets.toml` or Streamlit Cloud Secrets.",
        )
    try:
        client = get_mongo_client(uri)
        return client[database_name], "Connected", database_name, ""
    except ImportError:
        return None, "Unavailable", database_name, "PyMongo is not installed. Run `pip install -r requirements.txt`."
    except Exception as exc:
        err_type = type(exc).__name__
        err_text = str(exc)
        if "Authentication failed" in err_text or "bad auth" in err_text.lower():
            hint = "Authentication failed. Check your Database User and password in MongoDB Atlas."
        elif "ServerSelectionTimeoutError" in err_type or "timed out" in err_text.lower():
            hint = "Connection timed out. Check Atlas Network Access (IP allowlist) and connectivity."
        elif "ConfigurationError" in err_type or "DNS" in err_text:
            hint = "Invalid URI or SRV DNS lookup failed. Ensure `pymongo[srv]` is installed."
        else:
            hint = f"Unable to reach MongoDB Atlas ({err_type})."
        return None, "Disconnected", database_name, hint


# ---------------------------------------------------------------------------
# Timezone & Timestamp Utilities
# ---------------------------------------------------------------------------
def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def parse_timestamp_utc(value: Any) -> datetime | None:
    """Normalize datetime objects or legacy string timestamps to timezone-aware UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    try:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            return None
        return parsed.to_pydatetime()
    except Exception:
        return None


def format_timestamp_wib(value: Any, fmt: str = "%d %b %Y · %H:%M UTC+7") -> str:
    """Format a UTC or legacy timestamp consistently into UTC+7 (WIB)."""
    dt_utc = parse_timestamp_utc(value)
    if dt_utc is None:
        return "Timestamp unavailable"
    return dt_utc.astimezone(WIB_TZ).strftime(fmt)


# ---------------------------------------------------------------------------
# Reusable Data Validation & Statistical Summaries
# ---------------------------------------------------------------------------
def format_metric_number(value: float, metric_name: str = "") -> str:
    """Format model metrics accurately without truncating small values to 0."""
    if value is None or not np.isfinite(value):
        return "—"
    abs_val = abs(float(value))
    if metric_name.upper() in {
        "R2", "R²", "ACCURACY", "PRECISION", "RECALL", "F1", "SILHOUETTE", "LOSS"
    }:
        return f"{value:.4f}"
    if abs_val == 0:
        return "0.0000"
    if abs_val < 1:
        return f"{value:.4f}"
    if abs_val < 100:
        return f"{value:.3f}"
    if abs_val < 10_000:
        return f"{value:,.2f}"
    return f"{value:,.1f}"


def validate_dataframe(
    df: pd.DataFrame,
    feature_names: list[str],
    include_target: bool = True,
) -> dict[str, Any]:
    """Audit raw dataset columns for missing values, duplicates, and IQR outliers."""
    inspect_cols = [col for col in feature_names if col in df.columns]
    if include_target and "target" in df.columns and "target" not in inspect_cols:
        inspect_cols.append("target")
    if not inspect_cols:
        inspect_cols = list(df.columns)

    clean_view = df[inspect_cols].copy()
    for col in clean_view.columns:
        if not pd.api.types.is_numeric_dtype(clean_view[col]):
            series_str = clean_view[col].astype("string").str.strip()
            clean_view[col] = clean_view[col].mask(series_str.isin(["?", "", "NA", "N/A", "null"]))

    missing_series = clean_view.isna().sum()
    total_rows = int(len(clean_view))
    total_missing = int(missing_series.sum())
    columns_with_missing = int((missing_series > 0).sum())
    complete_records = int(clean_view.notna().all(axis=1).sum())
    duplicate_rows = int(clean_view.duplicated().sum())

    missing_table = pd.DataFrame(
        {
            "Column": clean_view.columns,
            "Data Type": [str(df[col].dtype) for col in clean_view.columns],
            "Non-Missing": clean_view.notna().sum().values,
            "Missing Values": missing_series.values,
            "Missing (%)": (
                (missing_series / total_rows * 100).round(2).values
                if total_rows > 0
                else np.zeros(len(clean_view.columns))
            ),
        }
    )

    numeric_features = [
        col for col in feature_names
        if col in clean_view.columns and pd.api.types.is_numeric_dtype(clean_view[col])
    ]
    categorical_features = [
        col for col in feature_names
        if col in clean_view.columns and not pd.api.types.is_numeric_dtype(clean_view[col])
    ]

    outlier_rows_list: list[dict[str, Any]] = []
    any_outlier_mask = pd.Series(False, index=clean_view.index)
    for col in numeric_features:
        vals = pd.to_numeric(clean_view[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = vals.dropna()
        if len(valid) < 4:
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        if iqr > 0:
            col_mask = (vals < lower) | (vals > upper)
        else:
            col_mask = pd.Series(False, index=clean_view.index)
        n_out = int(col_mask.sum())
        any_outlier_mask = any_outlier_mask | col_mask.fillna(False)
        outlier_rows_list.append(
            {
                "Feature": col,
                "Q1": round(q1, 4),
                "Median": round(float(valid.median()), 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Lower Bound": round(lower, 4),
                "Upper Bound": round(upper, 4),
                "Outliers (Rows)": n_out,
                "Outliers (%)": round(n_out / len(valid) * 100, 2) if len(valid) else 0.0,
            }
        )

    outlier_table = pd.DataFrame(outlier_rows_list)
    total_outlier_rows = int(any_outlier_mask.sum()) if numeric_features else 0

    return {
        "total_rows": total_rows,
        "feature_count": len([c for c in feature_names if c in df.columns]),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "total_missing": total_missing,
        "columns_with_missing": columns_with_missing,
        "complete_records": complete_records,
        "duplicate_rows": duplicate_rows,
        "missing_table": missing_table,
        "outlier_table": outlier_table,
        "total_outlier_rows": total_outlier_rows,
    }


def summarize_numeric_series(series: pd.Series) -> dict[str, float | int]:
    """Compute verified descriptive statistics for one numeric feature."""
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    missing = int(numeric.isna().sum())
    valid = numeric.dropna()
    if valid.empty:
        return {
            "count": 0,
            "missing": missing,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "max": float("nan"),
            "range": float("nan"),
            "iqr": float("nan"),
            "skew": float("nan"),
            "outliers": 0,
        }
    q25 = float(valid.quantile(0.25))
    q75 = float(valid.quantile(0.75))
    iqr = q75 - q25
    outliers = (
        int(((valid < q25 - 1.5 * iqr) | (valid > q75 + 1.5 * iqr)).sum())
        if iqr > 0
        else 0
    )
    return {
        "count": int(len(valid)),
        "missing": missing,
        "mean": float(valid.mean()),
        "median": float(valid.median()),
        "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
        "min": float(valid.min()),
        "q25": q25,
        "q75": q75,
        "max": float(valid.max()),
        "range": float(valid.max() - valid.min()),
        "iqr": iqr,
        "skew": float(valid.skew()) if len(valid) > 2 else 0.0,
        "outliers": outliers,
    }


# ---------------------------------------------------------------------------
# Leakage-Free ML Preprocessing & Unified Target Preparation
# ---------------------------------------------------------------------------
def prepare_ml_features_and_target(
    frame: pd.DataFrame,
    feature_names: list[str],
    task: str,
) -> tuple[pd.DataFrame, pd.Series | None, list[str], list[str]]:
    """Prepare raw X and y consistently across ML Lab, Deep Learning, and Retraining."""
    available_features = [col for col in feature_names if col in frame.columns]
    if not available_features:
        raise ValueError("No valid feature columns were found in this dataset.")

    X = frame[available_features].copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            s = X[col].astype("string").str.strip()
            X[col] = X[col].mask(s.isin(["?", "", "NA", "N/A", "null"]))

    y: pd.Series | None = None
    if task == "Regression":
        if "target" not in frame.columns:
            raise ValueError("This regression dataset does not have a target column.")
        y = pd.to_numeric(frame["target"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid_mask = y.notna()
        X = X.loc[valid_mask].reset_index(drop=True)
        y = y.loc[valid_mask].reset_index(drop=True)

    elif task == "Classification":
        if "class_name" in frame.columns:
            raw_y = frame["class_name"].copy()
            if "target" in frame.columns:
                valid_mask = frame["target"].notna() & raw_y.notna() & (raw_y.astype(str) != "Missing")
            else:
                valid_mask = raw_y.notna() & (raw_y.astype(str) != "Missing")
            y = raw_y.loc[valid_mask].astype(str).reset_index(drop=True)
            X = X.loc[valid_mask].reset_index(drop=True)
        elif "target" in frame.columns:
            valid_mask = frame["target"].notna()
            y = frame.loc[valid_mask, "target"].astype(str).reset_index(drop=True)
            X = X.loc[valid_mask].reset_index(drop=True)
        else:
            raise ValueError("This classification dataset does not have a target column.")

        if y.nunique() < 2:
            raise ValueError("Classification requires at least two valid target classes.")

    numeric_cols = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    if task == "Clustering":
        if len(numeric_cols) < 2:
            raise ValueError("Clustering requires at least two numeric features.")
        X = X[numeric_cols].copy()
        categorical_cols = []
    elif task == "Regression":
        if not numeric_cols and not categorical_cols:
            raise ValueError("No valid features are available for regression.")

    if len(X) < 10:
        raise ValueError("Too few valid records to train a model (minimum 10 rows required).")

    return X, y, numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a leakage-free scikit-learn ColumnTransformer fitted only on training data."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# Community Sentiment & Admin Authorization Helpers
# ---------------------------------------------------------------------------
def analyze_community_sentiment(text: str) -> str:
    """Rule-based keyword sentiment analyzer supporting English and Indonesian comments."""
    positive_words = {
        "good", "great", "excellent", "amazing", "awesome", "love", "like",
        "helpful", "useful", "wonderful", "fantastic", "easy", "enjoy",
        "thank", "thanks", "appreciate", "happy", "clear", "interesting",
        "best", "perfect", "nice", "support", "cool", "wow", "extraordinary",
        "brilliant", "outstanding", "impressive", "top", "ok", "okay",
        "oke", "cukup", "recommended", "recommend", "valuable", "friendly",
        "bagus", "baik", "hebat", "mantap", "keren", "membantu",
        "bermanfaat", "menyenangkan", "puas", "mudah", "suka", "senang", "jelas",
    }
    negative_words = {
        "bad", "poor", "terrible", "awful", "hate", "dislike", "difficult",
        "confusing", "hard", "wrong", "problem", "issue", "broken", "slow",
        "disappointing", "unhelpful", "worse", "worst", "annoying", "fail",
        "buruk", "jelek", "parah", "kecewa", "sulit", "bingung",
        "mengecewakan", "gagal", "lambat", "rusak", "payah", "benci",
    }
    negators = {"not", "no", "never", "tidak", "tak", "kurang", "belum"}

    normalized = (text or "").lower()
    positive_phrases = ["terima kasih", "luar biasa", "sangat membantu", "sangat bagus"]
    negative_phrases = ["tidak membantu", "tidak bagus", "kurang bagus", "kurang jelas", "tidak jelas"]

    pos = sum(normalized.count(phrase) for phrase in positive_phrases)
    neg = sum(normalized.count(phrase) for phrase in negative_phrases)
    for phrase in positive_phrases + negative_phrases:
        normalized = normalized.replace(phrase, " ")

    tokens = re.findall(r"\b[a-zA-ZÀ-ÿ']+\b", normalized)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in negators and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt in positive_words:
                neg += 1
                i += 2
                continue
            if nxt in negative_words:
                pos += 1
                i += 2
                continue
        if token in positive_words:
            pos += 1
        elif token in negative_words:
            neg += 1
        i += 1

    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def is_admin_configured() -> bool:
    """Return True when administrator credentials exist in Secrets or environment."""
    return bool(read_secret("ADMIN_PASSWORD_HASH") or read_secret("ADMIN_PASSWORD"))


def verify_admin_credentials(username: str, password: str) -> bool:
    """Verify administrator username and password securely via constant-time digest comparison."""
    expected_user = read_secret("ADMIN_USERNAME", "admin")
    expected_hash = read_secret("ADMIN_PASSWORD_HASH")
    expected_plain = read_secret("ADMIN_PASSWORD")

    if not expected_hash and not expected_plain:
        return False

    user_ok = hmac.compare_digest(
        username.strip().lower().encode("utf-8"),
        expected_user.strip().lower().encode("utf-8"),
    )
    if not user_ok:
        return False

    if expected_hash:
        normalized_hash = expected_hash.strip()
        if normalized_hash.lower().startswith("sha256:"):
            normalized_hash = normalized_hash.split(":", 1)[1].strip()
        actual_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(actual_hash.lower(), normalized_hash.lower())

    actual_digest = hashlib.sha256(password.encode("utf-8")).digest()
    expected_digest = hashlib.sha256(expected_plain.encode("utf-8")).digest()
    return hmac.compare_digest(actual_digest, expected_digest)
