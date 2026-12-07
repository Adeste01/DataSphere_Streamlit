"""NusaInsight — AI & Data Science Platform (Main Streamlit Entrypoint)."""
from __future__ import annotations

import base64
import html
import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from bson import ObjectId
from pymongo.errors import PyMongoError
from sklearn.cluster import KMeans
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_iris,
)
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from streamlit_cookies_controller import CookieController
from ucimlrepo import fetch_ucirepo

from ai_assistant import render_ai_assistant
from custom_dataset_manager import (
    get_custom_dataset_catalog,
    load_custom_dataset,
    render_dataset_upload_section,
)
from data_utils import (
    BUILTIN_DATASET_METADATA,
    MODEL_CATALOG,
    analyze_community_sentiment,
    build_preprocessor,
    format_metric_number,
    format_timestamp_wib,
    get_database_status,
    is_admin_configured,
    parse_timestamp_utc,
    prepare_ml_features_and_target,
    summarize_numeric_series,
    utc_now,
    validate_dataframe,
    verify_admin_credentials,
)
from deep_learning_lab import render_deep_learning_tab
from home_dashboard import render_home_dashboard
from mongodb_retraining import render_mongodb_retraining


APP_DIR = pathlib.Path(__file__).resolve().parent


# ============================================================
# 1. PAGE CONFIGURATION & CONSISTENT BRAND STYLING
# ============================================================
st.set_page_config(
    page_title="NusaInsight | AI & Data Science Platform",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme tokens live in .streamlit/config.toml.
# Lightweight shared classes standardize equal-height responsive grids, centered KPI values,
# aligned System Status cards, full-face 2:3 team portraits, and remove heading link icons.
st.html(
    """
    <style>
        /* Remove visible heading anchor link / hashtag icons across content pages */
        [data-testid="stHeaderActionElements"],
        a.header-anchor,
        h1 a[href^="#"],
        h2 a[href^="#"],
        h3 a[href^="#"],
        h4 a[href^="#"] {
            display: none !important;
        }

        .ni-hero {
            border-radius: 16px;
            padding: 26px 30px;
            margin-bottom: 18px;
            color: #FFFFFF;
            background: linear-gradient(112deg, #102632 0%, #154E57 58%, #0F766E 100%);
            box-shadow: 0 6px 20px rgba(16, 38, 50, 0.10);
        }
        .ni-hero-kicker {
            color: #99F6E4;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }
        .ni-hero-title {
            color: #FFFFFF;
            font-size: clamp(1.85rem, 3.2vw, 2.55rem);
            line-height: 1.15;
            font-weight: 800;
            margin: 6px 0 8px;
        }
        .ni-hero-subtitle {
            color: #E2F1F0;
            font-size: 0.96rem;
            line-height: 1.6;
            max-width: 860px;
            margin: 0;
        }
        .ds-eyebrow {
            color: #0F766E;
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .ds-subtitle {
            color: #5B6E7A;
            font-size: 0.98rem;
            margin-top: -0.35rem;
            margin-bottom: 1.15rem;
        }
        .ds-section-label {
            color: #0F766E;
            font-weight: 700;
            font-size: 0.76rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .ds-card {
            background: #FFFFFF;
            border: 1px solid #DCE6E9;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(16, 38, 50, 0.03);
            box-sizing: border-box;
            height: 100%;
        }
        .ds-card-title {
            color: #102632;
            font-size: 0.96rem;
            font-weight: 750;
            margin-bottom: 0.35rem;
        }
        .ds-card-text {
            color: #4A606D;
            font-size: 0.89rem;
            line-height: 1.5;
        }

        /* Container-query wrapper so grids respond to both viewport size and sidebar state */
        .ni-grid-wrap {
            container-type: inline-size;
            width: 100%;
        }

        /* Responsive equal-height KPI grids */
        .ni-kpi-grid {
            display: grid;
            align-items: stretch;
            width: 100%;
            margin: 4px 0 8px;
        }
        .ni-kpi-grid-4 {
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
        }
        .ni-kpi-grid-3 {
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
        }
        .ni-kpi-grid-5 {
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 12px;
        }

        /* Non-truncating, equal-height KPI cards with horizontally & vertically centered values */
        .ni-kpi-card {
            background: #FFFFFF;
            border: 1px solid #DCE6E9;
            border-radius: 12px;
            padding: 16px 16px;
            min-height: 156px;
            height: 100%;
            box-sizing: border-box;
            box-shadow: 0 2px 8px rgba(16, 38, 50, 0.035);
            display: grid;
            grid-template-rows: minmax(24px, auto) 1fr minmax(44px, auto);
            align-items: center;
            justify-items: center;
            gap: 8px;
            text-align: center;
        }
        .ni-kpi-card.ni-kpi-compact {
            min-height: 138px;
            padding: 14px 14px;
            grid-template-rows: minmax(22px, auto) 1fr minmax(40px, auto);
            gap: 6px;
        }
        .ni-kpi-card.ni-kpi-no-sub {
            min-height: 108px;
            grid-template-rows: minmax(22px, auto) 1fr;
        }
        .ni-kpi-label {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 7px;
            width: 100%;
            color: #526574;
            font-size: 0.82rem;
            font-weight: 650;
            line-height: 1.3;
            text-align: center;
            white-space: normal;
            overflow-wrap: break-word;
        }
        .ni-kpi-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex: 0 0 8px;
            display: inline-block;
        }
        .ni-kpi-value {
            width: 100%;
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #102632;
            font-size: clamp(1.45rem, 2.2vw, 2.05rem);
            font-weight: 800;
            line-height: 1.15;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            padding: 4px 2px;
            box-sizing: border-box;
            white-space: normal;
            overflow-wrap: break-word;
            word-break: break-word;
        }
        .ni-kpi-compact .ni-kpi-value {
            font-size: clamp(1.16rem, 1.65vw, 1.52rem);
        }
        .ni-kpi-sub {
            width: 100%;
            min-height: 44px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #4A606D;
            background: #F4F8F9;
            border-radius: 8px;
            padding: 6px 10px;
            box-sizing: border-box;
            font-size: 0.77rem;
            line-height: 1.38;
            white-space: normal;
            overflow-wrap: break-word;
        }
        .ni-kpi-compact .ni-kpi-sub {
            min-height: 40px;
        }

        /* Dedicated equal-height System Status grid & aligned service cards */
        .ni-sys-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            align-items: stretch;
            width: 100%;
            margin-top: 6px;
        }
        .ni-sys-card {
            background: #FFFFFF;
            border: 1px solid #DCE6E9;
            border-radius: 12px;
            padding: 16px 16px;
            min-height: 140px;
            height: 100%;
            box-sizing: border-box;
            box-shadow: 0 2px 8px rgba(16, 38, 50, 0.03);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 12px;
        }
        .ni-sys-top {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            gap: 8px;
            width: 100%;
        }
        .ni-sys-name {
            font-weight: 750;
            font-size: 0.93rem;
            line-height: 1.3;
            color: #102632;
            min-height: 1.3em;
            white-space: normal;
            overflow-wrap: break-word;
        }
        .ni-sys-badge-row {
            display: flex;
            align-items: center;
        }
        .ni-sys-badge {
            font-size: 0.75rem;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            white-space: nowrap;
            line-height: 1.2;
        }
        .ni-sys-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
            flex: 0 0 7px;
        }
        .ni-sys-detail {
            margin-top: auto;
            padding-top: 10px;
            border-top: 1px solid #EEF3F5;
            font-size: 0.79rem;
            color: #4A606D;
            line-height: 1.45;
            min-height: 46px;
            width: 100%;
            box-sizing: border-box;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        /* Prevent st.metric values/labels from clipping on narrow screens */
        [data-testid="stMetricValue"] > div,
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricDelta"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            overflow-wrap: break-word !important;
        }

        .ni-event {
            display: grid;
            grid-template-columns: 32px minmax(0, 1fr);
            gap: 10px;
            padding: 9px 0;
            border-bottom: 1px solid #EAF0F1;
        }
        .ni-event:last-child {
            border-bottom: 0;
        }
        .ni-event-icon {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: #E6F3F1;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 15px;
        }
        .ni-event-title {
            color: #102632;
            font-size: 0.84rem;
            font-weight: 700;
        }
        .ni-event-detail {
            color: #5B6E7A;
            font-size: 0.79rem;
            line-height: 1.4;
            margin-top: 2px;
            overflow-wrap: anywhere;
        }
        .ni-event-time {
            color: #8496A0;
            font-size: 0.72rem;
            margin-top: 3px;
        }

        /* Development Team equal-height grid & uncropped full-face 2:3 portrait frames */
        .ni-team-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 24px;
            align-items: stretch;
            width: 100%;
            margin: 10px 0 6px;
        }
        .ni-team-card {
            border: 1px solid #DCE6E9;
            border-radius: 14px;
            padding: 28px 24px;
            background: linear-gradient(180deg, #FFFFFF 0%, #F7FBFD 100%);
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            height: 100%;
            box-sizing: border-box;
            box-shadow: 0 3px 12px rgba(16, 38, 50, 0.045);
        }
        .ni-team-photo-frame {
            width: 184px;
            max-width: 100%;
            aspect-ratio: 2 / 3;
            border-radius: 14px;
            overflow: hidden;
            border: 3px solid #DCE6E9;
            box-shadow: 0 4px 14px rgba(16, 38, 50, 0.09);
            margin: 0 auto 18px;
            background: #EFF5F7;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .ni-team-photo {
            width: 100% !important;
            height: 100% !important;
            max-width: 100% !important;
            max-height: 100% !important;
            object-fit: contain !important;
            object-position: center top !important;
            display: block !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .ni-team-avatar-fallback {
            width: 184px;
            max-width: 100%;
            aspect-ratio: 2 / 3;
            border-radius: 14px;
            background: #0F766E;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0 auto 18px;
            flex-shrink: 0;
        }
        .ni-team-name {
            font-size: 1.08rem;
            font-weight: 750;
            color: #102632;
            min-height: 48px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .ni-team-role {
            display: inline-block;
            background: #E6F3F1;
            color: #0F766E;
            border-radius: 20px;
            padding: 6px 14px;
            font-size: 0.84rem;
            font-weight: 650;
            margin: 10px 0 16px;
        }
        .ni-team-desc {
            border-top: 1px solid #DCE6E9;
            width: 100%;
            flex: 1;
            padding-top: 14px;
            color: #4A606D;
            font-size: 0.9rem;
            line-height: 1.6;
        }

        /* Viewport media fallbacks */
        @media (max-width: 1120px) {
            .ni-kpi-grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 1024px) {
            .ni-kpi-grid-4,
            .ni-sys-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 768px) {
            .ni-hero { padding: 20px 18px; }
            .ni-kpi-grid-3,
            .ni-team-grid { grid-template-columns: 1fr; }
            .ni-kpi-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .ni-kpi-card { min-height: 138px; padding: 14px 14px; }
            .ni-kpi-card.ni-kpi-compact { min-height: 124px; }
            .ni-kpi-card.ni-kpi-no-sub { min-height: 98px; }
            .ni-sys-card { min-height: 126px; }
            .ni-team-card { padding: 22px 18px; }
            .ni-team-photo-frame,
            .ni-team-avatar-fallback { width: 164px; }
        }
        @media (max-width: 480px) {
            .ni-kpi-grid-4,
            .ni-kpi-grid-5,
            .ni-sys-grid { grid-template-columns: 1fr; }
        }

        /* Container-query breakpoints respond accurately when sidebar toggles or panels nest */
        @container (max-width: 920px) {
            .ni-kpi-grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @container (max-width: 860px) {
            .ni-kpi-grid-4,
            .ni-sys-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @container (max-width: 640px) {
            .ni-kpi-grid-3,
            .ni-team-grid { grid-template-columns: 1fr; }
            .ni-team-photo-frame,
            .ni-team-avatar-fallback { width: 164px; }
        }
        @container (max-width: 580px) {
            .ni-kpi-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @container (max-width: 480px) {
            .ni-kpi-grid-4,
            .ni-kpi-grid-5,
            .ni-sys-grid { grid-template-columns: 1fr; }
        }
    </style>
    """
)


# ============================================================
# 2. DATASET LOADING & METADATA
# ============================================================
@st.cache_data(show_spinner=False, max_entries=24)
def load_dataset(dataset_name: str):
    """Load a built-in or user-uploaded dataset and return (DataFrame, feature_names, target_names)."""
    if dataset_name == "Breast Cancer":
        data = load_breast_cancer()
        feature_names = list(data.feature_names)
        target_names = [str(name) for name in data.target_names]
        df = pd.DataFrame(data.data, columns=feature_names)
        df["target"] = data.target
        df["class_name"] = [target_names[int(val)] for val in data.target]

    elif dataset_name == "Iris":
        data = load_iris()
        feature_names = list(data.feature_names)
        target_names = [str(name) for name in data.target_names]
        df = pd.DataFrame(data.data, columns=feature_names)
        df["target"] = data.target
        df["class_name"] = [target_names[int(val)] for val in data.target]

    elif dataset_name == "Diabetes":
        data = load_diabetes()
        feature_names = list(data.feature_names)
        target_names = None
        df = pd.DataFrame(data.data, columns=feature_names)
        df["target"] = data.target

    elif dataset_name == "California Housing":
        data = fetch_california_housing()
        feature_names = list(data.feature_names)
        target_names = None
        df = pd.DataFrame(data.data, columns=feature_names)
        df["target"] = data.target

    elif dataset_name == "Wine (UCI)":
        wine = fetch_ucirepo(id=109)
        X = wine.data.features.copy()
        y_values = wine.data.targets.iloc[:, 0]
        feature_names = X.columns.tolist()
        df = X.copy()
        df["target"] = y_values.values
        df["class_name"] = y_values.astype(str).values
        target_names = sorted(df["class_name"].dropna().unique().tolist())

    elif dataset_name == "Wine Quality (UCI)":
        quality = fetch_ucirepo(id=186)
        X = quality.data.features.copy()
        y_values = pd.to_numeric(quality.data.targets.iloc[:, 0], errors="coerce")
        feature_names = X.columns.tolist()
        target_names = None
        df = X.copy()
        df["target"] = y_values.values

    elif dataset_name == "Heart Disease (UCI)":
        heart = fetch_ucirepo(id=45)
        X = heart.data.features.copy()
        y_values = pd.to_numeric(heart.data.targets.iloc[:, 0], errors="coerce")
        valid_mask = y_values.notna()
        X = X.loc[valid_mask].reset_index(drop=True)
        y_values = y_values.loc[valid_mask].reset_index(drop=True)
        feature_names = X.columns.tolist()
        df = X.copy()
        df["target"] = y_values.values
        target_names = ["No disease", "Heart disease"]
        df["class_name"] = [
            "No disease" if float(val) == 0.0 else "Heart disease"
            for val in y_values
        ]

    elif dataset_name == "Bank Marketing (UCI)":
        bank = fetch_ucirepo(id=222)
        X = bank.data.features.copy()
        y_values = bank.data.targets.iloc[:, 0]
        valid_mask = y_values.notna()
        X = X.loc[valid_mask].reset_index(drop=True)
        y_values = y_values.loc[valid_mask].astype(str).reset_index(drop=True)
        feature_names = X.columns.tolist()
        target_names = sorted(y_values.unique().tolist())
        df = X.copy()
        df["target"] = y_values.values
        df["class_name"] = y_values.values

    else:
        return load_custom_dataset(dataset_name)

    return df, feature_names, target_names


@st.cache_data(show_spinner=False)
def _load_portrait_data_uri(filename: str) -> str | None:
    """Read a local team portrait file from disk and encode as a data URI."""
    path = APP_DIR / filename
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


DESCRIPTIONS: dict[str, str] = {
    "Breast Cancer": (
        "Numeric cell-nucleus measurements from the Wisconsin Diagnostic Breast Cancer dataset. "
        "The target classifies samples as malignant or benign. Provided for educational Data Science "
        "learning only, not for clinical diagnosis."
    ),
    "Iris": (
        "Classic botanical dataset measuring sepal and petal length and width across three iris "
        "species: setosa, versicolor, and virginica."
    ),
    "Diabetes": (
        "Clinical dataset containing 10 standardized numeric features and a quantitative target "
        "representing disease progression one year after baseline."
    ),
    "California Housing": (
        "1990 US Census housing records across California districts, including median income, "
        "house age, room counts, and population. The target is median house value ($100,000s)."
    ),
    "Wine (UCI)": (
        "Chemical analysis dataset with 13 numeric attributes (alcohol, magnesium, flavanoids, "
        "color intensity, etc.) from three Italian wine cultivars. Suitable for Classification and Clustering."
    ),
    "Wine Quality (UCI)": (
        "Physicochemical laboratory measurements of red and white Vinho Verde wines from Portugal, "
        "paired with a numeric quality score (3–9) for Regression and Neural Network modeling."
    ),
    "Heart Disease (UCI)": (
        "Clinical measurements from the Cleveland Heart Disease dataset (UCI ID 45). The target is "
        "consistently binarized into 'No disease' (num = 0) and 'Heart disease' (num > 0). "
        "For educational use only, not medical diagnosis."
    ),
    "Bank Marketing (UCI)": (
        "Direct marketing campaign records from a Portuguese banking institution combining numeric "
        "and categorical attributes to predict whether a client subscribes to a term deposit."
    ),
}

DATASET_TASKS: dict[str, str] = {
    item["name"]: item["task"] for item in BUILTIN_DATASET_METADATA
}

BUILTIN_META_LOOKUP: dict[str, dict[str, Any]] = {
    item["name"]: item for item in BUILTIN_DATASET_METADATA
}

CLASSIFICATION_DATASETS = [
    "Breast Cancer",
    "Iris",
    "Wine (UCI)",
    "Heart Disease (UCI)",
    "Bank Marketing (UCI)",
]


# ============================================================
# 3. COMMUNITY COMMENT DELETION CONFIRMATION DIALOG
# ============================================================
@st.dialog("Confirm comment deletion", width="small")
def _confirm_delete_comment_dialog(
    community_collection,
    post: dict[str, Any],
    is_admin: bool,
    visitor_id: str | None,
):
    post_id = str(post.get("id") or "")
    author = str(post.get("author") or "Anonymous Visitor")
    snippet = str(post.get("text") or "")[:160]
    role_label = "Administrator" if is_admin else "Comment Author"

    st.warning(
        "This will permanently remove the selected comment from MongoDB Atlas. "
        "This action cannot be undone.",
        icon=":material/warning:",
    )
    with st.container(border=True):
        st.markdown(f"**Author:** {author}")
        st.caption(f"Posted: {format_timestamp_wib(post.get('created_at'))}")
        st.write(snippet + ("..." if len(str(post.get("text") or "")) > 160 else ""))
    st.caption(f"Authorized as: **{role_label}** · Document ID: `{post_id}`")

    confirm_col, cancel_col = st.columns(2, gap="small")
    with confirm_col:
        if st.button(
            "Delete permanently",
            type="primary",
            width="stretch",
            key=f"dlg_confirm_del_{post_id}",
            icon=":material/delete_forever:",
        ):
            if not ObjectId.is_valid(post_id):
                st.session_state["ni_community_flash"] = (
                    "error",
                    "Invalid comment identifier. Deletion cancelled.",
                )
                st.rerun()

            obj_id = ObjectId(post_id)
            if is_admin:
                delete_filter: dict[str, Any] = {"_id": obj_id}
            else:
                if not visitor_id:
                    st.session_state["ni_community_flash"] = (
                        "error",
                        "Unauthorized request. Only the verified comment author or an administrator can delete comments.",
                    )
                    st.rerun()
                delete_filter = {"_id": obj_id, "owner_id": visitor_id}

            try:
                result = community_collection.delete_one(delete_filter)
                if result.deleted_count == 1:
                    st.session_state.community_user_reactions.pop(post_id, None)
                    st.session_state.pop(f"edit_mode_{post_id}", None)
                    st.session_state.pop(f"reply_open_{post_id}", None)
                    st.session_state["ni_community_flash"] = (
                        "success",
                        f"Comment by '{author}' was permanently deleted from MongoDB Atlas.",
                    )
                else:
                    st.session_state["ni_community_flash"] = (
                        "warning",
                        "Comment was not deleted because it no longer exists or authorization failed.",
                    )
            except PyMongoError:
                st.session_state["ni_community_flash"] = (
                    "error",
                    "Unable to delete comment due to a MongoDB Atlas connection error. Please try again.",
                )
            st.rerun()

    with cancel_col:
        if st.button(
            "Cancel",
            width="stretch",
            key=f"dlg_cancel_del_{post_id}",
        ):
            st.rerun()


# ============================================================
# SIDEBAR NAVIGATION STYLING
# ============================================================
st.html("""
<style>
/* Sidebar background and navigation layout */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
}

/* Hide the native circular radio indicator in Streamlit navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
    display: none !important;
    width: 0 !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Navigation item appearance */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"],
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    display: flex !important;
    align-items: center !important;
    background: transparent !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    margin-bottom: 5px !important;
    border-left: 4px solid transparent !important;
    transition: background 0.2s ease;
}

/* Hover state */
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #E6F3F1 !important;
}

/* Selected navigation item */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #E6F3F1 !important;
    border-left: 4px solid #0F766E !important;
}

/* Selected navigation text */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p,
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) span {
    color: #0F766E !important;
    font-weight: 700 !important;
}
</style>
""")

# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        "<div style='font-size:1.65rem;font-weight:800;letter-spacing:-0.02em;color:#0F766E;margin-bottom:4px;'>"
        "NusaInsight</div>",
        unsafe_allow_html=True,
    )
    st.caption("Explore Data · Discover Insights · Build Better Models")
    st.divider()
    selected_page = st.radio(
        "Navigation",
        [
            "Home",
            "Dataset Explorer",
            "Machine Learning Lab",
            "Community",
            "AI Assistant",
            "About & Methodology",
        ],
        index=0,
        key="datasphere_navigation",
    )
    st.divider()
    st.caption("NusaInsight · Master of Data Science · UKSW")


# ============================================================
# 5. PAGE ROUTING
# ============================================================
if selected_page == "Home":
    render_home_dashboard(
        load_dataset=load_dataset,
        dataset_descriptions=DESCRIPTIONS,
        dataset_tasks=DATASET_TASKS,
        analyze_sentiment=analyze_community_sentiment,
    )


# ============================================================
# PAGE: DATASET EXPLORER
# ============================================================
elif selected_page == "Dataset Explorer":
    st.markdown(
        '<div class="ds-eyebrow">NUSAINSIGHT · DATA UNDERSTANDING &amp; VALIDATION</div>',
        unsafe_allow_html=True,
    )
    st.title("Dataset Explorer", anchor=False, icon=":material/table_chart:")
    st.markdown(
        '<div class="ds-subtitle">Explore built-in and custom CSV datasets, audit data quality '
        "(missing values, duplicates, and outliers), and inspect feature relationships before modeling.</div>",
        unsafe_allow_html=True,
    )

    custom_catalog = get_custom_dataset_catalog()
    custom_lookup = {
        item["name"]: item
        for item in custom_catalog
        if item.get("name") and item.get("collection_name")
    }
    dataset_task_lookup = dict(DATASET_TASKS)
    dataset_task_lookup.update(
        {item["name"]: item.get("task", "Custom") for item in custom_catalog if item.get("name")}
    )
    dataset_options = list(DATASET_TASKS.keys()) + [
        name for name in custom_lookup if name not in DATASET_TASKS
    ]

    selector_col, info_col = st.columns([1.6, 1.0], gap="large")
    with selector_col:
        dataset_name = st.selectbox(
            "Select a dataset",
            dataset_options,
            key="dataset_selector",
        )

    custom_meta = custom_lookup.get(dataset_name)
    builtin_meta = BUILTIN_META_LOOKUP.get(dataset_name)
    if custom_meta:
        selected_task = str(custom_meta.get("task", "Custom"))
        source_label = "MongoDB Atlas · User Upload"
        category_label = "Custom (MongoDB)"
        target_label = (
            "Class label"
            if selected_task == "Classification"
            else ("Numeric value" if selected_task == "Regression" else "No target (Clustering)")
        )
        dataset_description = (
            f"User-uploaded CSV dataset ({custom_meta.get('filename', 'CSV')}). "
            f"Task type: {selected_task}. Stored in MongoDB Atlas and available across "
            "Dataset Explorer, Machine Learning Lab, and Retraining."
        )
    else:
        selected_task = dataset_task_lookup.get(dataset_name, "—")
        source_label = builtin_meta["provider"] if builtin_meta else "scikit-learn / UCI"
        category_label = builtin_meta["category"] if builtin_meta else "Static / Historical"
        target_label = (
            builtin_meta["target"]
            if builtin_meta
            else ("Class label" if dataset_name in CLASSIFICATION_DATASETS else "Numeric value")
        )
        dataset_description = DESCRIPTIONS.get(
            dataset_name, "No description is available for this dataset."
        )

    with info_col:
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Selected dataset details</div>
                <div class="ds-card-text"><b>Source:</b> {html.escape(source_label)}</div>
                <div class="ds-card-text"><b>Category:</b> {html.escape(category_label)}</div>
                <div class="ds-card-text"><b>ML Task:</b> {html.escape(selected_task)}</div>
                <div class="ds-card-text"><b>Target:</b> {html.escape(target_label)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.spinner(f"Loading {dataset_name}..."):
        try:
            df, feature_names, target_names = load_dataset(dataset_name)
        except Exception as error:
            st.error(
                "Unable to load the selected dataset. Check your MongoDB connection for custom "
                f"datasets or internet connectivity for UCI datasets ({type(error).__name__})."
            )
            st.stop()

    st.info(dataset_description, icon=":material/info:")

    validation = validate_dataframe(df, feature_names, include_target=True)

    st.subheader(f"{dataset_name} Overview", anchor=False)
    m1, m2, m3, m4, m5 = st.columns(5, gap="small")
    m1.metric("Total Records", f"{validation['total_rows']:,}", border=True, height="stretch")
    m2.metric("Features", f"{validation['feature_count']:,}", border=True, height="stretch")
    if target_names is not None:
        m3.metric("Classes", f"{len(target_names)}", border=True, height="stretch")
    elif "target" in df.columns:
        m3.metric("Target Type", "Numeric", border=True, height="stretch")
    else:
        m3.metric("Analysis Type", "Unsupervised", border=True, height="stretch")
    m4.metric("Missing Values", f"{validation['total_missing']:,}", border=True, height="stretch")
    m5.metric("Duplicate Rows", f"{validation['duplicate_rows']:,}", border=True, height="stretch")

    tab_overview, tab_sample, tab_distribution, tab_correlation, tab_quality = st.tabs(
        [
            "Overview",
            "Sample Data",
            "Feature Distributions",
            "Correlation",
            "Data Quality",
        ]
    )

    with tab_overview:
        left_chart, right_info = st.columns([1.35, 1], gap="large")
        with left_chart:
            st.markdown("**Target distribution**")
            if target_names is not None and "class_name" in df.columns:
                target_counts = df["class_name"].astype(str).value_counts().sort_index()
                tc_df = target_counts.rename_axis("Class").reset_index(name="Records")
                tc_df["Percentage (%)"] = (tc_df["Records"] / len(df) * 100).round(2)

                bar_target = (
                    alt.Chart(tc_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#0F766E")
                    .encode(
                        x=alt.X("Class:N", title="Class"),
                        y=alt.Y("Records:Q", title="Number of records"),
                        tooltip=["Class:N", "Records:Q", "Percentage (%):Q"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    bar_target,
                    width="stretch",
                    alt=f"Record count per target class in {dataset_name}",
                )
                st.dataframe(
                    tc_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Target class counts and percentages for {dataset_name}",
                )
            elif "target" in df.columns:
                target_stats = summarize_numeric_series(df["target"])
                t_df = pd.DataFrame({"Target": pd.to_numeric(df["target"], errors="coerce").dropna()})
                hist_target = (
                    alt.Chart(t_df)
                    .mark_bar(color="#0F766E")
                    .encode(
                        x=alt.X("Target:Q", bin=alt.Bin(maxbins=25), title="Target value"),
                        y=alt.Y("count()", title="Number of records"),
                        tooltip=[alt.Tooltip("count()", title="Records")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    hist_target,
                    width="stretch",
                    alt=f"Histogram of numeric target values in {dataset_name}",
                )
                st.caption(
                    f"Min: {target_stats['min']:.3f} · Median: {target_stats['median']:.3f} · "
                    f"Mean: {target_stats['mean']:.3f} · Max: {target_stats['max']:.3f} · "
                    f"Std: {target_stats['std']:.3f}"
                )
            else:
                st.info(
                    "This dataset is configured for clustering (unsupervised learning) and has no target column."
                )

        with right_info:
            st.markdown("**Dataset metadata**")
            summary_items = [
                ("Dataset", dataset_name),
                ("Provider", source_label),
                ("Data Category", category_label),
                ("Total Records", f"{validation['total_rows']:,}"),
                ("Numeric Features", f"{len(validation['numeric_features']):,}"),
                ("Categorical Features", f"{len(validation['categorical_features']):,}"),
                ("Complete Records", f"{validation['complete_records']:,}"),
                ("Duplicate Rows", f"{validation['duplicate_rows']:,}"),
                ("Recommended Task", selected_task),
            ]
            if builtin_meta:
                summary_items.append(("Data Period", builtin_meta["period"]))
            st.dataframe(
                pd.DataFrame(summary_items, columns=["Attribute", "Value"]),
                width="stretch",
                hide_index=True,
                alt=f"Metadata summary table for {dataset_name}",
            )
            if builtin_meta and builtin_meta.get("source_url"):
                st.caption(f"Official source: {builtin_meta['source_url']}")


        # Lightweight, dataset-aware summary; kept inside Overview to avoid changing navigation.
        st.divider()
        st.markdown("**Dataset Quick Insights**")
        total_rows = int(validation["total_rows"])
        feature_total = int(validation["feature_count"])
        numeric_total = len(validation["numeric_features"])
        categorical_total = len(validation["categorical_features"])
        complete_rate = (
            (int(validation["complete_records"]) / total_rows * 100)
            if total_rows else 0.0
        )

        if validation["total_missing"] == 0 and validation["duplicate_rows"] == 0:
            quality_label = "No missing or duplicate rows"
        elif validation["total_missing"] > 0 and validation["duplicate_rows"] > 0:
            quality_label = "Missing values and duplicates detected"
        elif validation["total_missing"] > 0:
            quality_label = "Missing values detected"
        else:
            quality_label = "Duplicate rows detected"

        insight_cols = st.columns(3, gap="small")
        insight_cols[0].metric(
            "Feature Composition",
            f"{numeric_total} numeric · {categorical_total} categorical",
            border=True,
        )
        insight_cols[1].metric(
            "Complete Records",
            f"{complete_rate:.1f}%",
            border=True,
        )
        insight_cols[2].metric(
            "Data Quality Check",
            quality_label,
            border=True,
        )
        if validation["total_outlier_rows"] > 0:
            st.caption(
                f"Additional check: {validation['total_outlier_rows']:,} rows contain potential "
                "numeric outliers (1.5 × IQR rule). Outliers should be reviewed in context, "
                "not removed automatically."
            )
        else:
            st.caption(
                f"Profile based on {total_rows:,} records and {feature_total:,} features. "
                "Review the Data Quality tab for column-level details."
            )

        # Class balance check is relevant only to classification datasets.
        if selected_task == "Classification":
            st.divider()
            st.markdown("**Class Imbalance Indicator**")

            if "class_name" in df.columns:
                class_series = df["class_name"]
            elif "target" in df.columns:
                class_series = df["target"]
            else:
                class_series = pd.Series(dtype="object")

            class_counts = class_series.dropna().astype(str).value_counts()
            if len(class_counts) < 2:
                st.info(
                    "Class balance cannot be assessed because fewer than two target classes "
                    "are available in this dataset."
                )
            else:
                majority_count = int(class_counts.max())
                minority_count = int(class_counts.min())
                majority_share = majority_count / int(class_counts.sum()) * 100
                imbalance_ratio = majority_count / minority_count if minority_count else float("inf")

                if imbalance_ratio <= 1.5:
                    balance_label = "Relatively balanced"
                elif imbalance_ratio <= 3.0:
                    balance_label = "Moderate imbalance"
                else:
                    balance_label = "High imbalance"

                balance_cols = st.columns(3, gap="small")
                balance_cols[0].metric("Balance Status", balance_label, border=True)
                balance_cols[1].metric("Majority Class", f"{majority_share:.1f}%", border=True)
                balance_cols[2].metric("Imbalance Ratio", f"{imbalance_ratio:.2f}:1", border=True)

                balance_df = class_counts.rename_axis("Class").reset_index(name="Records")
                balance_df["Percentage (%)"] = (
                    balance_df["Records"] / balance_df["Records"].sum() * 100
                ).round(2)
                st.dataframe(
                    balance_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Class balance summary for {dataset_name}",
                )
                st.caption(
                    "The imbalance ratio is calculated as the largest class count divided by "
                    "the smallest class count. Status thresholds (≤1.5, ≤3.0, and >3.0) are "
                    "simple screening heuristics, not universal rules. Consider the problem "
                    "context and evaluation metrics before choosing a resampling strategy."
                )

    with tab_sample:
        st.subheader("Sample Records", anchor=False)
        preview_col, download_col = st.columns([1.2, 1], vertical_alignment="bottom", gap="large")
        with preview_col:
            rows_to_show = st.selectbox(
                "Rows to preview",
                [5, 10, 20, 50],
                index=1,
                key="preview_rows",
            )
        csv_data = df.to_csv(index=False).encode("utf-8")
        safe_fname = (
            dataset_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )
        with download_col:
            st.download_button(
                label="Download dataset as CSV",
                data=csv_data,
                file_name=f"nusainsight_{safe_fname}.csv",
                mime="text/csv",
                width="stretch",
                icon=":material/download:",
            )

        preview_count = min(rows_to_show, len(df))
        st.caption(f"Showing {preview_count:,} of {len(df):,} records.")
        st.dataframe(
            df.head(rows_to_show),
            width="stretch",
            hide_index=True,
            height=330,
            alt=f"Preview of the first {preview_count} records in {dataset_name}",
        )

        st.subheader("Column Summary", anchor=False)
        st.dataframe(
            validation["missing_table"],
            width="stretch",
            hide_index=True,
            height=340,
            alt=f"Column data types and completeness summary for {dataset_name}",
        )

    with tab_distribution:
        st.subheader("Feature Distributions", anchor=False)
        numeric_features = validation["numeric_features"]
        categorical_features = validation["categorical_features"]

        feature_type = st.segmented_control(
            "Feature type",
            options=["Numeric", "Categorical"],
            default="Numeric" if numeric_features else "Categorical",
            key="distribution_feature_type",
        ) or "Numeric"

        available_features = (
            numeric_features if feature_type == "Numeric" else categorical_features
        )
        if not available_features:
            st.info(f"No {feature_type.lower()} features are available in this dataset.")
        else:
            selected_feature = st.selectbox(
                "Select a feature",
                available_features,
                key=f"distribution_feature_{dataset_name}_{feature_type}",
            )
            if feature_type == "Numeric":
                stats = summarize_numeric_series(df[selected_feature])
                s1, s2, s3, s4 = st.columns(4, gap="small")
                s1.metric("Mean", format_metric_number(stats["mean"]), border=True, height="stretch")
                s2.metric("Median", format_metric_number(stats["median"]), border=True, height="stretch")
                s3.metric("Minimum", format_metric_number(stats["min"]), border=True, height="stretch")
                s4.metric("Maximum", format_metric_number(stats["max"]), border=True, height="stretch")

                chart_col, insight_col = st.columns([2.1, 1], gap="large")
                feature_values = pd.to_numeric(df[selected_feature], errors="coerce").dropna()
                with chart_col:
                    fig_dist, ax_dist = plt.subplots(figsize=(8, 4.1))
                    sns.histplot(
                        feature_values,
                        bins=24,
                        kde=False,
                        color="#0F766E",
                        edgecolor="white",
                        alpha=0.88,
                        ax=ax_dist,
                    )
                    ax_dist.axvline(
                        stats["mean"],
                        color="#D97706",
                        linestyle="--",
                        linewidth=2,
                        label=f"Mean: {stats['mean']:.3f}",
                    )
                    ax_dist.axvline(
                        stats["median"],
                        color="#DC2626",
                        linestyle=":",
                        linewidth=2,
                        label=f"Median: {stats['median']:.3f}",
                    )
                    ax_dist.set_title(
                        f"Distribution of {selected_feature}",
                        fontsize=12,
                        fontweight="bold",
                        pad=10,
                    )
                    ax_dist.set_xlabel(selected_feature, fontsize=9)
                    ax_dist.set_ylabel("Number of records", fontsize=9)
                    ax_dist.grid(axis="y", alpha=0.22)
                    ax_dist.set_axisbelow(True)
                    ax_dist.spines["top"].set_visible(False)
                    ax_dist.spines["right"].set_visible(False)
                    ax_dist.legend(frameon=False, loc="upper right", fontsize=8.5)
                    fig_dist.tight_layout()
                    st.pyplot(fig_dist, width="stretch")
                    plt.close(fig_dist)

                with insight_col:
                    st.markdown("**Distribution summary**")
                    st.metric("Range", format_metric_number(stats["range"]), border=True)
                    st.metric("Std. Deviation", format_metric_number(stats["std"]), border=True)
                    st.metric(
                        "Outliers (1.5 × IQR)",
                        f"{stats['outliers']:,} rows",
                        border=True,
                    )
                    skew = stats["skew"]
                    if np.isfinite(skew):
                        if skew > 0.5:
                            shape_note = f"Skewness {skew:.2f} (right-skewed distribution)."
                        elif skew < -0.5:
                            shape_note = f"Skewness {skew:.2f} (left-skewed distribution)."
                        else:
                            shape_note = f"Skewness {skew:.2f} (approximately symmetric)."
                        st.info(shape_note)

                with st.expander("View detailed descriptive statistics"):
                    desc_df = feature_values.describe().to_frame(name="Value")
                    st.dataframe(
                        desc_df,
                        width="stretch",
                        alt=f"Descriptive statistics for {selected_feature}",
                    )
            else:
                feature_values = df[selected_feature].dropna().astype(str)
                category_counts = feature_values.value_counts().head(25)
                cat_df = category_counts.rename_axis("Category").reset_index(name="Records")
                cat_df["Percentage (%)"] = (cat_df["Records"] / len(feature_values) * 100).round(2)

                bar_cat = (
                    alt.Chart(cat_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#0F766E")
                    .encode(
                        x=alt.X("Category:N", sort="-y", title=selected_feature),
                        y=alt.Y("Records:Q", title="Number of records"),
                        tooltip=["Category:N", "Records:Q", "Percentage (%):Q"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(
                    bar_cat,
                    width="stretch",
                    alt=f"Top 25 categories in {selected_feature}",
                )
                st.dataframe(
                    cat_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Category frequency table for {selected_feature}",
                )

    with tab_correlation:
        st.subheader("Pearson Correlation Heatmap", anchor=False)
        st.caption(
            "Measures the direction and strength of linear relationships between numeric features "
            "(-1 to +1). Correlation does not imply causation."
        )
        numeric_features = validation["numeric_features"]
        if len(numeric_features) > 10:
            selected_features = st.multiselect(
                "Select 2–10 numeric features",
                options=list(numeric_features),
                default=list(numeric_features[:8]),
                max_selections=10,
                key=f"correlation_features_{dataset_name}",
            )
            show_all = st.checkbox(
                f"Show all {len(numeric_features)} numeric features",
                value=False,
                key=f"correlation_all_{dataset_name}",
            )
            if show_all:
                selected_features = list(numeric_features)
        else:
            selected_features = list(numeric_features)

        show_values = st.checkbox(
            "Show correlation values inside cells",
            value=(len(selected_features) <= 8),
            key="correlation_values",
        )

        if len(selected_features) < 2:
            st.info("Select at least two numeric features to display the heatmap.")
        else:
            corr_matrix = df[selected_features].corr(numeric_only=True)
            n_feat = len(selected_features)
            if n_feat <= 5:
                fig_w, ann_sz, tick_sz = 5.6, 9, 9
            elif n_feat <= 10:
                fig_w, ann_sz, tick_sz = 7.4, 7.5, 8.5
            else:
                fig_w, ann_sz, tick_sz = min(12, max(8, n_feat * 0.36)), 5, 6.5

            fig_h = min(fig_w, max(4.6, n_feat * 0.34))
            fig_corr, ax_corr = plt.subplots(figsize=(fig_w, fig_h))
            sns.heatmap(
                corr_matrix,
                annot=show_values,
                fmt=".2f",
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                center=0,
                square=True,
                linewidths=0.35,
                linecolor="white",
                cbar_kws={"shrink": 0.72, "label": "Pearson Correlation"},
                annot_kws={"size": ann_sz},
                ax=ax_corr,
            )
            ax_corr.set_title(f"Feature Correlations — {dataset_name}", fontsize=11, pad=12)
            ax_corr.tick_params(axis="x", labelrotation=45, labelsize=tick_sz)
            ax_corr.tick_params(axis="y", labelrotation=0, labelsize=tick_sz)
            fig_corr.tight_layout()
            st.pyplot(fig_corr, width="content")
            plt.close(fig_corr)

    with tab_quality:
        st.subheader("Data Quality Audit", anchor=False)
        st.caption(
            "Automated inspection of missing values (including `?` placeholders), "
            "duplicate rows, and numeric outliers using the 1.5 × IQR rule."
        )
        q1, q2, q3, q4, q5 = st.columns(5, gap="small")
        q1.metric("Total Missing", f"{validation['total_missing']:,}", border=True, height="stretch")
        q2.metric("Columns w/ Missing", f"{validation['columns_with_missing']}", border=True, height="stretch")
        q3.metric("Complete Records", f"{validation['complete_records']:,}", border=True, height="stretch")
        q4.metric("Duplicate Rows", f"{validation['duplicate_rows']:,}", border=True, height="stretch")
        q5.metric("Rows w/ Outliers", f"{validation['total_outlier_rows']:,}", border=True, height="stretch")

        st.markdown("**Column completeness**")
        st.dataframe(
            validation["missing_table"],
            width="stretch",
            hide_index=True,
            height=300,
            alt=f"Missing values audit per column for {dataset_name}",
        )

        if validation["total_missing"] == 0:
            st.success("No missing values were detected in this dataset.")
        else:
            st.warning(
                "Missing values detected. During training in Machine Learning Lab, median/mode "
                "imputation is fitted strictly on the training split to prevent data leakage."
            )

        if not validation["outlier_table"].empty:
            st.markdown("**Numeric outlier detection (1.5 × IQR rule)**")
            st.dataframe(
                validation["outlier_table"],
                width="stretch",
                hide_index=True,
                height=280,
                alt=f"IQR outlier summary for numeric features in {dataset_name}",
            )

    st.divider()
    render_dataset_upload_section(reserved_names=list(DATASET_TASKS.keys()))


# ============================================================
# PAGE: MACHINE LEARNING LAB (WITH DEEP LEARNING ANN)
# ============================================================
elif selected_page == "Machine Learning Lab":
    st.markdown(
        '<div class="ds-eyebrow">NUSAINSIGHT · MODEL DEVELOPMENT &amp; EVALUATION</div>',
        unsafe_allow_html=True,
    )
    st.title("Machine Learning Lab", anchor=False, icon=":material/model_training:")
    st.markdown(
        '<div class="ds-subtitle">Train and evaluate Regression, Classification, Clustering, '
        "and lightweight Deep Learning (ANN) models using leakage-free pipelines.</div>",
        unsafe_allow_html=True,
    )

    custom_ml_catalog = get_custom_dataset_catalog()
    custom_regression_names = [
        item["name"] for item in custom_ml_catalog if item.get("task") == "Regression"
    ]
    custom_classification_names = [
        item["name"] for item in custom_ml_catalog if item.get("task") == "Classification"
    ]
    custom_clustering_names = [
        item["name"]
        for item in custom_ml_catalog
        if item.get("task") == "Clustering"
        and int(item.get("numeric_feature_count", 0)) >= 2
    ]

    task_tab_reg, task_tab_class, task_tab_cluster, task_tab_dl, task_tab_mongodb = st.tabs(
        [
            "Regression",
            "Classification",
            "Clustering",
            "Deep Learning (ANN)",
            "MongoDB & Retraining",
        ],
        on_change="rerun",
    )

    # --- REGRESSION TAB ---
    if task_tab_reg.open:
        with task_tab_reg:
            settings_col, evaluation_col = st.columns([0.92, 1.5], gap="large")
            with settings_col:
                st.markdown('<div class="ds-section-label">MODEL SETTINGS</div>', unsafe_allow_html=True)
                st.subheader("Regression", anchor=False)
                st.caption("Predict continuous numeric target values with leakage-free preprocessing.")

                reg_dataset = st.selectbox(
                    "Dataset",
                    ["Diabetes", "California Housing", "Wine Quality (UCI)"] + custom_regression_names,
                    key="reg_dataset",
                )
                reg_model_name = st.selectbox(
                    "Algorithm",
                    MODEL_CATALOG["Regression"],
                    key="reg_model",
                )
                test_size = st.slider(
                    "Test split ratio",
                    min_value=0.10,
                    max_value=0.50,
                    value=0.20,
                    step=0.05,
                    format="%.2f",
                    key="reg_test_size",
                )
                random_state = int(
                    st.number_input(
                        "Random state",
                        min_value=0,
                        max_value=999999,
                        value=42,
                        step=1,
                        key="reg_random_state",
                    )
                )

            with evaluation_col:
                st.markdown('<div class="ds-section-label">MODEL EVALUATION</div>', unsafe_allow_html=True)
                if st.button(
                    "Train Regression Model",
                    type="primary",
                    key="train_regression",
                    icon=":material/play_arrow:",
                ):
                    try:
                        with st.spinner("Training regression pipeline..."):
                            reg_df, reg_features, _ = load_dataset(reg_dataset)
                            X, y, num_cols, cat_cols = prepare_ml_features_and_target(
                                reg_df, reg_features, "Regression"
                            )
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=float(test_size), random_state=random_state
                            )

                            needs_scaling = reg_model_name in {
                                "Linear Regression",
                                "Ridge Regression",
                                "Lasso Regression",
                            }
                            preprocessor = build_preprocessor(
                                num_cols, cat_cols, scale_numeric=needs_scaling
                            )
                            if reg_model_name == "Linear Regression":
                                estimator = LinearRegression()
                            elif reg_model_name == "Ridge Regression":
                                estimator = Ridge(alpha=1.0)
                            elif reg_model_name == "Lasso Regression":
                                estimator = Lasso(alpha=0.1, max_iter=10000)
                            elif reg_model_name == "Decision Tree":
                                estimator = DecisionTreeRegressor(random_state=random_state)
                            else:
                                estimator = RandomForestRegressor(
                                    n_estimators=100, random_state=random_state, n_jobs=-1
                                )

                            pipeline = Pipeline(
                                [("preprocessor", preprocessor), ("model", estimator)]
                            )
                            pipeline.fit(X_train, y_train)
                            y_pred = pipeline.predict(X_test)

                            mae = float(mean_absolute_error(y_test, y_pred))
                            mse = float(mean_squared_error(y_test, y_pred))
                            rmse = float(np.sqrt(mse))
                            r2 = float(r2_score(y_test, y_pred))

                        st.success(
                            f"**{reg_model_name}** trained on **{reg_dataset}** "
                            f"(Train: {len(X_train):,} · Test: {len(X_test):,}"
                            + (" · StandardScaler enabled" if needs_scaling else "")
                            + ")."
                        )
                        m1, m2, m3, m4 = st.columns(4, gap="small")
                        m1.metric("MAE", format_metric_number(mae, "MAE"), border=True, height="stretch")
                        m2.metric("MSE", format_metric_number(mse, "MSE"), border=True, height="stretch")
                        m3.metric("RMSE", format_metric_number(rmse, "RMSE"), border=True, height="stretch")
                        m4.metric("R²", format_metric_number(r2, "R2"), border=True, height="stretch")

                        result_df = pd.DataFrame(
                            {
                                "Actual": y_test.values,
                                "Predicted": y_pred,
                                "Residual": y_test.values - y_pred,
                            }
                        )
                        plot_sample = (
                            result_df.sample(n=2500, random_state=42)
                            if len(result_df) > 2500
                            else result_df
                        )
                        fig, ax = plt.subplots(figsize=(5.6, 3.8))
                        sns.scatterplot(
                            data=plot_sample,
                            x="Actual",
                            y="Predicted",
                            color="#0F766E",
                            alpha=0.7,
                            s=28,
                            ax=ax,
                        )
                        low = float(min(plot_sample["Actual"].min(), plot_sample["Predicted"].min()))
                        high = float(max(plot_sample["Actual"].max(), plot_sample["Predicted"].max()))
                        ax.plot(
                            [low, high],
                            [low, high],
                            linestyle="--",
                            color="#DC2626",
                            label="Perfect prediction (y = x)",
                        )
                        ax.set_title(f"Actual vs. Predicted — {reg_model_name}")
                        ax.legend(frameon=False)
                        ax.grid(alpha=0.2)
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        fig.tight_layout()
                        st.pyplot(fig, width="content")
                        plt.close(fig)

                        with st.expander("View predictions and residuals"):
                            st.dataframe(
                                result_df.reset_index(drop=True),
                                width="stretch",
                                hide_index=True,
                                alt="Table of actual values, predicted values, and residuals",
                            )
                    except Exception as exc:
                        st.error(f"Regression training failed: {exc}")
                else:
                    st.info("Configure your dataset and algorithm on the left, then click **Train Regression Model**.")

    # --- CLASSIFICATION TAB ---
    if task_tab_class.open:
        with task_tab_class:
            settings_col, evaluation_col = st.columns([0.92, 1.5], gap="large")
            with settings_col:
                st.markdown('<div class="ds-section-label">MODEL SETTINGS</div>', unsafe_allow_html=True)
                st.subheader("Classification", anchor=False)
                st.caption("Predict class labels with one-hot encoding and scaling inside a Pipeline.")

                cls_dataset = st.selectbox(
                    "Dataset",
                    ["Iris", "Breast Cancer", "Wine (UCI)", "Heart Disease (UCI)", "Bank Marketing (UCI)"]
                    + custom_classification_names,
                    key="cls_dataset",
                )
                cls_model_name = st.selectbox(
                    "Algorithm",
                    MODEL_CATALOG["Classification"],
                    key="cls_model",
                )
                cls_test_size = st.slider(
                    "Test split ratio",
                    0.10,
                    0.50,
                    0.20,
                    0.05,
                    key="cls_test_size",
                )
                cls_random_state = int(
                    st.number_input(
                        "Random state",
                        min_value=0,
                        max_value=999999,
                        value=42,
                        step=1,
                        key="cls_random_state",
                    )
                )

            with evaluation_col:
                st.markdown('<div class="ds-section-label">MODEL EVALUATION</div>', unsafe_allow_html=True)
                if st.button(
                    "Train Classification Model",
                    type="primary",
                    key="train_classification",
                    icon=":material/play_arrow:",
                ):
                    try:
                        with st.spinner("Training classification pipeline..."):
                            cls_df, cls_features, _ = load_dataset(cls_dataset)
                            X, y, num_cols, cat_cols = prepare_ml_features_and_target(
                                cls_df, cls_features, "Classification"
                            )
                            assert y is not None
                            can_stratify = int(y.value_counts().min()) >= 2
                            stratify_y = y if can_stratify else None
                            X_train, X_test, y_train, y_test = train_test_split(
                                X,
                                y,
                                test_size=float(cls_test_size),
                                random_state=cls_random_state,
                                stratify=stratify_y,
                            )

                            needs_scaling = cls_model_name == "Logistic Regression"
                            preprocessor = build_preprocessor(
                                num_cols, cat_cols, scale_numeric=needs_scaling
                            )
                            if cls_model_name == "Logistic Regression":
                                estimator = LogisticRegression(
                                    max_iter=2000, random_state=cls_random_state
                                )
                            elif cls_model_name == "Decision Tree":
                                estimator = DecisionTreeClassifier(random_state=cls_random_state)
                            else:
                                estimator = RandomForestClassifier(
                                    n_estimators=100, random_state=cls_random_state, n_jobs=-1
                                )

                            pipeline = Pipeline(
                                [("preprocessor", preprocessor), ("model", estimator)]
                            )
                            pipeline.fit(X_train, y_train)
                            y_pred = pipeline.predict(X_test)

                            accuracy = float(accuracy_score(y_test, y_pred))
                            precision = float(
                                precision_score(y_test, y_pred, average="weighted", zero_division=0)
                            )
                            recall = float(
                                recall_score(y_test, y_pred, average="weighted", zero_division=0)
                            )
                            f1 = float(
                                f1_score(y_test, y_pred, average="weighted", zero_division=0)
                            )

                        st.success(
                            f"**{cls_model_name}** trained on **{cls_dataset}** "
                            f"(Train: {len(X_train):,} · Test: {len(X_test):,} · "
                            f"{'Stratified split' if can_stratify else 'Random split'})."
                        )
                        if not can_stratify:
                            st.caption(
                                "Note: At least one class had fewer than 2 records, so random splitting was used."
                            )

                        c1, c2, c3, c4 = st.columns(4, gap="small")
                        c1.metric("Accuracy", f"{accuracy:.4f}", border=True, height="stretch")
                        c2.metric("Precision", f"{precision:.4f}", border=True, height="stretch")
                        c3.metric("Recall", f"{recall:.4f}", border=True, height="stretch")
                        c4.metric("F1-score", f"{f1:.4f}", border=True, height="stretch")

                        labels = sorted(y_test.unique().tolist())
                        cm = confusion_matrix(y_test, y_pred, labels=labels)
                        fig_cm, ax_cm = plt.subplots(figsize=(6.2, 4.6))
                        sns.heatmap(
                            cm,
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=labels,
                            yticklabels=labels,
                            annot_kws={"size": 12},
                            linewidths=0.5,
                            linecolor="white",
                            square=True,
                            ax=ax_cm,
                            cbar=True,
                        )
                        ax_cm.set_xlabel("Predicted label", fontsize=10)
                        ax_cm.set_ylabel("Actual label", fontsize=10)
                        ax_cm.set_title("Confusion Matrix", fontsize=12, pad=10)
                        fig_cm.tight_layout()
                        st.pyplot(fig_cm, width="content")
                        plt.close(fig_cm)

                        with st.expander("Classification Report", expanded=True):
                            report_dict = classification_report(
                                y_test, y_pred, output_dict=True, zero_division=0
                            )
                            report_rows = []
                            for class_label in labels:
                                vals = report_dict[str(class_label)]
                                report_rows.append(
                                    {
                                        "Class": str(class_label),
                                        "Precision": vals["precision"],
                                        "Recall": vals["recall"],
                                        "F1-score": vals["f1-score"],
                                        "Support": int(vals["support"]),
                                    }
                                )
                            st.dataframe(
                                pd.DataFrame(report_rows),
                                width="stretch",
                                hide_index=True,
                                column_config={
                                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                                    "F1-score": st.column_config.NumberColumn(format="%.4f"),
                                    "Support": st.column_config.NumberColumn(format="%d"),
                                },
                                alt="Per-class classification report",
                            )
                            avg_rows = pd.DataFrame(
                                [
                                    {
                                        "Average": "Macro Average",
                                        "Precision": report_dict["macro avg"]["precision"],
                                        "Recall": report_dict["macro avg"]["recall"],
                                        "F1-score": report_dict["macro avg"]["f1-score"],
                                    },
                                    {
                                        "Average": "Weighted Average",
                                        "Precision": report_dict["weighted avg"]["precision"],
                                        "Recall": report_dict["weighted avg"]["recall"],
                                        "F1-score": report_dict["weighted avg"]["f1-score"],
                                    },
                                ]
                            )
                            st.dataframe(
                                avg_rows,
                                width="stretch",
                                hide_index=True,
                                column_config={
                                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                                    "F1-score": st.column_config.NumberColumn(format="%.4f"),
                                },
                                alt="Macro and weighted average classification metrics",
                            )

                        with st.expander("View prediction results"):
                            st.dataframe(
                                pd.DataFrame(
                                    {"Actual": y_test.values, "Predicted": y_pred}
                                ).reset_index(drop=True),
                                width="stretch",
                                hide_index=True,
                                alt="Actual versus predicted class labels",
                            )
                    except Exception as exc:
                        st.error(f"Classification training failed: {exc}")
                else:
                    st.info("Configure your dataset and algorithm on the left, then click **Train Classification Model**.")

    # --- CLUSTERING TAB ---
    if task_tab_cluster.open:
        with task_tab_cluster:
            settings_col, evaluation_col = st.columns([0.92, 1.5], gap="large")
            with settings_col:
                st.markdown('<div class="ds-section-label">MODEL SETTINGS</div>', unsafe_allow_html=True)
                st.subheader("Clustering (K-Means)", anchor=False)
                st.caption("Group records by feature similarity without using class labels.")

                cluster_dataset = st.selectbox(
                    "Dataset",
                    ["Iris", "Wine (UCI)", "Breast Cancer"] + custom_clustering_names,
                    key="cluster_dataset",
                )
                n_clusters = st.slider("Number of clusters (K)", 2, 10, 3, key="cluster_k")
                cluster_random_state = int(
                    st.number_input(
                        "Random state",
                        min_value=0,
                        max_value=999999,
                        value=42,
                        step=1,
                        key="cluster_random_state",
                    )
                )

            with evaluation_col:
                st.markdown('<div class="ds-section-label">CLUSTERING EVALUATION</div>', unsafe_allow_html=True)
                if st.button(
                    "Run K-Means Clustering",
                    type="primary",
                    key="run_clustering",
                    icon=":material/hub:",
                ):
                    try:
                        with st.spinner("Running K-Means clustering and 2D PCA projection..."):
                            cl_df, cl_features, _ = load_dataset(cluster_dataset)
                            X, _, num_cols, _ = prepare_ml_features_and_target(
                                cl_df, cl_features, "Clustering"
                            )
                            if len(X) <= int(n_clusters):
                                raise ValueError(
                                    f"Row count ({len(X)}) must be greater than K ({n_clusters})."
                                )
                            preprocessor = build_preprocessor(num_cols, [], scale_numeric=True)
                            X_scaled = preprocessor.fit_transform(X)
                            kmeans = KMeans(
                                n_clusters=int(n_clusters),
                                random_state=cluster_random_state,
                                n_init=10,
                            )
                            cluster_labels = kmeans.fit_predict(X_scaled)
                            unique_clusters = len(set(cluster_labels))
                            sil_score = (
                                float(silhouette_score(X_scaled, cluster_labels))
                                if 1 < unique_clusters < len(cluster_labels)
                                else float("nan")
                            )

                            pca = PCA(n_components=2, random_state=cluster_random_state)
                            coords = pca.fit_transform(X_scaled)
                            var_ratio = pca.explained_variance_ratio_
                            total_var_pct = float(var_ratio.sum() * 100)

                            plot_df = pd.DataFrame(
                                {
                                    "PC 1": coords[:, 0],
                                    "PC 2": coords[:, 1],
                                    "Cluster": [f"Cluster {c}" for c in cluster_labels],
                                }
                            )

                        st.success(
                            f"K-Means (K={n_clusters}) completed on **{cluster_dataset}** "
                            f"({len(X):,} rows · {len(num_cols)} standardized numeric features)."
                        )
                        k1, k2, k3 = st.columns(3, gap="small")
                        k1.metric("Inertia (SSE)", format_metric_number(kmeans.inertia_), border=True, height="stretch")
                        k2.metric(
                            "Silhouette Score",
                            f"{sil_score:.4f}" if np.isfinite(sil_score) else "—",
                            border=True,
                            height="stretch",
                        )
                        k3.metric(
                            "PCA 2D Variance",
                            f"{total_var_pct:.1f}%",
                            f"PC1 {var_ratio[0]*100:.1f}% · PC2 {var_ratio[1]*100:.1f}%",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )

                        cluster_chart = (
                            alt.Chart(plot_df)
                            .mark_circle(size=55, opacity=0.82)
                            .encode(
                                x=alt.X("PC 1:Q", title=f"PC 1 ({var_ratio[0]*100:.1f}% variance)"),
                                y=alt.Y("PC 2:Q", title=f"PC 2 ({var_ratio[1]*100:.1f}% variance)"),
                                color=alt.Color("Cluster:N", legend=alt.Legend(title="Cluster")),
                                tooltip=["Cluster:N", alt.Tooltip("PC 1:Q", format=".3f"), alt.Tooltip("PC 2:Q", format=".3f")],
                            )
                            .properties(height=360)
                        )
                        st.altair_chart(
                            cluster_chart,
                            width="stretch",
                            alt=f"2D PCA scatter plot of K-Means clustering with {n_clusters} clusters on {cluster_dataset}",
                        )

                        size_df = (
                            pd.Series(cluster_labels)
                            .value_counts()
                            .sort_index()
                            .rename_axis("Cluster")
                            .reset_index(name="Members")
                        )
                        size_df["Percentage (%)"] = (
                            size_df["Members"] / len(cluster_labels) * 100
                        ).round(2)
                        st.dataframe(
                            size_df,
                            width="stretch",
                            hide_index=True,
                            alt="Cluster membership counts and percentages",
                        )

                        with st.expander("View cluster assignments"):
                            assignment_df = cl_df.copy()
                            assignment_df["Cluster"] = cluster_labels
                            st.dataframe(
                                assignment_df,
                                width="stretch",
                                hide_index=True,
                                alt="Complete dataset with assigned cluster labels",
                            )
                    except Exception as exc:
                        st.error(f"Clustering failed: {exc}")
                else:
                    st.info("Choose a dataset and K value on the left, then click **Run K-Means Clustering**.")

    # --- DEEP LEARNING (ANN) TAB ---
    if task_tab_dl.open:
        with task_tab_dl:
            render_deep_learning_tab(load_dataset, custom_ml_catalog)

    # --- MONGODB & RETRAINING TAB ---
    if task_tab_mongodb.open:
        with task_tab_mongodb:
            render_mongodb_retraining(load_dataset)


# ============================================================
# PAGE: COMMUNITY HUB (SECURE COMMENT DELETION)
# ============================================================
elif selected_page == "Community":
    st.markdown('<div class="ds-eyebrow">NUSAINSIGHT · COMMUNITY HUB</div>', unsafe_allow_html=True)
    st.title("Community Hub", anchor=False, icon=":material/forum:")
    st.markdown(
        '<div class="ds-subtitle">Share insights, ask questions, and engage with other visitors. '
        "Comments are persisted directly in MongoDB Atlas with verified deletion controls.</div>",
        unsafe_allow_html=True,
    )

    flash = st.session_state.pop("ni_community_flash", None)
    if flash:
        level, msg = flash
        if level == "success":
            st.success(msg, icon=":material/check_circle:")
        elif level == "warning":
            st.warning(msg, icon=":material/warning:")
        else:
            st.error(msg, icon=":material/error:")

    st.session_state.setdefault("community_user_reactions", {})
    st.session_state.setdefault("ni_community_is_admin", False)
    st.session_state.setdefault("ni_community_admin_user", "")

    # Safely hydrate existing visitor cookie without overwriting it on initial load.
    # Newly minted cookies are flushed on a rendered run (after st.rerun) so the browser receives them.
    cookie_controller = CookieController()
    cookie_visitor_id = cookie_controller.get("datasphere_visitor_id")
    pending_cookie = st.session_state.get("ni_pending_visitor_cookie")
    if pending_cookie:
        if cookie_visitor_id == pending_cookie:
            st.session_state.pop("ni_pending_visitor_cookie", None)
        else:
            cookie_controller.set(
                "datasphere_visitor_id",
                pending_cookie,
                max_age=60 * 60 * 24 * 365,
            )
            st.session_state["community_visitor_id"] = pending_cookie
    elif cookie_visitor_id:
        st.session_state["community_visitor_id"] = str(cookie_visitor_id)
    visitor_id: str | None = st.session_state.get("community_visitor_id")

    # --- Administrator Moderation Panel ---
    is_admin = bool(st.session_state.get("ni_community_is_admin", False))
    admin_configured = is_admin_configured()
    with st.expander(
        "Administrator Moderation" + (" — Active" if is_admin else ""),
        icon=":material/admin_panel_settings:",
    ):
        if is_admin:
            st.success(
                f"Signed in as Administrator (**{st.session_state.get('ni_community_admin_user', 'admin')}**). "
                "You can permanently delete any public comment directly from MongoDB Atlas.",
                icon=":material/verified_user:",
            )
            if st.button(
                "Sign out of Administrator Mode",
                key="ni_admin_logout",
                icon=":material/logout:",
            ):
                st.session_state["ni_community_is_admin"] = False
                st.session_state["ni_community_admin_user"] = ""
                st.session_state["ni_community_flash"] = (
                    "success",
                    "Signed out of Administrator Mode.",
                )
                st.rerun()
        elif not admin_configured:
            st.info(
                "Administrator credentials are not configured in Streamlit Secrets yet. "
                "Add `ADMIN_USERNAME` and `ADMIN_PASSWORD_HASH` (or `ADMIN_PASSWORD`) in "
                "`.streamlit/secrets.toml` or Streamlit Cloud → Settings → Secrets to enable "
                "administrator comment deletion. Visitors can still delete their own comments "
                "in the same browser."
            )
        else:
            st.caption(
                "Restricted to administrators for community moderation. Credentials are verified server-side."
            )
            with st.form("ni_admin_login_form", clear_on_submit=True):
                u_col, p_col = st.columns(2, gap="medium")
                with u_col:
                    admin_user_in = st.text_input("Administrator username", key="ni_admin_user_in")
                with p_col:
                    admin_pass_in = st.text_input(
                        "Administrator password", type="password", key="ni_admin_pass_in"
                    )
                login_submitted = st.form_submit_button(
                    "Sign in as Administrator",
                    type="primary",
                    icon=":material/login:",
                )
                if login_submitted:
                    if verify_admin_credentials(admin_user_in, admin_pass_in):
                        st.session_state["ni_community_is_admin"] = True
                        st.session_state["ni_community_admin_user"] = admin_user_in.strip() or "admin"
                        st.session_state["ni_community_flash"] = (
                            "success",
                            "Administrator authentication succeeded. Moderation delete controls are now enabled.",
                        )
                        st.rerun()
                    else:
                        st.error("Invalid administrator username or password.")

    # --- Connect to MongoDB Atlas ---
    db, mongo_status, _, safe_hint = get_database_status()
    if db is None:
        st.error(
            f"Unable to connect to MongoDB Atlas ({mongo_status}). {safe_hint}",
            icon=":material/cloud_off:",
        )
        st.stop()

    community_collection = db["community_posts"]
    try:
        posts = list(community_collection.find())
        for item in posts:
            item["id"] = str(item["_id"])
            item.setdefault("replies", [])
            item["likes"] = max(0, int(item.get("likes", 0) or 0))
            item["dislikes"] = max(0, int(item.get("dislikes", 0) or 0))
            item["_sort_dt"] = (
                parse_timestamp_utc(item.get("created_at"))
                or datetime.min.replace(tzinfo=timezone.utc)
            )
        posts.sort(key=lambda p: (p["_sort_dt"], p["id"]), reverse=True)
    except PyMongoError:
        st.error(
            "Unable to load comments from MongoDB Atlas. Please check connectivity and refresh.",
            icon=":material/error:",
        )
        st.stop()

    # --- Dynamic Sentiment & KPI Calculations (4 equal-height cards) ---
    sentiment_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for item in posts:
        label = analyze_community_sentiment(str(item.get("text") or ""))
        item["sentiment"] = label
        sentiment_counts[label] += 1

    total_comments = len(posts)
    total_likes = sum(p["likes"] for p in posts)
    total_dislikes = sum(p["dislikes"] for p in posts)
    positive_pct = (sentiment_counts["Positive"] / total_comments * 100) if total_comments else 0.0

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    m1.metric("Total Comments", f"{total_comments:,}", border=True, height="stretch")
    m2.metric("Total Likes", f"{total_likes:,}", border=True, height="stretch")
    m3.metric("Total Dislikes", f"{total_dislikes:,}", border=True, height="stretch")
    m4.metric("Positive Sentiment", f"{positive_pct:.1f}%", border=True, height="stretch")

    form_col, sentiment_col = st.columns([1.35, 1], gap="large")
    with form_col:
        st.subheader("Post a Comment", anchor=False, icon=":material/edit_note:")
        with st.form("community_post_form", clear_on_submit=True):
            author = st.text_input("Your name", placeholder="Anonymous Visitor", max_chars=40)
            post_text = st.text_area(
                "Your comment",
                placeholder="Share your feedback, observations, or questions...",
                max_chars=300,
                height=105,
                help="Maximum 300 characters.",
            )
            submitted = st.form_submit_button(
                "Post Comment",
                type="primary",
                width="stretch",
                icon=":material/send:",
            )
            if submitted:
                if not post_text.strip():
                    st.warning("Please write a comment before posting.")
                else:
                    # Queue cookie persistence for the post-rerun render so st.rerun() does not drop it.
                    if not visitor_id:
                        visitor_id = str(uuid.uuid4())
                        st.session_state["community_visitor_id"] = visitor_id
                        st.session_state["ni_pending_visitor_cookie"] = visitor_id
                    clean_text = post_text.strip()
                    new_post = {
                        "owner_id": visitor_id,
                        "author": author.strip() or "Anonymous Visitor",
                        "text": clean_text,
                        "created_at": utc_now(),
                        "likes": 0,
                        "dislikes": 0,
                        "replies": [],
                        "sentiment": analyze_community_sentiment(clean_text),
                    }
                    try:
                        community_collection.insert_one(new_post)
                        st.session_state["ni_community_flash"] = (
                            "success",
                            "Your comment was posted and saved to MongoDB Atlas.",
                        )
                        st.rerun()
                    except PyMongoError:
                        st.error("Failed to save your comment to MongoDB Atlas. Please try again.")

    with sentiment_col:
        st.subheader("Community Sentiment", anchor=False, icon=":material/pie_chart:")
        if total_comments > 0:
            sent_df = pd.DataFrame(
                [
                    {
                        "Sentiment": label,
                        "Count": sentiment_counts[label],
                        "Percentage": round(sentiment_counts[label] / total_comments * 100, 1),
                    }
                    for label in ["Positive", "Neutral", "Negative"]
                    if sentiment_counts[label] > 0
                ]
            )
            donut = (
                alt.Chart(sent_df)
                .mark_arc(innerRadius=48, outerRadius=82)
                .encode(
                    theta=alt.Theta("Count:Q"),
                    color=alt.Color(
                        "Sentiment:N",
                        scale=alt.Scale(
                            domain=["Positive", "Neutral", "Negative"],
                            range=["#0F766E", "#94A3B8", "#E11D48"],
                        ),
                        legend=alt.Legend(orient="right", title="Sentiment"),
                    ),
                    tooltip=["Sentiment:N", "Count:Q", alt.Tooltip("Percentage:Q", title="%")],
                )
                .properties(height=205)
            )
            st.altair_chart(
                donut,
                width="stretch",
                alt="Donut chart showing community comment sentiment breakdown across Positive, Neutral, and Negative",
            )
            st.caption(
                f"Positive: {sentiment_counts['Positive']} · Neutral: {sentiment_counts['Neutral']} · "
                f"Negative: {sentiment_counts['Negative']} (rule-based lexicon analysis)"
            )
        else:
            with st.container(border=True):
                st.markdown("**No sentiment data yet**")
                st.caption("Post the first comment to see the community sentiment breakdown.")

        sort_option = st.selectbox(
            "Sort discussions",
            ["Newest First", "Oldest First", "Most Likes"],
            key="community_sort",
        )

    st.divider()
    heading_col, search_col = st.columns([1.2, 1.0], vertical_alignment="center")
    with heading_col:
        st.subheader("Latest Discussions", anchor=False)
    with search_col:
        search_query = st.text_input(
            "Search comments",
            placeholder="Search comments or authors...",
            label_visibility="collapsed",
            key="community_search",
        )

    if is_admin:
        st.caption(
            "Moderation status: **Administrator Mode Active** — the Delete Comment button is enabled on every discussion below."
        )
    else:
        st.caption(
            "Moderation status: **Visitor Mode** — you can edit or delete your own comments posted from this browser. "
            "Administrators can sign in above to moderate all comments."
        )

    if not posts:
        st.info("No comments yet. Be the first to start a discussion!")
    else:
        display_posts = list(posts)
        if search_query.strip():
            q = search_query.strip().lower()
            display_posts = [
                p
                for p in display_posts
                if q in str(p.get("text", "")).lower() or q in str(p.get("author", "")).lower()
            ]

        if sort_option == "Oldest First":
            display_posts.reverse()
        elif sort_option == "Most Likes":
            display_posts.sort(key=lambda p: (p["likes"], p["_sort_dt"]), reverse=True)

        if search_query.strip() and not display_posts:
            st.warning(f"No comments matched '{search_query.strip()}'.")

        sentiment_colors = {"Positive": "green", "Neutral": "gray", "Negative": "red"}

        for post in display_posts:
            post_id = post["id"]
            is_owner = bool(visitor_id and post.get("owner_id") and post.get("owner_id") == visitor_id)
            can_delete = is_admin or is_owner
            safe_author = html.escape(str(post.get("author") or "Anonymous Visitor"))
            safe_text = html.escape(str(post.get("text") or "")).replace("\n", "<br>")
            avatar_letter = html.escape((str(post.get("author") or "A").strip()[:1] or "A").upper())
            time_display = html.escape(format_timestamp_wib(post.get("created_at")))
            edited_note = (
                f" · edited {html.escape(format_timestamp_wib(post.get('edited_at')))}"
                if post.get("edited_at")
                else ""
            )

            with st.container(border=True):
                head_col, action_col = st.columns([3.0, 2.2], vertical_alignment="center")
                with head_col:
                    st.markdown(
                        f"<div style='display:flex;align-items:center;gap:10px;'>"
                        f"<span style='display:inline-flex;background:#0F766E;color:white;"
                        f"border-radius:50%;width:34px;height:34px;flex:0 0 34px;align-items:center;"
                        f"justify-content:center;font-weight:700;'>{avatar_letter}</span>"
                        f"<div><strong>{safe_author}</strong><br>"
                        f"<span style='color:#64748B;font-size:0.78rem;'>{time_display}{edited_note}</span>"
                        f"</div></div>",
                        unsafe_allow_html=True,
                    )

                with action_col:
                    if is_owner or can_delete:
                        with st.container(horizontal=True, horizontal_alignment="right"):
                            if is_owner:
                                if st.button(
                                    "Edit",
                                    key=f"edit_open_{post_id}",
                                    icon=":material/edit:",
                                    help="Edit your comment",
                                ):
                                    st.session_state[f"edit_mode_{post_id}"] = True
                                    st.rerun()
                            if can_delete:
                                delete_help = (
                                    "Delete comment (Administrator)"
                                    if is_admin and not is_owner
                                    else "Delete your comment"
                                )
                                if st.button(
                                    "Delete Comment",
                                    key=f"delete_btn_{post_id}",
                                    icon=":material/delete:",
                                    help=delete_help,
                                ):
                                    _confirm_delete_comment_dialog(
                                        community_collection,
                                        post,
                                        is_admin=is_admin,
                                        visitor_id=visitor_id,
                                    )

                if is_owner and st.session_state.get(f"edit_mode_{post_id}", False):
                    with st.form(f"edit_form_{post_id}"):
                        edited_text = st.text_area(
                            "Edit comment",
                            value=str(post.get("text", "")),
                            max_chars=300,
                            key=f"edit_text_{post_id}",
                        )
                        e1, e2 = st.columns(2, gap="small")
                        save_edit = e1.form_submit_button("Save changes", type="primary", width="stretch")
                        cancel_edit = e2.form_submit_button("Cancel", width="stretch")
                        if save_edit:
                            if edited_text.strip() and ObjectId.is_valid(post_id):
                                updated_text = edited_text.strip()
                                updated_sentiment = analyze_community_sentiment(updated_text)
                                try:
                                    community_collection.update_one(
                                        {"_id": ObjectId(post_id), "owner_id": visitor_id},
                                        {
                                            "$set": {
                                                "text": updated_text,
                                                "sentiment": updated_sentiment,
                                                "edited_at": utc_now(),
                                            }
                                        },
                                    )
                                    st.session_state[f"edit_mode_{post_id}"] = False
                                    st.session_state["ni_community_flash"] = (
                                        "success",
                                        "Comment updated.",
                                    )
                                    st.rerun()
                                except PyMongoError:
                                    st.error("Failed to update comment in MongoDB Atlas.")
                            else:
                                st.warning("Comment cannot be empty.")
                        if cancel_edit:
                            st.session_state[f"edit_mode_{post_id}"] = False
                            st.rerun()

                st.markdown(
                    f"<div style='margin:8px 0 6px 0;font-size:0.97rem;line-height:1.55;color:#173747;'>"
                    f"{safe_text}</div>",
                    unsafe_allow_html=True,
                )

                post_sent = post["sentiment"]
                st.badge(
                    f"Sentiment: {post_sent}",
                    color=sentiment_colors.get(post_sent, "gray"),
                )

                reactions = st.session_state.community_user_reactions
                current_reaction = reactions.get(post_id)
                reply_key = f"reply_open_{post_id}"
                replies_view_key = f"replies_view_{post_id}"
                st.session_state.setdefault(reply_key, False)
                st.session_state.setdefault(replies_view_key, False)
                replies = post.get("replies") or []

                with st.container(horizontal=True):
                    like_label = f"👍 {post['likes']}" + (" ✓" if current_reaction == "like" else "")
                    if st.button(like_label, key=f"like_{post_id}") and ObjectId.is_valid(post_id):
                        try:
                            if current_reaction == "like":
                                if post["likes"] > 0:
                                    community_collection.update_one(
                                        {"_id": ObjectId(post_id)}, {"$inc": {"likes": -1}}
                                    )
                                reactions.pop(post_id, None)
                            else:
                                inc: dict[str, int] = {"likes": 1}
                                if current_reaction == "dislike" and post["dislikes"] > 0:
                                    inc["dislikes"] = -1
                                community_collection.update_one(
                                    {"_id": ObjectId(post_id)}, {"$inc": inc}
                                )
                                reactions[post_id] = "like"
                            st.rerun()
                        except PyMongoError:
                            st.error("Unable to save reaction.")

                    dislike_label = f"👎 {post['dislikes']}" + (" ✓" if current_reaction == "dislike" else "")
                    if st.button(dislike_label, key=f"dislike_{post_id}") and ObjectId.is_valid(post_id):
                        try:
                            if current_reaction == "dislike":
                                if post["dislikes"] > 0:
                                    community_collection.update_one(
                                        {"_id": ObjectId(post_id)}, {"$inc": {"dislikes": -1}}
                                    )
                                reactions.pop(post_id, None)
                            else:
                                inc = {"dislikes": 1}
                                if current_reaction == "like" and post["likes"] > 0:
                                    inc["likes"] = -1
                                community_collection.update_one(
                                    {"_id": ObjectId(post_id)}, {"$inc": inc}
                                )
                                reactions[post_id] = "dislike"
                            st.rerun()
                        except PyMongoError:
                            st.error("Unable to save reaction.")

                    if st.button(
                        f"Reply ({len(replies)})",
                        key=f"reply_toggle_{post_id}",
                        icon=":material/reply:",
                    ):
                        st.session_state[reply_key] = not st.session_state[reply_key]
                        st.rerun()

                    if replies:
                        toggle_label = (
                            "Hide replies"
                            if st.session_state[replies_view_key]
                            else f"View replies ({len(replies)})"
                        )
                        if st.button(toggle_label, key=f"replies_toggle_{post_id}"):
                            st.session_state[replies_view_key] = not st.session_state[replies_view_key]
                            st.rerun()

                if replies and st.session_state[replies_view_key]:
                    st.markdown("**Replies**")
                    for reply in replies:
                        r_author = html.escape(str(reply.get("author") or "Anonymous Visitor"))
                        r_text = html.escape(str(reply.get("text") or "")).replace("\n", "<br>")
                        r_time = html.escape(format_timestamp_wib(reply.get("created_at")))
                        st.markdown(
                            f"<div style='margin:6px 0 6px 18px;padding:6px 12px;"
                            f"border-left:3px solid #0F766E;background:#F8FAFB;border-radius:0 8px 8px 0;"
                            f"font-size:0.9rem;'>"
                            f"<strong>{r_author}</strong> "
                            f"<span style='color:#64748B;font-size:0.75rem;'>{r_time}</span><br>"
                            f"{r_text}</div>",
                            unsafe_allow_html=True,
                        )

                if st.session_state[reply_key]:
                    with st.form(f"reply_form_{post_id}", clear_on_submit=True):
                        reply_author = st.text_input(
                            "Your name",
                            placeholder="Anonymous Visitor",
                            max_chars=40,
                            key=f"reply_author_{post_id}",
                        )
                        reply_text = st.text_area(
                            "Your reply",
                            placeholder="Write a reply...",
                            max_chars=300,
                            height=70,
                            key=f"reply_text_{post_id}",
                        )
                        rp1, rp2 = st.columns(2, gap="small")
                        publish_reply = rp1.form_submit_button(
                            "Publish Reply", type="primary", width="stretch"
                        )
                        cancel_reply = rp2.form_submit_button("Cancel", width="stretch")
                        if cancel_reply:
                            st.session_state[reply_key] = False
                            st.rerun()
                        if publish_reply:
                            if not reply_text.strip():
                                st.warning("Please write a reply first.")
                            elif ObjectId.is_valid(post_id):
                                new_reply = {
                                    "author": reply_author.strip() or "Anonymous Visitor",
                                    "text": reply_text.strip(),
                                    "created_at": utc_now(),
                                }
                                try:
                                    community_collection.update_one(
                                        {"_id": ObjectId(post_id)},
                                        {"$push": {"replies": new_reply}},
                                    )
                                    st.session_state[reply_key] = False
                                    st.session_state[replies_view_key] = True
                                    st.session_state["ni_community_flash"] = (
                                        "success",
                                        "Reply published.",
                                    )
                                    st.rerun()
                                except PyMongoError:
                                    st.error("Failed to save reply to MongoDB Atlas.")

    st.caption(
        "All comments, replies, reactions, and moderation deletions are synced directly with the "
        "`community_posts` collection in MongoDB Atlas (displayed in UTC+7)."
    )


# ============================================================
# PAGE: AI ASSISTANT
# ============================================================
elif selected_page == "AI Assistant":
    render_ai_assistant()


# ============================================================
# PAGE: ABOUT & METHODOLOGY
# ============================================================
elif selected_page == "About & Methodology":
    st.markdown(
        '<div class="ds-eyebrow">NUSAINSIGHT · DOCUMENTATION &amp; METHODOLOGY</div>',
        unsafe_allow_html=True,
    )
    st.title("About & Methodology", anchor=False, icon=":material/menu_book:")
    st.markdown(
        '<div class="ds-subtitle">Verified documentation covering project background, data sources, '
        "implemented Machine Learning and Deep Learning methods, system architecture, and current limitations.</div>",
        unsafe_allow_html=True,
    )

    tab_about, tab_datasets, tab_method, tab_arch, tab_team = st.tabs(
        [
            "About NusaInsight",
            "Datasets & Sources",
            "Methodology",
            "Architecture & Limitations",
            "Team & Acknowledgement",
        ]
    )

    with tab_about:
        st.header("About NusaInsight", anchor=False)
        st.write(
            "**NusaInsight** is an interactive AI and Data Science web application developed as a "
            "Final Semester Project (TAS) for the **Artificial Intelligence** course in the "
            "**Master of Data Science** program at **Universitas Kristen Satya Wacana (UKSW)**. "
            "It integrates location-based real-time environmental monitoring, benchmark and custom CSV "
            "dataset exploration, leakage-free Machine Learning and lightweight Deep Learning (ANN) "
            "experiments, MongoDB Atlas persistence, a moderated Community Hub, and a Groq LLM AI Assistant."
        )

        col_bg, col_info = st.columns([1.35, 1], gap="large")
        with col_bg:
            st.subheader("Background & Problem Statement", anchor=False)
            st.markdown(
                "- **Fragmented learning tools:** Students often switch between separate notebooks, "
                "external APIs, and database dashboards to understand an end-to-end Data Science workflow.\n"
                "- **Gap between static and live data:** Many academic prototypes rely only on static "
                "benchmark datasets without integrating real-time location-based public APIs.\n"
                "- **Data quality & leakage risks:** Missing values, duplicates, outliers, and data leakage "
                "during preprocessing are frequently overlooked unless validated explicitly."
            )

            st.subheader("Objectives & Benefits", anchor=False)
            st.markdown(
                "- Provide a single accessible workspace for real-time, historical, and custom CSV datasets.\n"
                "- Calculate every KPI, chart, and evaluation metric dynamically from actual data.\n"
                "- Support hands-on experimentation with classical ML, lightweight Deep Learning (ANN), "
                "MongoDB GridFS model persistence, community discussion, and AI-assisted learning."
            )

            st.subheader("Target Users & Contributions", anchor=False)
            st.markdown(
                "- **Target users:** Data Science students, AI/ML instructors, and self-learners.\n"
                "- **Contributions:** Combines real-time Open-Meteo location monitoring, automated data "
                "validation, leakage-free ML/ANN pipelines, GridFS model artifact storage, and secure "
                "MongoDB comment moderation in one deployable Streamlit application."
            )

        with col_info:
            st.subheader("Academic Project Details", anchor=False)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Item": [
                            "Application Name",
                            "Course",
                            "Study Program",
                            "University",
                            "Academic Year",
                            "Deployment Platform",
                        ],
                        "Details": [
                            "NusaInsight",
                            "Artificial Intelligence",
                            "Master of Data Science",
                            "Universitas Kristen Satya Wacana (UKSW)",
                            "2026/2027",
                            "Streamlit Community Cloud",
                        ],
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Academic metadata for NusaInsight",
            )

            st.subheader("Technologies Implemented", anchor=False)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Layer": [
                            "Web Interface",
                            "Core Language & Data",
                            "ML & Deep Learning",
                            "Visualization",
                            "Database & Artifacts",
                            "Public APIs",
                            "Generative AI",
                        ],
                        "Actual Implementation": [
                            "Streamlit (Custom Components v2 & config.toml)",
                            "Python 3.12 · Pandas · NumPy · Requests",
                            "scikit-learn (Pipeline, MLPClassifier, MLPRegressor, PCA, KMeans) · Joblib",
                            "Altair (Vega-Lite) · Matplotlib · Seaborn",
                            "MongoDB Atlas (PyMongo) · GridFS (`model_artifacts`)",
                            "Open-Meteo Weather, Air Quality & Geocoding · ucimlrepo · BigDataCloud / Nominatim",
                            "Groq API (`openai/gpt-oss-120b` default)",
                        ],
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Technology stack implemented in NusaInsight",
            )

        st.subheader("Core Application Modules", anchor=False)
        row1 = st.columns(3, gap="medium")
        row2 = st.columns(3, gap="medium")
        feature_cards = [
            (
                row1[0],
                "1. Home — Real-Time & Overview",
                "Location-based Open-Meteo weather and air quality monitoring (browser GPS or manual selection), regional comparison, automatic system status checks, and MongoDB activity.",
            ),
            (
                row1[1],
                "2. Dataset Explorer & Custom CSV",
                "Automated data quality audits (missing values, duplicates, 1.5 × IQR outliers), feature distributions, Pearson correlation heatmaps, CSV export, and MongoDB CSV uploads.",
            ),
            (
                row1[2],
                "3. Machine Learning & Deep Learning Lab",
                "Leakage-free Regression (5 models), Classification (3 models), K-Means Clustering with 2D PCA, lightweight Deep Learning (ANN), and MongoDB GridFS retraining.",
            ),
            (
                row2[0],
                "4. Community Hub",
                "Public discussions, replies, reactions, search, rule-based sentiment analysis, and verified permanent comment deletion in MongoDB Atlas.",
            ),
            (
                row2[1],
                "5. AI Assistant (Groq LLM)",
                "Interactive Data Science and Machine Learning tutor powered by Groq Chat Completions API with a bounded conversation context window.",
            ),
            (
                row2[2],
                "6. About & Methodology",
                "Source-verified documentation of datasets, analytical pipelines, system architecture, limitations, and future development plans.",
            ),
        ]
        for col, title, desc in feature_cards:
            with col:
                with st.container(border=True, height="stretch"):
                    st.markdown(f"**{title}**")
                    st.caption(desc)

    with tab_datasets:
        st.header("Datasets and Data Sources", anchor=False)
        st.write(
            "NusaInsight clearly distinguishes three data categories: "
            "**(1) Real-Time Datasets** from live public APIs, **(2) Periodically Updated Operational Data** "
            "stored in MongoDB Atlas, and **(3) Static / Historical Benchmark Datasets** for ML and ANN training."
        )

        st.subheader("1. Real-Time Datasets (Live Public APIs)", anchor=False)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Dataset": "Weather Observations (48h) & 7-Day Forecast",
                        "Provider": "Open-Meteo Weather Forecast API",
                        "Source URL": "https://api.open-meteo.com/v1/forecast",
                        "Attributes": "temperature_2m (°C), apparent_temperature (°C), relative_humidity_2m (%), precipitation (mm), pressure_msl (hPa), wind_speed_10m (km/h), weather_code",
                        "Period & Update Frequency": "Real-time + past 24h historical + next 24h/7d forecast (5-minute cache + manual Refresh)",
                    },
                    {
                        "Dataset": "Real-Time Air Quality (AQI & Pollutants)",
                        "Provider": "Open-Meteo Air Quality API",
                        "Source URL": "https://air-quality-api.open-meteo.com/v1/air-quality",
                        "Attributes": "pm2_5 (µg/m³), pm10 (µg/m³), ozone (µg/m³), nitrogen_dioxide (µg/m³), carbon_monoxide (µg/m³), us_aqi, european_aqi",
                        "Period & Update Frequency": "Real-time + past 24h historical + next 24h forecast (5-minute cache + manual Refresh)",
                    },
                    {
                        "Dataset": "Location Geocoding & Reverse Geocoding",
                        "Provider": "Open-Meteo Geocoding · BigDataCloud · OpenStreetMap Nominatim",
                        "Source URL": "https://geocoding-api.open-meteo.com/v1/search",
                        "Attributes": "city_regency, province, country, latitude, longitude, timezone",
                        "Period & Update Frequency": "On-demand when searching a city or authorizing browser GPS (1-hour cache)",
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Real-time public API data sources used on the Home dashboard",
        )

        st.subheader("2. Static & Historical Benchmark Datasets", anchor=False)
        builtin_df = pd.DataFrame(
            [
                {
                    "Dataset": item["name"],
                    "Provider": item["provider"],
                    "Category": item["category"],
                    "ML Task": item["task"],
                    "Records": f"{item['records']:,}",
                    "Features": item["features"],
                    "DL Suitable": "Yes" if item["dl_suitable"] else "No",
                    "Period": item["period"],
                    "Source URL": item["source_url"],
                }
                for item in BUILTIN_DATASET_METADATA
            ]
        )
        st.dataframe(
            builtin_df,
            width="stretch",
            hide_index=True,
            alt="Complete inventory of the 8 built-in static and historical datasets",
        )

        st.subheader("3. Operational & User Datasets (MongoDB Atlas)", anchor=False)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Collection": "community_posts",
                        "Data Type": "Operational (user discussions)",
                        "Stored Fields": "owner_id, author, text, created_at (UTC), likes, dislikes, replies, sentiment",
                        "Update Frequency": "Updated on every comment submit, edit, reply, reaction, or deletion",
                    },
                    {
                        "Collection": "custom_datasets & custom_data_<slug>_<id>",
                        "Data Type": "User-uploaded CSV datasets",
                        "Stored Fields": "Catalog metadata (task, target, features) and validated row documents (up to 20 MB / 50,000 rows)",
                        "Update Frequency": "Updated whenever a user uploads and saves a CSV in Dataset Explorer",
                    },
                    {
                        "Collection": "training_logs & model_artifacts (GridFS)",
                        "Data Type": "Model retraining logs & serialized pipelines",
                        "Stored Fields": "Parameters, evaluation metrics, UTC timestamp, and compressed `.joblib` model files",
                        "Update Frequency": "Updated whenever a retraining job completes",
                    },
                    {
                        "Collection": "dataset_uploads",
                        "Data Type": "Upload audit metadata",
                        "Stored Fields": "Filename, destination collection, row count, column list, UTC timestamp",
                        "Update Frequency": "Updated on every successful CSV upload",
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="MongoDB Atlas collections used by NusaInsight",
        )

    with tab_method:
        st.header("Analytical Methodology", anchor=False)
        st.write(
            "Every method documented below corresponds directly to the implemented source code "
            "(`app.py`, `data_utils.py`, `deep_learning_lab.py`, `realtime_data.py`, "
            "`mongodb_retraining.py`, and `ai_assistant.py`)."
        )

        method_steps = [
            (
                "01 · Data Collection",
                "Static benchmarks load via `scikit-learn` (`load_breast_cancer`, `load_iris`, `load_diabetes`, "
                "`fetch_california_housing`); UCI datasets load via `ucimlrepo.fetch_ucirepo()`; custom CSV files "
                "use automatic delimiter detection (`csv.Sniffer`); and live location data is fetched via HTTP GET "
                "from Open-Meteo REST APIs with a 10-second timeout and 5-minute TTL cache.",
            ),
            (
                "02 · Data Validation & Cleaning",
                "`data_utils.validate_dataframe()` checks missing values (`NaN`, `None`, and `?` markers), "
                "counts duplicate rows on original columns, and flags numeric outliers using the `1.5 × IQR` rule. "
                "Invalid or non-finite targets are removed before modeling, and `Heart Disease (UCI)` is binarized "
                "consistently into `No disease` (0) and `Heart disease` (>0).",
            ),
            (
                "03 · Leakage-Free Preprocessing",
                "Datasets are split via `train_test_split` (stratified for classification when each class has ≥2 samples) "
                "before fitting any transformer. Preprocessing is wrapped in `sklearn.pipeline.Pipeline` and "
                "`ColumnTransformer`: median imputation and `StandardScaler` for numeric columns, plus most-frequent "
                "imputation and `OneHotEncoder(handle_unknown='ignore')` for categorical columns.",
            ),
            (
                "04 · Exploratory Data Analysis & Visualization",
                "Dynamic descriptive statistics (mean, median, min, max, range, standard deviation, skewness, IQR), "
                "target distributions, numeric histograms with mean/median markers, categorical frequency charts, "
                "Pearson correlation heatmaps, 48-hour historical-vs-forecast trends, and multi-city regional comparisons.",
            ),
            (
                "05 · Classical Machine Learning & Retraining",
                "- **Regression:** `LinearRegression`, `Ridge(alpha=1.0)`, `Lasso(alpha=0.1)`, `DecisionTreeRegressor`, "
                "and `RandomForestRegressor` evaluated with **MAE**, **MSE**, **RMSE**, and **R²**.\n"
                "- **Classification:** `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` "
                "evaluated with **Accuracy**, **Weighted Precision**, **Weighted Recall**, **Weighted F1-score**, "
                "**Confusion Matrix**, and per-class **Classification Report**.\n"
                "- **Clustering:** `KMeans(n_init=10)` on standardized numeric features, evaluated with **Inertia** "
                "and **Silhouette Score**, visualized via **2D PCA** with explained variance ratios.\n"
                "- **Persistence:** Retrained pipelines are compressed with `joblib` and saved to MongoDB GridFS.",
            ),
            (
                "06 · Lightweight Deep Learning (Feedforward ANN)",
                "Implemented in `deep_learning_lab.py` using scikit-learn's `MLPClassifier` and `MLPRegressor` "
                "(Adam optimizer, configurable hidden layers, activation function, learning rate, and epochs) trained "
                "epoch-by-epoch via `partial_fit`. Datasets are filtered by suitability (Breast Cancer, California Housing, "
                "Wine Quality, Bank Marketing, and custom supervised CSVs with ≥500 rows; small/unsupervised datasets are excluded). "
                "A held-out 15% validation split tracks real per-epoch Loss and Accuracy/R² curves, while final evaluation "
                "uses an untouched Test split.",
            ),
            (
                "07 · Rule-Based Sentiment Analysis & Generative AI",
                "- **Community Sentiment:** `analyze_community_sentiment()` uses an English/Indonesian keyword lexicon "
                "with multi-word phrase matching and a 1-token negation window (`not`, `no`, `never`, `tidak`, `kurang`).\n"
                "- **AI Assistant:** Calls Groq Chat Completions API (`openai/gpt-oss-120b` default) with a Data Science "
                "tutor system prompt and a bounded 20-message history window.",
            ),
        ]

        for heading, body in method_steps:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.markdown(body)

        st.info(
            "**Transparency note:** Deep Learning is implemented as lightweight feedforward Artificial Neural "
            "Networks (`MLPClassifier` / `MLPRegressor`) suitable for tabular datasets and Streamlit Cloud memory limits. "
            "Convolutional networks (CNNs), recurrent networks (RNNs), and transformer fine-tuning are not implemented.",
            icon=":material/verified:",
        )

    with tab_arch:
        st.header("System Architecture & Limitations", anchor=False)
        st.write(
            "The diagram below reflects the actual runtime architecture connecting the Streamlit UI, "
            "Python processing modules, public APIs, scikit-learn ML/ANN engines, MongoDB Atlas, and Groq API."
        )

        architecture_mermaid = """
flowchart TD
    USER["User (Desktop and Mobile Browser)"]
    GEO["Browser Geolocation API (Opt-in via CCv2)"]
    UI["Streamlit Web UI (app.py and config.toml)"]

    USER --> UI
    USER -.->|"Explicit permission"| GEO
    GEO --> HOME

    UI --> HOME["Home Dashboard (home_dashboard.py)"]
    UI --> EXP["Dataset Explorer (app.py and custom_dataset_manager.py)"]
    UI --> ML["ML and Deep Learning Lab (app.py, deep_learning_lab.py, mongodb_retraining.py)"]
    UI --> COMM["Community Hub (app.py and CookieController)"]
    UI --> AI["AI Assistant (ai_assistant.py)"]
    UI --> DOC["About and Methodology (app.py)"]

    HOME --> RT["Real-Time Engine (realtime_data.py)"]
    RT --> OM["Open-Meteo API (Weather, Air Quality, Geocoding)"]
    RT --> REV["BigDataCloud and Nominatim Reverse Geocode"]

    HOME --> UTILS["Shared Core (data_utils.py)"]
    EXP --> UTILS
    ML --> UTILS
    COMM --> UTILS

    EXP --> DS["Dataset Loaders (scikit-learn and ucimlrepo)"]
    ML --> DS
    ML --> SKL["scikit-learn Pipeline, MLP ANN, PCA, and Joblib"]

    UTILS --> MONGO["MongoDB Atlas (datasphere DB and GridFS)"]
    AI --> GROQ["Groq LLM API (Chat Completions)"]
    HOME -.->|"Cached API status check"| GROQ

    HOME --> VIZ["Visualization Layer (Altair, Matplotlib, Seaborn, Mermaid)"]
    EXP --> VIZ
    ML --> VIZ
    COMM --> VIZ
"""
        if hasattr(st, "mermaid_chart"):
            st.mermaid_chart(
                architecture_mermaid,
                width="stretch",
                alt="NusaInsight system architecture connecting Streamlit UI, Python modules, Open-Meteo APIs, scikit-learn ML and ANN pipelines, MongoDB Atlas, and Groq AI",
            )
        else:
            st.markdown(f"```mermaid\n{architecture_mermaid}\n```")

        st.subheader("Current Limitations", anchor=False)
        st.markdown(
            "1. **External service dependency:** Live Open-Meteo weather/AQI data, UCI datasets, MongoDB Atlas, "
            "and Groq AI require active internet connectivity. When unavailable, honest status messages are shown.\n"
            "2. **Browser geolocation constraints:** GPS access depends on browser permissions and HTTPS context; "
            "manual location selection is always available as a direct fallback.\n"
            "3. **Lightweight tabular Deep Learning:** Feedforward MLP neural networks run synchronously on CPU "
            "for compatibility with Streamlit Cloud; image/text deep learning and GPU training are outside current scope.\n"
            "4. **Visitor identity in Community Hub:** Public visitors rely on browser cookies (`owner_id`) for "
            "self-deletion; if cookies are cleared, only an authenticated Administrator can remove older posts.\n"
            "5. **Lexicon-based sentiment:** Rule-based sentiment analysis cannot detect sarcasm or nuanced context."
        )

        st.subheader("Future Development", anchor=False)
        st.markdown(
            "- Add K-Fold Cross-Validation and interactive hyperparameter tuning in Machine Learning Lab.\n"
            "- Add an interactive inference view to run predictions directly from GridFS `.joblib` artifacts.\n"
            "- Integrate additional regional public APIs (such as BMKG seismic/weather feeds or BPS indicators).\n"
            "- Support OIDC user accounts (`st.login`) for cross-device comment ownership and saved experiments.\n"
            "- Evaluate trained NLP models (TF-IDF or pretrained transformers) to improve sentiment classification."
        )

    with tab_team:
        st.header("Development Team", anchor=False)
        st.write(
            "NusaInsight was developed collaboratively by **two students** in the Master of Data Science "
            "program at Universitas Kristen Satya Wacana (UKSW)."
        )

        adeste_uri = _load_portrait_data_uri("adeste.jpeg")
        octaviana_uri = _load_portrait_data_uri("octaviana.png")

        team_cards = [
            (
                "ADESTE CHARISMA LUMENVITHA ADHI",
                "Project Development & System Integration",
                "Contributed to architecture design, application engineering, MongoDB Atlas and real-time API integration, and cloud deployment.",
                adeste_uri,
                "A",
            ),
            (
                "OCTAVIANA AYU HARINI",
                "Data Science & Application Development",
                "Contributed to data validation, Machine Learning and Deep Learning modeling, analytical features, and documentation.",
                octaviana_uri,
                "O",
            ),
        ]

        team_html_parts: list[str] = []
        for member, role, contribution, photo_uri, initial in team_cards:
            if photo_uri:
                media_html = (
                    f'<div class="ni-team-photo-frame">'
                    f'  <img src="{photo_uri}" alt="Full-face portrait of {html.escape(member)}" '
                    f'  class="ni-team-photo">'
                    f'</div>'
                )
            else:
                media_html = f'<div class="ni-team-avatar-fallback">{html.escape(initial)}</div>'

            team_html_parts.append(
                f'<div class="ni-team-card">'
                f'  {media_html}'
                f'  <div class="ni-team-name">{html.escape(member)}</div>'
                f'  <div class="ni-team-role">{html.escape(role)}</div>'
                f'  <div class="ni-team-desc">{html.escape(contribution)}</div>'
                f'</div>'
            )

        st.html(
            f'<div class="ni-grid-wrap"><div class="ni-team-grid">{"".join(team_html_parts)}</div></div>'
        )

        st.divider()
        st.header("Acknowledgement", anchor=False)
        st.write(
            "We express our sincere gratitude to our lecturers for their guidance, feedback, and mentorship "
            "throughout the development of NusaInsight:"
        )
        lecturers = [
            "Prof. Hanna Arini Parhusip, M.Sc.nat",
            "Dr. Suryasatriya Trihandaru, M.Sc.nat",
            "Dr. Bambang Susanto, M.S.",
            "Prof. Dr. Eko Soediyono, M.Kom",
            "Denny Indrajaya, S.Si., M.Si.D",
        ]
        for lecturer in lecturers:
            st.markdown(f"- {lecturer}")
