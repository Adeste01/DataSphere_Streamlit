"""Custom CSV dataset management for NusaInsight.

Uploads are validated in Streamlit, persisted in MongoDB Atlas, and exposed through
load_custom_dataset() so Dataset Explorer, Machine Learning Lab, Home, and
MongoDB retraining share the same dataset catalog.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from data_utils import get_database


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 100


def get_custom_dataset_catalog() -> list[dict[str, Any]]:
    """Read custom dataset metadata; safe to call when MongoDB is unavailable."""
    db = get_database()
    if db is None:
        return []
    try:
        return list(
            db["custom_datasets"].find(
                {},
                {
                    "_id": 0,
                    "name": 1,
                    "name_key": 1,
                    "task": 1,
                    "target_column": 1,
                    "feature_columns": 1,
                    "row_count": 1,
                    "column_count": 1,
                    "numeric_feature_count": 1,
                    "filename": 1,
                    "collection_name": 1,
                    "created_at": 1,
                },
            ).sort("created_at", -1)
        )
    except Exception:
        return []


def load_custom_dataset(dataset_name: str):
    """Load one saved custom dataset in the same format as the built-in loader."""
    db = get_database()
    if db is None:
        raise ConnectionError(
            "MongoDB Atlas is not connected. Please configure and connect MongoDB first."
        )

    metadata = db["custom_datasets"].find_one(
        {"name": dataset_name},
        {
            "_id": 0,
            "collection_name": 1,
            "task": 1,
            "target_column": 1,
            "feature_columns": 1,
        },
    )
    if not metadata:
        raise ValueError(f"Custom dataset '{dataset_name}' was not found.")

    records = list(
        db[metadata["collection_name"]]
        .find({}, {"_id": 0, "row_index": 1, "values": 1})
        .sort("row_index", 1)
    )
    if not records:
        raise ValueError("The saved dataset does not contain any rows.")

    frame = pd.DataFrame([record["values"] for record in records])
    feature_names = list(metadata.get("feature_columns") or [])
    task = metadata.get("task")
    target_column = metadata.get("target_column")

    missing_features = [name for name in feature_names if name not in frame.columns]
    if missing_features:
        raise ValueError("Missing feature columns: " + ", ".join(missing_features))

    if task == "Classification":
        if not target_column or target_column not in frame.columns:
            raise ValueError("Classification target column was not found.")
        valid_target = frame[target_column].notna()
        frame = frame.loc[valid_target].copy()
        labels = frame[target_column].astype(str)
        frame["target"] = labels
        frame["class_name"] = labels
        target_names = sorted(labels.dropna().unique().tolist())

    elif task == "Regression":
        if not target_column or target_column not in frame.columns:
            raise ValueError("Regression target column was not found.")
        numeric_target = pd.to_numeric(frame[target_column], errors="coerce")
        valid = numeric_target.notna()
        frame = frame.loc[valid].copy()
        frame["target"] = numeric_target.loc[valid].astype(float)
        target_names = None

    else:
        target_names = None

    for column in feature_names:
        if column in frame.columns:
            converted = pd.to_numeric(frame[column], errors="coerce")
            original_non_null = int(frame[column].notna().sum())
            if original_non_null and int(converted.notna().sum()) == original_non_null:
                frame[column] = converted

    return frame.reset_index(drop=True), feature_names, target_names


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return slug.strip("_")[:48]


def _safe_json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    payload = frame.to_json(orient="records", date_format="iso")
    return json.loads(payload)


def detect_csv_delimiter(sample_text: str) -> str:
    """Detect CSV delimiter safely, including genuine tab characters."""
    try:
        return csv.Sniffer().sniff(sample_text, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def save_custom_dataset(
    name: str,
    frame: pd.DataFrame,
    task: str,
    target_column: str | None,
    filename: str,
) -> str:
    """Persist dataset rows and metadata to MongoDB Atlas, rolling back on failure."""
    db = get_database()
    if db is None:
        raise ConnectionError("MongoDB Atlas is not connected.")

    clean_name = str(name).strip()
    name_key = _slug(clean_name)
    if not name_key:
        raise ValueError("Please enter a valid dataset name.")
    if db["custom_datasets"].find_one({"name_key": name_key}):
        raise ValueError("This dataset name is already registered. Please choose another name.")

    if task not in {"Classification", "Regression", "Clustering"}:
        raise ValueError("Unsupported analysis task.")

    stored_frame = frame.copy()
    if target_column and target_column in stored_frame.columns:
        feature_columns = [
            column for column in stored_frame.columns if column != target_column
        ]
    else:
        target_column = None
        feature_columns = list(stored_frame.columns)

    if not feature_columns:
        raise ValueError("The dataset must contain at least one feature column.")

    numeric_feature_count = sum(
        pd.api.types.is_numeric_dtype(stored_frame[column])
        for column in feature_columns
    )
    if task in {"Regression", "Clustering"} and numeric_feature_count < (
        1 if task == "Regression" else 2
    ):
        raise ValueError("Not enough numeric features for the selected analysis task.")

    records = _safe_json_records(stored_frame)
    dataset_id = uuid.uuid4().hex[:10]
    collection_name = f"custom_data_{name_key}_{dataset_id}"
    data_collection = db[collection_name]

    metadata = {
        "name": clean_name,
        "name_key": name_key,
        "dataset_id": dataset_id,
        "filename": str(filename),
        "collection_name": collection_name,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_feature_count": int(numeric_feature_count),
        "task": task,
        "row_count": int(len(stored_frame)),
        "column_count": int(len(stored_frame.columns)),
        "created_at": datetime.now(timezone.utc),
    }

    try:
        for start in range(0, len(records), 1000):
            batch = records[start:start + 1000]
            data_collection.insert_many(
                [
                    {"row_index": start + offset, "values": record}
                    for offset, record in enumerate(batch)
                ],
                ordered=True,
            )

        db["custom_datasets"].insert_one(metadata)
        db["dataset_uploads"].insert_one(
            {
                "filename": str(filename),
                "dataset_name": clean_name,
                "collection": collection_name,
                "rows": int(len(stored_frame)),
                "columns": list(stored_frame.columns),
                "kind": "custom_dataset",
                "created_at": metadata["created_at"],
            }
        )
    except Exception:
        try:
            data_collection.drop()
        except Exception:
            pass
        try:
            db["custom_datasets"].delete_one({"dataset_id": dataset_id})
        except Exception:
            pass
        raise

    return clean_name


def render_dataset_upload_section(reserved_names: list[str] | None = None) -> None:
    """Render the custom CSV upload section at the bottom of Dataset Explorer."""
    reserved = {_slug(name) for name in (reserved_names or [])}
    catalog = get_custom_dataset_catalog()
    reserved.update(_slug(item.get("name", "")) for item in catalog)

    st.subheader("Upload & Test a Custom Dataset", anchor=False, icon=":material/upload_file:")
    st.caption(
        "Upload your own CSV file. It will be validated, stored in MongoDB Atlas, "
        "and made available in Dataset Explorer and Machine Learning Lab."
    )

    flash_saved = st.session_state.pop("ni_custom_dataset_saved_msg", None)
    if flash_saved:
        st.success(flash_saved, icon=":material/check_circle:")

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="custom_dataset_csv_upload",
        help="Maximum 20 MB, 50,000 rows, and 100 columns.",
    )
    if uploaded is None:
        st.info("Select a CSV file to preview and validate your dataset.")
        return

    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("File size exceeds the 20 MB limit.")
        return

    try:
        raw = uploaded.getvalue()
        sample_text = raw[:8192].decode("utf-8-sig", errors="replace")
        delimiter = detect_csv_delimiter(sample_text)
        try:
            preview = pd.read_csv(
                io.BytesIO(raw), sep=delimiter, encoding="utf-8-sig", low_memory=False
            )
        except UnicodeDecodeError:
            preview = pd.read_csv(
                io.BytesIO(raw), sep=delimiter, encoding="latin-1", low_memory=False
            )
    except Exception as exc:
        st.error(f"Unable to read the CSV file: {exc}")
        return

    preview.columns = [str(column).strip() for column in preview.columns]
    preview = preview.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if preview.empty:
        st.error("The CSV contains no data after removing empty rows and columns.")
        return
    if len(preview) < 10:
        st.error("The dataset must contain at least 10 rows.")
        return
    if len(preview) > MAX_ROWS:
        st.error("The dataset exceeds the 50,000-row limit.")
        return
    if len(preview.columns) > MAX_COLUMNS:
        st.error("The dataset exceeds the 100-column limit.")
        return
    if not preview.columns.is_unique or any(not column for column in preview.columns):
        st.error("All column names must be unique and non-empty.")
        return

    st.markdown("**1. Dataset settings**")
    name_col, task_col = st.columns([1.2, 1], gap="medium")
    with name_col:
        dataset_name = st.text_input(
            "Dataset name",
            value=os.path.splitext(uploaded.name)[0],
            key="custom_dataset_name_input",
        ).strip()
    with task_col:
        task = st.selectbox(
            "Analysis task",
            ["Classification", "Regression", "Clustering"],
            key="custom_dataset_task_input",
        )

    name_key = _slug(dataset_name)
    valid = True
    if not name_key:
        st.error("Enter a valid dataset name.")
        valid = False
    elif name_key in reserved:
        st.error("This dataset name is already registered. Choose a different name.")
        valid = False

    target_column = None
    feature_columns = list(preview.columns)
    target_values = None
    if task in {"Classification", "Regression"}:
        target_column = st.selectbox(
            "Target column",
            list(preview.columns),
            index=len(preview.columns) - 1,
            key="custom_dataset_target_input",
            help="Select the column containing the label or numeric value to predict.",
        )
        feature_columns = [
            column for column in preview.columns if column != target_column
        ]
        if not feature_columns:
            st.error("The dataset must include at least one feature column.")
            valid = False

        target_values = preview[target_column]
        if target_values.isna().any():
            st.error(
                "The target column contains missing values. Clean those rows in your CSV "
                "before uploading again."
            )
            valid = False

        if task == "Classification":
            if target_values.nunique(dropna=True) < 2:
                st.error("Classification requires at least two target classes.")
                valid = False
        else:
            numeric_target = pd.to_numeric(target_values, errors="coerce")
            numeric_target = numeric_target.replace([float("inf"), float("-inf")], pd.NA)
            if numeric_target.isna().any():
                st.error("Regression targets must all be valid finite numbers.")
                valid = False
            else:
                preview[target_column] = numeric_target
            numeric_features = sum(
                pd.api.types.is_numeric_dtype(preview[column])
                for column in feature_columns
            )
            if numeric_features < 1:
                st.error("Regression requires at least one numeric feature.")
                valid = False
    else:
        numeric_features = sum(
            pd.api.types.is_numeric_dtype(preview[column])
            for column in feature_columns
        )
        if numeric_features < 2:
            st.error("Clustering requires at least two numeric features.")
            valid = False

    if task == "Classification" and target_values is not None:
        class_counts = target_values.value_counts(dropna=False)
        if len(class_counts) > 50:
            st.warning(
                "The target has more than 50 distinct classes. Verify that this column "
                "is truly categorical."
            )

    missing_percent = float(preview.isna().mean().mean() * 100)
    if missing_percent > 60:
        st.warning(
            f"{missing_percent:.1f}% of values are missing. Review data quality "
            "before saving or training a model."
        )

    st.markdown("**2. Preview and quality check**")
    duplicate_count = int(preview.duplicated().sum())
    stat_a, stat_b, stat_c, stat_d = st.columns(4, gap="small")
    stat_a.metric("Rows", f"{len(preview):,}", border=True, height="stretch")
    stat_b.metric("Columns", f"{len(preview.columns):,}", border=True, height="stretch")
    stat_c.metric("Missing Values", f"{int(preview.isna().sum().sum()):,}", border=True, height="stretch")
    stat_d.metric("Duplicate Rows", f"{duplicate_count:,}", border=True, height="stretch")

    st.dataframe(
        preview.head(10),
        width="stretch",
        hide_index=True,
        alt="Preview of the first 10 rows from the uploaded CSV file",
    )
    st.caption(
        f"Detected delimiter: `{delimiter}` · Task: {task} · "
        + (f"Target: {target_column}" if target_column else "Unsupervised (no target)")
        + f" · Features: {len(feature_columns)}"
    )

    db = get_database()
    if db is None:
        st.warning(
            "Preview loaded successfully, but MongoDB Atlas is not connected. "
            "Connect MongoDB to save custom datasets."
        )

    if st.button(
        "Validate & Save to MongoDB",
        type="primary",
        width="stretch",
        disabled=(not valid or db is None),
        key="custom_dataset_save_button",
        icon=":material/cloud_upload:",
    ):
        try:
            with st.spinner("Validating and saving dataset to MongoDB Atlas..."):
                saved_name = save_custom_dataset(
                    dataset_name,
                    preview,
                    task,
                    target_column,
                    uploaded.name,
                )
            st.session_state["ni_custom_dataset_saved_msg"] = (
                f"Dataset '{saved_name}' was saved to MongoDB Atlas and is now available "
                "in Dataset Explorer and Machine Learning Lab."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to save dataset: {exc}")
