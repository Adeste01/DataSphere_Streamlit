"""MongoDB Atlas connection, data overview, versioned GridFS artifact storage, and model retraining."""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from bson import ObjectId
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from custom_dataset_manager import get_custom_dataset_catalog
from data_utils import (
    BUILTIN_DATASET_METADATA,
    RETRAINING_MODEL_CATALOG,
    build_preprocessor,
    format_metric_number,
    format_timestamp_wib,
    get_database_status,
    prepare_ml_features_and_target,
)


REQUIRED_COLLECTIONS = {
    "community_posts": "Public comments, replies, and reactions",
    "training_logs": "Retraining history, parameters, and metrics",
    "dataset_uploads": "Metadata for uploaded CSV files",
    "custom_datasets": "Catalog of user-uploaded custom datasets",
}

MIN_ANN_ROWS = 500


def get_compatible_retraining_datasets(
    task: str,
    custom_catalog: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return genuinely compatible datasets (built-in + custom) for a given ML task."""
    compatible: list[dict[str, Any]] = []

    for item in BUILTIN_DATASET_METADATA:
        item_task = str(item["task"])
        if task == "Regression" and "Regression" in item_task:
            compatible.append(
                {
                    "name": item["name"],
                    "records": int(item["records"]),
                    "features": int(item["features"]),
                    "dl_suitable": bool(item.get("dl_suitable")),
                    "source": "Built-in",
                }
            )
        elif task == "Classification" and "Classification" in item_task:
            compatible.append(
                {
                    "name": item["name"],
                    "records": int(item["records"]),
                    "features": int(item["features"]),
                    "dl_suitable": bool(item.get("dl_suitable")),
                    "source": "Built-in",
                }
            )
        elif task == "Clustering" and int(item["features"]) >= 2:
            # All built-in datasets here have >= 4 numeric features (Bank Marketing has 7 numeric features).
            compatible.append(
                {
                    "name": item["name"],
                    "records": int(item["records"]),
                    "features": int(item["features"]),
                    "dl_suitable": False,
                    "source": "Built-in",
                }
            )

    for item in custom_catalog:
        name = item.get("name")
        c_task = str(item.get("task") or "")
        rows = int(item.get("row_count") or 0)
        num_feats = int(item.get("numeric_feature_count") or 0)
        total_feats = int(len(item.get("feature_columns") or []))
        if not name:
            continue
        if task == "Regression" and c_task == "Regression":
            compatible.append(
                {
                    "name": name,
                    "records": rows,
                    "features": total_feats,
                    "dl_suitable": rows >= MIN_ANN_ROWS and num_feats >= 2,
                    "source": "Custom (MongoDB)",
                }
            )
        elif task == "Classification" and c_task == "Classification":
            compatible.append(
                {
                    "name": name,
                    "records": rows,
                    "features": total_feats,
                    "dl_suitable": rows >= MIN_ANN_ROWS and num_feats >= 2,
                    "source": "Custom (MongoDB)",
                }
            )
        elif task == "Clustering" and num_feats >= 2:
            # Any custom dataset (Clustering, Classification, or Regression) with >= 2 numeric features
            # can be clustered unsupervised by ignoring the label column.
            compatible.append(
                {
                    "name": name,
                    "records": rows,
                    "features": num_feats,
                    "dl_suitable": False,
                    "source": "Custom (MongoDB)",
                }
            )

    return compatible


def get_compatible_algorithms_for_dataset(
    task: str,
    dataset_info: dict[str, Any],
) -> tuple[list[str], str | None]:
    """Filter algorithms to those genuinely appropriate for the chosen dataset."""
    all_models = list(RETRAINING_MODEL_CATALOG[task])
    if task in {"Regression", "Classification"} and not dataset_info.get("dl_suitable", False):
        filtered = [m for m in all_models if "Neural Network" not in m]
        note = (
            f"Neural Network (MLP) is disabled for **{dataset_info['name']}** "
            f"({dataset_info['records']:,} records) because tabular neural networks require "
            f"at least {MIN_ANN_ROWS:,} records for reliable generalization."
        )
        return filtered, note
    return all_models, None


def build_compatibility_audit_table(
    custom_catalog: list[dict[str, Any]],
) -> pd.DataFrame:
    """Explain dataset compatibility across Regression, Classification, Clustering, and ANN."""
    rows: list[dict[str, Any]] = []
    for item in BUILTIN_DATASET_METADATA:
        t = str(item["task"])
        reg_ok = "Yes" if "Regression" in t else "No (categorical target)"
        cls_ok = "Yes" if "Classification" in t else "No (continuous numeric target)"
        clu_ok = "Yes (numeric features)"
        ann_ok = "Yes" if item.get("dl_suitable") else f"No (<{MIN_ANN_ROWS} records)"
        rows.append(
            {
                "Dataset": item["name"],
                "Records": f"{item['records']:,}",
                "Regression": reg_ok,
                "Classification": cls_ok,
                "Clustering": clu_ok,
                "ANN (MLP)": ann_ok,
            }
        )
    for item in custom_catalog:
        if not item.get("name"):
            continue
        c_task = str(item.get("task") or "")
        rows_n = int(item.get("row_count") or 0)
        num_f = int(item.get("numeric_feature_count") or 0)
        rows.append(
            {
                "Dataset": f"{item['name']} (Custom)",
                "Records": f"{rows_n:,}",
                "Regression": "Yes" if c_task == "Regression" else f"No (configured as {c_task})",
                "Classification": "Yes" if c_task == "Classification" else f"No (configured as {c_task})",
                "Clustering": "Yes" if num_f >= 2 else "No (<2 numeric features)",
                "ANN (MLP)": (
                    "Yes"
                    if (c_task in {"Regression", "Classification"} and rows_n >= MIN_ANN_ROWS and num_f >= 2)
                    else f"No (needs supervised task & >={MIN_ANN_ROWS} rows)"
                ),
            }
        )
    return pd.DataFrame(rows)


def _persist_model(db, model, metadata: dict[str, Any]) -> tuple[str, str, int]:
    """Persist a fitted scikit-learn pipeline in GridFS with a unique versioned filename.

    Never overwrites existing artifacts. Returns (artifact_id, unique_filename, size_bytes).
    """
    from gridfs import GridFS

    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    payload = buffer.getvalue()

    ts_slug = metadata["created_at"].strftime("%Y%m%dT%H%M%SZ")
    unique_suffix = uuid.uuid4().hex[:8]
    safe_task = metadata["task"].lower().replace(" ", "_")
    safe_ds = metadata["dataset"].lower().replace(" ", "_").replace("(", "").replace(")", "")
    safe_model = metadata["model_name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
    unique_filename = f"{safe_task}_{safe_ds}_{safe_model}_{ts_slug}_{unique_suffix}.joblib"

    fs = GridFS(db, collection="model_artifacts")
    file_id = fs.put(
        payload,
        filename=unique_filename,
        content_type="application/octet-stream",
        metadata={
            "task": metadata["task"],
            "dataset": metadata["dataset"],
            "model_name": metadata["model_name"],
            "version_tag": f"{ts_slug}-{unique_suffix}",
            "created_at": metadata["created_at"],
            "size_bytes": len(payload),
        },
    )
    return str(file_id), unique_filename, len(payload)


def load_and_verify_artifact(db, artifact_id: str) -> dict[str, Any]:
    """Load a stored `.joblib` model pipeline back from GridFS and inspect it."""
    from gridfs import GridFS

    if not ObjectId.is_valid(artifact_id):
        raise ValueError("Invalid GridFS artifact ID.")
    fs = GridFS(db, collection="model_artifacts")
    grid_out = fs.get(ObjectId(artifact_id))
    raw_bytes = grid_out.read()
    loaded_pipeline = joblib.load(io.BytesIO(raw_bytes))

    steps = []
    estimator_name = type(loaded_pipeline).__name__
    if hasattr(loaded_pipeline, "named_steps"):
        steps = [f"{k}: {type(v).__name__}" for k, v in loaded_pipeline.named_steps.items()]
        if "model" in loaded_pipeline.named_steps:
            estimator_name = type(loaded_pipeline.named_steps["model"]).__name__

    return {
        "artifact_id": artifact_id,
        "filename": grid_out.filename,
        "size_kb": round(len(raw_bytes) / 1024, 2),
        "estimator": estimator_name,
        "pipeline_steps": steps,
        "raw_bytes": raw_bytes,
        "metadata": grid_out.metadata or {},
    }


def _run_retraining(
    load_dataset,
    task: str,
    dataset_name: str,
    model_name: str,
    test_size: float,
    random_state: int,
    n_clusters: int,
):
    """Run leakage-free retraining using Pipeline fitted strictly on X_train."""
    frame, feature_names, _ = load_dataset(dataset_name)
    X, y, numeric_cols, categorical_cols = prepare_ml_features_and_target(
        frame, feature_names, task
    )
    metrics: dict[str, float] = {}

    if task == "Regression":
        assert y is not None
        needs_scaling = model_name in {
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "Neural Network (MLP Regressor)",
        }
        preprocessor = build_preprocessor(
            numeric_cols, categorical_cols, scale_numeric=needs_scaling
        )
        if model_name == "Linear Regression":
            estimator = LinearRegression()
        elif model_name == "Ridge Regression":
            estimator = Ridge(alpha=1.0)
        elif model_name == "Lasso Regression":
            estimator = Lasso(alpha=0.1, max_iter=10000)
        elif model_name == "Decision Tree":
            estimator = DecisionTreeRegressor(random_state=random_state)
        elif model_name == "Neural Network (MLP Regressor)":
            if len(X) < MIN_ANN_ROWS:
                raise ValueError(
                    f"Neural Network requires at least {MIN_ANN_ROWS} valid records."
                )
            batch_sz = 32 if len(X) < 2000 else 128
            estimator = MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                batch_size=batch_sz,
                max_iter=200,
                early_stopping=(len(X) >= 2000),
                random_state=random_state,
            )
        else:
            estimator = RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )

        model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        mse = float(mean_squared_error(y_test, prediction))
        metrics = {
            "MAE": float(mean_absolute_error(y_test, prediction)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_test, prediction)),
        }
        train_rows, test_rows = len(X_train), len(X_test)

    elif task == "Classification":
        assert y is not None
        stratify = y if int(y.value_counts().min()) >= 2 else None
        needs_scaling = model_name in {
            "Logistic Regression",
            "Neural Network (MLP Classifier)",
        }
        preprocessor = build_preprocessor(
            numeric_cols, categorical_cols, scale_numeric=needs_scaling
        )
        if model_name == "Logistic Regression":
            estimator = LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=random_state
            )
        elif model_name == "Decision Tree":
            estimator = DecisionTreeClassifier(
                random_state=random_state, class_weight="balanced"
            )
        elif model_name == "Neural Network (MLP Classifier)":
            if len(X) < MIN_ANN_ROWS:
                raise ValueError(
                    f"Neural Network requires at least {MIN_ANN_ROWS} valid records."
                )
            batch_sz = 32 if len(X) < 2000 else 128
            estimator = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                batch_size=batch_sz,
                max_iter=200,
                early_stopping=(len(X) >= 2000),
                random_state=random_state,
            )
        else:
            estimator = RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=random_state,
                class_weight="balanced",
                n_jobs=-1,
            )

        model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        metrics = {
            "Accuracy": float(accuracy_score(y_test, prediction)),
            "Precision": float(
                precision_score(y_test, prediction, average="weighted", zero_division=0)
            ),
            "Recall": float(
                recall_score(y_test, prediction, average="weighted", zero_division=0)
            ),
            "F1": float(
                f1_score(y_test, prediction, average="weighted", zero_division=0)
            ),
        }
        train_rows, test_rows = len(X_train), len(X_test)

    else:
        if len(X) <= n_clusters:
            raise ValueError(
                f"Row count ({len(X)}) must be greater than the number of clusters ({n_clusters})."
            )
        preprocessor = build_preprocessor(numeric_cols, [], scale_numeric=True)
        model = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
            ]
        )
        labels = model.fit_predict(X)
        X_scaled = model.named_steps["preprocessor"].transform(X)
        metrics = {"Inertia": float(model.named_steps["model"].inertia_)}
        unique_labels = len(set(labels))
        if 1 < unique_labels < len(labels):
            # Sample silhouette on very large datasets (>10,000 rows) to keep computation fast and memory-safe.
            sample_sz = 5000 if len(labels) > 10000 else None
            metrics["Silhouette"] = float(
                silhouette_score(
                    X_scaled, labels, sample_size=sample_sz, random_state=random_state
                )
            )
        train_rows, test_rows = len(X), 0

    return model, metrics, len(X), len(X.columns), train_rows, test_rows


def render_mongodb_retraining(load_dataset):
    """Render the MongoDB & Retraining workspace inside Machine Learning Lab."""
    st.markdown(
        '<div class="ds-eyebrow">NUSAINSIGHT · DATABASE MANAGEMENT &amp; ARTIFACT STORAGE</div>',
        unsafe_allow_html=True,
    )
    st.subheader("MongoDB & Model Retraining", anchor=False, icon=":material/database:")
    st.caption(
        "Monitor MongoDB Atlas connectivity, inspect collections, retrain compatible datasets with "
        "leakage-free pipelines, and verify versioned `.joblib` artifacts stored in GridFS."
    )

    db, mongo_status, database_name, safe_hint = get_database_status()
    connected = db is not None

    collection_names: list[str] = []
    total_docs: int | None = None
    if connected:
        try:
            collection_names = [
                n for n in db.list_collection_names() if not n.startswith("system.")
            ]
            total_docs = sum(db[n].count_documents({}) for n in collection_names)
        except Exception:
            collection_names = []
            total_docs = None

    status_col, db_col, collection_col = st.columns(3, gap="medium")
    status_col.metric("MongoDB Status", mongo_status, border=True, height="stretch")
    db_col.metric("Database", database_name, border=True, height="stretch")
    collection_col.metric(
        "Total Documents",
        f"{total_docs:,}" if total_docs is not None else "—",
        border=True,
        height="stretch",
    )

    if connected:
        st.success(
            "MongoDB Atlas connection is active. This workspace shares the same database "
            "as Home, Dataset Explorer, and Community Hub.",
            icon=":material/check_circle:",
        )
    elif mongo_status == "Unavailable":
        st.warning(safe_hint, icon=":material/warning:")
    else:
        st.error(safe_hint, icon=":material/error:")

    setup_tab, data_tab, retrain_tab = st.tabs(
        ["Connection & Setup", "Database & Data", "Model Retraining & Artifacts"]
    )

    with setup_tab:
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            st.subheader("How to connect MongoDB Atlas", anchor=False)
            steps = [
                (
                    "1. Create a cluster",
                    "Sign in to MongoDB Atlas, create a project, and deploy a cluster (Free tier is sufficient).",
                ),
                (
                    "2. Configure Network Access",
                    "Open Security → Network Access → Add IP Address and allow your server outbound IP.",
                ),
                (
                    "3. Create a Database User",
                    "Open Security → Database Access → Add New Database User with readWrite permission on `datasphere`.",
                ),
                (
                    "4. Copy the connection string",
                    "Choose Connect → Drivers → Python and copy the `mongodb+srv://` URI with your database credentials.",
                ),
                (
                    "5. Store in Streamlit Secrets",
                    "Save the URI only in `.streamlit/secrets.toml` or Streamlit Cloud Secrets. Never commit secrets to Git.",
                ),
                (
                    "6. Restart & verify",
                    "Restart Streamlit. The status card above updates to Connected automatically.",
                ),
            ]
            for title, detail in steps:
                st.markdown(f"**{title}**")
                st.caption(detail)

        with right:
            st.subheader("Local configuration", anchor=False)
            st.caption("Create `.streamlit/secrets.toml` in the same folder as `app.py`:")
            st.code(
                'mongo_uri = "mongodb+srv://USERNAME:PASSWORD@CLUSTER.mongodb.net/?retryWrites=true&w=majority"\n'
                'mongo_database = "datasphere"',
                language="toml",
            )
            st.info(
                "Home, Dataset Explorer, Community Hub, and Retraining all share the `mongo_uri` "
                "and `mongo_database` settings."
            )
            st.markdown("**For Streamlit Community Cloud**")
            st.caption(
                "Open App → Settings → Secrets and paste the same TOML keys. Never upload `secrets.toml` to GitHub."
            )
            if connected:
                st.success("MongoDB ping (`admin.command('ping')`) succeeded.")
            if st.button(
                "Test read/write permission",
                disabled=not connected,
                type="secondary",
                key="mongo_write_test",
                icon=":material/verified:",
            ):
                try:
                    check = db["connection_checks"]
                    test_doc = {
                        "created_at": datetime.now(timezone.utc),
                        "purpose": "temporary_connection_test",
                    }
                    inserted = check.insert_one(test_doc)
                    verified = check.find_one({"_id": inserted.inserted_id}) is not None
                    check.delete_one({"_id": inserted.inserted_id})
                    if verified:
                        st.success("Read and write permissions verified. Temporary document deleted.")
                    else:
                        st.warning("Temporary document could not be read back.")
                except Exception as exc:
                    st.error(f"Read/write check failed ({type(exc).__name__}).")

        with st.expander("Connection troubleshooting"):
            st.markdown(
                "- **Authentication failed:** Make sure you use an Atlas Database User, not your Atlas web login.\n"
                "- **DNS / SRV error:** Ensure the URI starts with `mongodb+srv://` and `pymongo[srv]` is installed.\n"
                "- **IP not allowed:** Add your outbound IP in Atlas Network Access.\n"
                "- **Special characters in password:** URL-encode characters such as `@`, `:`, `/`, `#`, or `%`.\n"
                "- **Secrets not loaded:** Run `streamlit run app.py` from the project directory and restart after editing."
            )

    with data_tab:
        if not connected:
            st.info("Connect MongoDB Atlas first to inspect collections and upload CSV data.")
        else:
            st.subheader("Database collections", anchor=False)
            rows = []
            for name in sorted(collection_names):
                try:
                    rows.append({"Collection": name, "Documents": db[name].count_documents({})})
                except Exception:
                    rows.append({"Collection": name, "Documents": "Unreadable"})
            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    width="stretch",
                    hide_index=True,
                    alt="List of collections and document counts in MongoDB Atlas",
                )
            else:
                st.info("No collections have been created in this database yet.")

            st.markdown("**Core NusaInsight collections**")
            info_cols = st.columns(len(REQUIRED_COLLECTIONS), gap="small")
            for col, (name, description) in zip(info_cols, REQUIRED_COLLECTIONS.items()):
                with col:
                    exists = name in collection_names
                    with st.container(border=True, height="stretch"):
                        st.markdown(f"**`{name}`**")
                        st.caption(description)
                        if exists:
                            st.badge("Available", icon=":material/check:", color="green")
                        else:
                            st.badge("Pending", icon=":material/schedule:", color="gray")

            st.divider()
            st.subheader("Upload raw CSV to a MongoDB collection", anchor=False)
            st.caption(
                "Stores raw CSV rows in a MongoDB collection and logs metadata in `dataset_uploads`. "
                "To make an uploaded CSV selectable in Dataset Explorer, Machine Learning Lab, and "
                "Model Retraining, upload it through **Dataset Explorer → Upload & Test a Custom Dataset** "
                "so its task type and target column are validated and registered in `custom_datasets`."
            )
            csv_flash = st.session_state.pop("ni_mongo_csv_flash", None)
            if csv_flash:
                st.success(csv_flash, icon=":material/check_circle:")

            uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="mongo_csv_upload")
            if uploaded is not None:
                try:
                    uploaded_df = pd.read_csv(uploaded)
                    st.caption(
                        f"Preview: {len(uploaded_df):,} rows × {len(uploaded_df.columns)} columns"
                    )
                    st.dataframe(
                        uploaded_df.head(8),
                        width="stretch",
                        hide_index=True,
                        alt="Preview of CSV data to store in MongoDB",
                    )
                    if len(uploaded_df) > 10000:
                        st.warning("Maximum 10,000 rows per upload in this module.")
                    collection_key = st.text_input(
                        "Target collection name",
                        value="uploaded_dataset",
                        key="mongo_upload_collection",
                    )
                    collection_key = collection_key.strip().replace(" ", "_")
                    valid_collection = bool(collection_key) and collection_key.replace("_", "").isalnum()
                    if st.button(
                        "Save CSV to MongoDB",
                        type="primary",
                        disabled=(
                            len(uploaded_df) == 0
                            or len(uploaded_df) > 10000
                            or not valid_collection
                        ),
                        key="mongo_save_csv",
                        icon=":material/cloud_upload:",
                    ):
                        try:
                            records = json.loads(
                                uploaded_df.to_json(orient="records", date_format="iso")
                            )
                            result = db[collection_key].insert_many(records, ordered=False)
                            db["dataset_uploads"].insert_one(
                                {
                                    "filename": uploaded.name,
                                    "collection": collection_key,
                                    "rows": len(result.inserted_ids),
                                    "columns": uploaded_df.columns.tolist(),
                                    "created_at": datetime.now(timezone.utc),
                                }
                            )
                            st.session_state["ni_mongo_csv_flash"] = (
                                f"{len(result.inserted_ids):,} rows saved to `{collection_key}`."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to save CSV: {exc}")
                except Exception as exc:
                    st.error(f"Unable to read CSV file: {exc}")

    with retrain_tab:
        st.subheader("Model retraining and versioned artifact storage", anchor=False)
        st.caption(
            "Every retrained pipeline is fitted strictly on the training split, serialized as a "
            "uniquely versioned `.joblib` file in MongoDB GridFS (never overwriting previous artifacts), "
            "verified via round-trip load, and recorded in `training_logs`."
        )

        custom_catalog = get_custom_dataset_catalog()

        with st.expander("Dataset & algorithm compatibility matrix", icon=":material/fact_check:"):
            st.dataframe(
                build_compatibility_audit_table(custom_catalog),
                width="stretch",
                hide_index=True,
                alt="Compatibility matrix explaining which datasets can be retrained for each task and algorithm",
            )
            st.caption(
                "Note: Datasets uploaded only as raw collections under `Database & Data` lack a "
                "validated task and target column. Upload custom datasets via Dataset Explorer to "
                "register them for retraining."
            )

        if not connected:
            st.info(
                "An active MongoDB Atlas connection is required to persist retrained model artifacts and logs."
            )
        else:
            last_result = st.session_state.get("ni_last_retrain_result")
            if last_result:
                st.success(
                    f"Retrained **{last_result['model_name']}** on **{last_result['dataset']}**. "
                    f"Artifact `{last_result['filename']}` ({last_result['size_kb']:.1f} KB) was saved "
                    "to MongoDB GridFS and verified via load-back.",
                    icon=":material/check_circle:",
                )
                saved_metrics = last_result.get("metrics", {})
                if saved_metrics:
                    metric_cols = st.columns(max(1, len(saved_metrics)), gap="small")
                    for col, (metric_name, metric_value) in zip(
                        metric_cols, saved_metrics.items()
                    ):
                        with col:
                            display = (
                                format_metric_number(metric_value, metric_name)
                                if isinstance(metric_value, (float, int))
                                else str(metric_value)
                            )
                            st.metric(metric_name, display, border=True, height="stretch")
                st.caption(
                    f"Artifact ID: `{last_result['artifact_id']}` · "
                    f"Valid samples: {last_result['sample_count']:,} "
                    f"(Train: {last_result['train_rows']:,}, Test: {last_result['test_rows']:,}) · "
                    f"Features: {last_result['feature_count']}"
                )

            task = st.selectbox(
                "Task type",
                ["Regression", "Classification", "Clustering"],
                key="mongo_retrain_task",
            )
            compat_datasets = get_compatible_retraining_datasets(task, custom_catalog)
            compat_lookup = {d["name"]: d for d in compat_datasets}
            dataset_names = [d["name"] for d in compat_datasets]

            col_a, col_b, col_c = st.columns(3, gap="medium")
            with col_a:
                dataset_name = st.selectbox("Compatible dataset", dataset_names, key="mongo_retrain_dataset")
            selected_ds_info = compat_lookup[dataset_name]
            models, algo_note = get_compatible_algorithms_for_dataset(task, selected_ds_info)
            with col_b:
                model_name = st.selectbox("Algorithm", models, key="mongo_retrain_model")
            with col_c:
                random_state = int(
                    st.number_input("Random state", 0, 999999, 42, key="mongo_retrain_seed")
                )

            if algo_note:
                st.caption(algo_note)

            if task == "Clustering":
                n_clusters = st.slider("Number of clusters (K)", 2, 10, 3, key="mongo_retrain_k")
                test_size = 0.0
            else:
                n_clusters = 3
                test_size = st.slider(
                    "Test split ratio", 0.10, 0.40, 0.20, 0.05, key="mongo_retrain_test_size"
                )

            if st.button(
                "Run Retraining & Save Versioned Artifact",
                type="primary",
                key="mongo_run_retraining",
                icon=":material/model_training:",
            ):
                try:
                    with st.spinner("Training model, storing artifact in GridFS, and verifying load-back..."):
                        (
                            model,
                            metrics,
                            sample_count,
                            feature_count,
                            train_rows,
                            test_rows,
                        ) = _run_retraining(
                            load_dataset,
                            task,
                            dataset_name,
                            model_name,
                            float(test_size),
                            random_state,
                            int(n_clusters),
                        )
                        now = datetime.now(timezone.utc)
                        meta = {
                            "task": task,
                            "dataset": dataset_name,
                            "model_name": model_name,
                            "created_at": now,
                        }
                        artifact_id, unique_filename, size_bytes = _persist_model(db, model, meta)
                        # Verify round-trip load immediately after persistence
                        verified_info = load_and_verify_artifact(db, artifact_id)

                        log = {
                            "created_at": now,
                            "task": task,
                            "dataset": dataset_name,
                            "model_name": model_name,
                            "sample_count": int(sample_count),
                            "feature_count": int(feature_count),
                            "train_rows": int(train_rows),
                            "test_rows": int(test_rows),
                            "test_size": float(test_size),
                            "random_state": int(random_state),
                            "metrics": metrics,
                            "artifact_file_id": artifact_id,
                            "artifact_filename": unique_filename,
                            "artifact_size_bytes": int(size_bytes),
                            "verified_estimator": verified_info["estimator"],
                            "status": "completed",
                        }
                        db["training_logs"].insert_one(log)
                    st.session_state["ni_last_retrain_result"] = {
                        "dataset": dataset_name,
                        "model_name": model_name,
                        "metrics": metrics,
                        "artifact_id": artifact_id,
                        "filename": unique_filename,
                        "size_kb": round(size_bytes / 1024, 2),
                        "sample_count": sample_count,
                        "feature_count": feature_count,
                        "train_rows": train_rows,
                        "test_rows": test_rows,
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Retraining or persistence failed: {exc}")

            st.divider()
            st.subheader("Retraining history", anchor=False)
            logs: list[dict[str, Any]] = []
            try:
                logs = list(
                    db["training_logs"].find({}, {"_id": 0}).sort("created_at", -1).limit(20)
                )
                if logs:
                    view_rows = []
                    for item in logs:
                        item_metrics = item.get("metrics", {}) or {}
                        view_rows.append(
                            {
                                "Timestamp (UTC+7)": format_timestamp_wib(item.get("created_at")),
                                "Dataset": item.get("dataset"),
                                "Task": item.get("task"),
                                "Model": item.get("model_name"),
                                "Metrics": ", ".join(
                                    f"{k}: {format_metric_number(v, k)}"
                                    if isinstance(v, (int, float))
                                    else f"{k}: {v}"
                                    for k, v in item_metrics.items()
                                ),
                                "Artifact": item.get("artifact_filename") or item.get("artifact_file_id", "—"),
                                "Status": item.get("status", "—"),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(view_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Table of the 20 most recent model retraining runs in MongoDB Atlas",
                    )
                else:
                    st.info("No retraining history yet. Run your first retraining job above.")
            except Exception as exc:
                st.warning(f"Unable to read retraining history ({type(exc).__name__}).")

            # --- Saved Model Artifacts Inspector & Loader ---
            st.divider()
            st.subheader("Saved Model Artifacts (GridFS)", anchor=False)
            st.caption(
                "Load any stored `.joblib` pipeline from MongoDB GridFS to verify integrity or download it."
            )
            artifact_entries = [
                item for item in logs if item.get("artifact_file_id")
            ]
            if not artifact_entries:
                st.info("No saved model artifacts are available yet.")
            else:
                options = [
                    f"{item.get('dataset')} · {item.get('model_name')} · "
                    f"{format_timestamp_wib(item.get('created_at'))} ({str(item['artifact_file_id'])[-6:]})"
                    for item in artifact_entries
                ]
                pick_idx = st.selectbox(
                    "Select a stored artifact",
                    options=list(range(len(options))),
                    format_func=lambda idx: options[idx],
                    key="mongo_inspect_artifact_idx",
                )
                chosen_log = artifact_entries[pick_idx]
                chosen_id = str(chosen_log["artifact_file_id"])

                if st.button(
                    "Load & Verify Artifact from GridFS",
                    key="mongo_verify_artifact_btn",
                    icon=":material/verified:",
                ):
                    try:
                        with st.spinner("Loading and verifying `.joblib` pipeline from MongoDB GridFS..."):
                            info = load_and_verify_artifact(db, chosen_id)
                        st.success(
                            f"Artifact `{info['filename']}` loaded successfully ({info['size_kb']:.1f} KB).",
                            icon=":material/check_circle:",
                        )
                        st.markdown(
                            f"- **Estimator:** `{info['estimator']}`\n"
                            f"- **Pipeline steps:** `{' → '.join(info['pipeline_steps']) if info['pipeline_steps'] else info['estimator']}`\n"
                            f"- **GridFS File ID:** `{info['artifact_id']}`"
                        )
                        st.download_button(
                            "Download verified .joblib model",
                            data=info["raw_bytes"],
                            file_name=info["filename"],
                            mime="application/octet-stream",
                            key=f"dl_artifact_{chosen_id}",
                            icon=":material/download:",
                        )
                    except Exception as exc:
                        st.error(f"Failed to load artifact from GridFS: {exc}")

    st.caption(
        "Database connections run server-side only. URIs and credentials are never exposed in the UI."
    )
