"""Lightweight Deep Learning (Feedforward Artificial Neural Network) lab for NusaInsight.

Uses scikit-learn's MLPClassifier and MLPRegressor (no heavy TensorFlow/PyTorch
dependencies) with genuine epoch-by-epoch monitoring via `partial_fit`, strict
leakage-free preprocessing, and dataset suitability enforcement.
"""
from __future__ import annotations

import time
from typing import Any

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor

from data_utils import (
    BUILTIN_DATASET_METADATA,
    build_preprocessor,
    format_metric_number,
    prepare_ml_features_and_target,
)


MIN_CUSTOM_DL_ROWS = 500

ARCHITECTURE_PRESETS: dict[str, tuple[int, ...]] = {
    "1 Hidden Layer (32)": (32,),
    "2 Hidden Layers (64, 32)": (64, 32),
    "2 Hidden Layers (128, 64)": (128, 64),
    "3 Hidden Layers (64, 32, 16)": (64, 32, 16),
}


def get_compatible_dl_datasets(custom_catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return built-in and custom datasets verified as suitable for tabular ANN training."""
    compatible: list[dict[str, Any]] = []
    for item in BUILTIN_DATASET_METADATA:
        if item.get("dl_suitable"):
            compatible.append(
                {
                    "name": item["name"],
                    "task": item["task"],
                    "records": item["records"],
                    "features": item["features"],
                    "reason": item["dl_reason"],
                    "source": "Built-in",
                }
            )

    for item in custom_catalog:
        task = str(item.get("task") or "")
        rows = int(item.get("row_count") or 0)
        num_feats = int(item.get("numeric_feature_count") or 0)
        if task in {"Classification", "Regression"} and rows >= MIN_CUSTOM_DL_ROWS and num_feats >= 2:
            compatible.append(
                {
                    "name": item["name"],
                    "task": task,
                    "records": rows,
                    "features": int(len(item.get("feature_columns") or [])),
                    "reason": f"Custom CSV ({rows:,} records, {num_feats} numeric features).",
                    "source": "Custom (MongoDB)",
                }
            )
    return compatible


def train_ann_model(
    df: pd.DataFrame,
    feature_names: list[str],
    task: str,
    hidden_layers: tuple[int, ...],
    activation: str,
    learning_rate: float,
    epochs: int,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    """Train a leakage-free feedforward ANN with genuine per-epoch train & validation curves."""
    X, y, num_cols, cat_cols = prepare_ml_features_and_target(df, feature_names, task)
    assert y is not None

    if len(X) < 50:
        raise ValueError("Deep Learning requires at least 50 valid records.")

    # Hold out untouched test set first
    stratify_main = (
        y if (task == "Classification" and int(y.value_counts().min()) >= 4) else None
    )
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=random_state, stratify=stratify_main
    )

    # Hold out 15% of training data for epoch-by-epoch validation monitoring
    stratify_val = (
        y_train_full
        if (task == "Classification" and int(y_train_full.value_counts().min()) >= 2)
        else None
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.15,
        random_state=random_state,
        stratify=stratify_val,
    )

    # Fit preprocessor strictly on X_train to guarantee zero data leakage
    preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    X_train_p = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float64)
    X_val_p = np.asarray(preprocessor.transform(X_val), dtype=np.float64)
    X_test_p = np.asarray(preprocessor.transform(X_test), dtype=np.float64)

    n_samples = len(X_train_p)
    batch_size = min(n_samples, 32 if n_samples < 2000 else (128 if n_samples < 15000 else 256))
    rng = np.random.default_rng(random_state)

    t0 = time.perf_counter()
    history_rows: list[dict[str, Any]] = []

    if task == "Classification":
        classes = np.array(sorted(y.unique().tolist()))
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation=activation,
            solver="adam",
            learning_rate_init=learning_rate,
            batch_size=batch_size,
            alpha=1e-4,
            random_state=random_state,
            shuffle=True,
        )
        y_train_arr = y_train.to_numpy()
        y_val_arr = y_val.to_numpy()
        y_test_arr = y_test.to_numpy()

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            model.partial_fit(X_train_p[perm], y_train_arr[perm], classes=classes)

            tr_proba = np.clip(model.predict_proba(X_train_p), 1e-12, 1 - 1e-12)
            val_proba = np.clip(model.predict_proba(X_val_p), 1e-12, 1 - 1e-12)
            tr_loss = float(log_loss(y_train_arr, tr_proba, labels=classes))
            val_loss = float(log_loss(y_val_arr, val_proba, labels=classes))
            tr_acc = float(accuracy_score(y_train_arr, model.predict(X_train_p)))
            val_acc = float(accuracy_score(y_val_arr, model.predict(X_val_p)))
            history_rows.append(
                {
                    "Epoch": epoch,
                    "Train Loss": tr_loss,
                    "Validation Loss": val_loss,
                    "Train Accuracy": tr_acc,
                    "Validation Accuracy": val_acc,
                }
            )

        y_pred = model.predict(X_test_p)
        metrics = {
            "Accuracy": float(accuracy_score(y_test_arr, y_pred)),
            "Precision": float(
                precision_score(y_test_arr, y_pred, average="weighted", zero_division=0)
            ),
            "Recall": float(
                recall_score(y_test_arr, y_pred, average="weighted", zero_division=0)
            ),
            "F1-score": float(
                f1_score(y_test_arr, y_pred, average="weighted", zero_division=0)
            ),
        }
        output_neurons = len(classes) if len(classes) > 2 else 1
        extra = {
            "y_test": y_test_arr,
            "y_pred": y_pred,
            "labels": sorted(np.unique(y_test_arr).tolist()),
            "report": classification_report(
                y_test_arr, y_pred, output_dict=True, zero_division=0
            ),
        }

    else:  # Regression
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation=activation,
            solver="adam",
            learning_rate_init=learning_rate,
            batch_size=batch_size,
            alpha=1e-4,
            random_state=random_state,
            shuffle=True,
        )
        y_train_arr = y_train.to_numpy(dtype=np.float64)
        y_val_arr = y_val.to_numpy(dtype=np.float64)
        y_test_arr = y_test.to_numpy(dtype=np.float64)

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            model.partial_fit(X_train_p[perm], y_train_arr[perm])

            tr_pred = model.predict(X_train_p)
            val_pred = model.predict(X_val_p)
            tr_mse = float(mean_squared_error(y_train_arr, tr_pred))
            val_mse = float(mean_squared_error(y_val_arr, val_pred))
            tr_r2 = float(r2_score(y_train_arr, tr_pred))
            val_r2 = float(r2_score(y_val_arr, val_pred))
            history_rows.append(
                {
                    "Epoch": epoch,
                    "Train MSE Loss": tr_mse,
                    "Validation MSE Loss": val_mse,
                    "Train R²": tr_r2,
                    "Validation R²": val_r2,
                }
            )

        y_pred = model.predict(X_test_p)
        mse = float(mean_squared_error(y_test_arr, y_pred))
        metrics = {
            "MAE": float(mean_absolute_error(y_test_arr, y_pred)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R²": float(r2_score(y_test_arr, y_pred)),
        }
        output_neurons = 1
        extra = {
            "y_test": y_test_arr,
            "y_pred": y_pred,
        }

    elapsed = time.perf_counter() - t0
    trainable_params = int(
        sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
    )

    return {
        "task": task,
        "metrics": metrics,
        "history": pd.DataFrame(history_rows),
        "input_dim": int(X_train_p.shape[1]),
        "hidden_layers": hidden_layers,
        "output_dim": output_neurons,
        "trainable_params": trainable_params,
        "train_rows": int(len(X_train_p)),
        "val_rows": int(len(X_val_p)),
        "test_rows": int(len(X_test_p)),
        "batch_size": int(batch_size),
        "elapsed_s": elapsed,
        **extra,
    }


def render_deep_learning_tab(load_dataset, custom_catalog: list[dict[str, Any]]) -> None:
    """Render the lightweight Deep Learning (ANN) workspace inside Machine Learning Lab."""
    compatible = get_compatible_dl_datasets(custom_catalog)
    compat_lookup = {item["name"]: item for item in compatible}

    settings_col, evaluation_col = st.columns([0.92, 1.5], gap="large")

    with settings_col:
        st.markdown('<div class="ds-section-label">NEURAL NETWORK SETTINGS</div>', unsafe_allow_html=True)
        st.subheader("Deep Learning (ANN)", anchor=False)
        st.caption(
            "Train a lightweight feedforward Artificial Neural Network (Multi-Layer Perceptron) "
            "using Adam optimization on compatible datasets."
        )

        dl_dataset_name = st.selectbox(
            "Compatible dataset",
            options=[item["name"] for item in compatible],
            key="dl_dataset",
        )
        selected_meta = compat_lookup[dl_dataset_name]
        task_type = selected_meta["task"]
        st.caption(
            f"Task: **{task_type}** · {selected_meta['records']:,} records · "
            f"{selected_meta['features']} features"
        )

        arch_label = st.selectbox(
            "Hidden layer architecture",
            options=list(ARCHITECTURE_PRESETS.keys()),
            index=1,
            key="dl_architecture",
        )
        activation = st.selectbox(
            "Activation function",
            options=["relu", "tanh", "logistic"],
            index=0,
            key="dl_activation",
        )
        learning_rate = st.select_slider(
            "Learning rate (Adam)",
            options=[0.0005, 0.001, 0.005, 0.01],
            value=0.001,
            key="dl_learning_rate",
        )
        epochs = st.slider(
            "Training epochs",
            min_value=20,
            max_value=120,
            value=40,
            step=10,
            key="dl_epochs",
        )
        test_size = st.slider(
            "Test split ratio",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.05,
            format="%.2f",
            key="dl_test_size",
        )
        random_state = int(
            st.number_input(
                "Random state",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
                key="dl_random_state",
            )
        )

        with st.expander("Dataset suitability audit", icon=":material/fact_check:"):
            audit_rows = [
                {
                    "Dataset": item["name"],
                    "Records": f"{item['records']:,}",
                    "Task": item["task"],
                    "Status": "Compatible" if item["dl_suitable"] else "Excluded",
                    "Reason": item["dl_reason"],
                }
                for item in BUILTIN_DATASET_METADATA
            ]
            st.dataframe(
                pd.DataFrame(audit_rows),
                width="stretch",
                hide_index=True,
                alt="Dataset suitability table for Deep Learning neural network training",
            )
            st.caption(
                f"Custom uploaded datasets are automatically enabled when labeled for Classification "
                f"or Regression with at least {MIN_CUSTOM_DL_ROWS:,} records and 2 numeric features."
            )

    with evaluation_col:
        st.markdown('<div class="ds-section-label">TRAINING & EVALUATION</div>', unsafe_allow_html=True)
        if st.button(
            "Train Neural Network",
            type="primary",
            key="train_deep_learning",
            icon=":material/psychology:",
        ):
            try:
                with st.spinner(
                    f"Training {task_type} ANN on {dl_dataset_name} for {epochs} epochs..."
                ):
                    raw_df, raw_features, _ = load_dataset(dl_dataset_name)
                    result = train_ann_model(
                        df=raw_df,
                        feature_names=raw_features,
                        task=task_type,
                        hidden_layers=ARCHITECTURE_PRESETS[arch_label],
                        activation=activation,
                        learning_rate=float(learning_rate),
                        epochs=int(epochs),
                        test_size=float(test_size),
                        random_state=random_state,
                    )

                layer_topology = " → ".join(
                    [str(result["input_dim"])]
                    + [str(u) for u in result["hidden_layers"]]
                    + [str(result["output_dim"])]
                )
                st.success(
                    f"Neural Network ({layer_topology}, {result['trainable_params']:,} parameters) "
                    f"trained on **{dl_dataset_name}** in {result['elapsed_s']:.2f}s "
                    f"(Train: {result['train_rows']:,} · Val: {result['val_rows']:,} · "
                    f"Test: {result['test_rows']:,} · Batch size: {result['batch_size']}).",
                    icon=":material/check_circle:",
                )

                # Consistent 4-card test performance metrics row
                metric_items = list(result["metrics"].items())
                m_cols = st.columns(len(metric_items))
                for col, (m_label, m_val) in zip(m_cols, metric_items):
                    with col:
                        col.metric(
                            f"Test {m_label}",
                            format_metric_number(m_val, m_label),
                            border=True,
                            height="stretch",
                        )

                hist_df = result["history"]
                if task_type == "Classification":
                    curve_col1, curve_col2 = st.columns(2, gap="medium")
                    with curve_col1:
                        with st.container(border=True, height="stretch"):
                            st.markdown("**Loss curve (Log Loss)**")
                            loss_melt = hist_df.melt(
                                id_vars="Epoch",
                                value_vars=["Train Loss", "Validation Loss"],
                                var_name="Split",
                                value_name="Loss",
                            )
                            loss_chart = (
                                alt.Chart(loss_melt)
                                .mark_line(strokeWidth=2.4)
                                .encode(
                                    x=alt.X("Epoch:Q", title="Epoch"),
                                    y=alt.Y("Loss:Q", title="Log Loss"),
                                    color=alt.Color(
                                        "Split:N",
                                        scale=alt.Scale(range=["#102632", "#0F766E"]),
                                        legend=alt.Legend(orient="bottom", title=None),
                                    ),
                                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("Loss:Q", format=".4f")],
                                )
                                .properties(height=240)
                            )
                            st.altair_chart(
                                loss_chart,
                                width="stretch",
                                alt="Training and validation log loss across epochs",
                            )

                    with curve_col2:
                        with st.container(border=True, height="stretch"):
                            st.markdown("**Accuracy curve**")
                            acc_melt = hist_df.melt(
                                id_vars="Epoch",
                                value_vars=["Train Accuracy", "Validation Accuracy"],
                                var_name="Split",
                                value_name="Accuracy",
                            )
                            acc_chart = (
                                alt.Chart(acc_melt)
                                .mark_line(strokeWidth=2.4)
                                .encode(
                                    x=alt.X("Epoch:Q", title="Epoch"),
                                    y=alt.Y("Accuracy:Q", title="Accuracy", scale=alt.Scale(zero=False)),
                                    color=alt.Color(
                                        "Split:N",
                                        scale=alt.Scale(range=["#102632", "#D97706"]),
                                        legend=alt.Legend(orient="bottom", title=None),
                                    ),
                                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("Accuracy:Q", format=".4f")],
                                )
                                .properties(height=240)
                            )
                            st.altair_chart(
                                acc_chart,
                                width="stretch",
                                alt="Training and validation accuracy across epochs",
                            )

                    # Confusion matrix on held-out test set
                    labels = result["labels"]
                    cm = confusion_matrix(result["y_test"], result["y_pred"], labels=labels)
                    fig_cm, ax_cm = plt.subplots(figsize=(5.6, 4.2))
                    sns.heatmap(
                        cm,
                        annot=True,
                        fmt="d",
                        cmap="Blues",
                        xticklabels=labels,
                        yticklabels=labels,
                        annot_kws={"size": 11},
                        linewidths=0.5,
                        linecolor="white",
                        square=True,
                        ax=ax_cm,
                    )
                    ax_cm.set_xlabel("Predicted label", fontsize=10)
                    ax_cm.set_ylabel("Actual label", fontsize=10)
                    ax_cm.set_title("Test Confusion Matrix (ANN)", fontsize=12, pad=10)
                    fig_cm.tight_layout()
                    st.pyplot(fig_cm, width="content")
                    plt.close(fig_cm)

                    with st.expander("Classification report (held-out test set)"):
                        rep = result["report"]
                        rep_rows = [
                            {
                                "Class": str(lbl),
                                "Precision": rep[str(lbl)]["precision"],
                                "Recall": rep[str(lbl)]["recall"],
                                "F1-score": rep[str(lbl)]["f1-score"],
                                "Support": int(rep[str(lbl)]["support"]),
                            }
                            for lbl in labels
                        ]
                        st.dataframe(
                            pd.DataFrame(rep_rows),
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "Precision": st.column_config.NumberColumn(format="%.4f"),
                                "Recall": st.column_config.NumberColumn(format="%.4f"),
                                "F1-score": st.column_config.NumberColumn(format="%.4f"),
                                "Support": st.column_config.NumberColumn(format="%d"),
                            },
                            alt="Per-class classification report for the Artificial Neural Network",
                        )

                else:  # Regression visualizations
                    curve_col1, curve_col2 = st.columns(2, gap="medium")
                    with curve_col1:
                        with st.container(border=True, height="stretch"):
                            st.markdown("**Loss curve (MSE)**")
                            loss_melt = hist_df.melt(
                                id_vars="Epoch",
                                value_vars=["Train MSE Loss", "Validation MSE Loss"],
                                var_name="Split",
                                value_name="MSE",
                            )
                            loss_chart = (
                                alt.Chart(loss_melt)
                                .mark_line(strokeWidth=2.4)
                                .encode(
                                    x=alt.X("Epoch:Q", title="Epoch"),
                                    y=alt.Y("MSE:Q", title="Mean Squared Error"),
                                    color=alt.Color(
                                        "Split:N",
                                        scale=alt.Scale(range=["#102632", "#0F766E"]),
                                        legend=alt.Legend(orient="bottom", title=None),
                                    ),
                                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("MSE:Q", format=".4f")],
                                )
                                .properties(height=240)
                            )
                            st.altair_chart(
                                loss_chart,
                                width="stretch",
                                alt="Training and validation MSE loss across epochs",
                            )

                    with curve_col2:
                        with st.container(border=True, height="stretch"):
                            st.markdown("**R² score curve**")
                            r2_melt = hist_df.melt(
                                id_vars="Epoch",
                                value_vars=["Train R²", "Validation R²"],
                                var_name="Split",
                                value_name="R²",
                            )
                            r2_chart = (
                                alt.Chart(r2_melt)
                                .mark_line(strokeWidth=2.4)
                                .encode(
                                    x=alt.X("Epoch:Q", title="Epoch"),
                                    y=alt.Y("R²:Q", title="R² Score"),
                                    color=alt.Color(
                                        "Split:N",
                                        scale=alt.Scale(range=["#102632", "#D97706"]),
                                        legend=alt.Legend(orient="bottom", title=None),
                                    ),
                                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("R²:Q", format=".4f")],
                                )
                                .properties(height=240)
                            )
                            st.altair_chart(
                                r2_chart,
                                width="stretch",
                                alt="Training and validation R squared score across epochs",
                            )

                    pred_df = pd.DataFrame(
                        {
                            "Actual": result["y_test"],
                            "Predicted": result["y_pred"],
                            "Residual": result["y_test"] - result["y_pred"],
                        }
                    )
                    sample_pred = (
                        pred_df.sample(n=2500, random_state=42)
                        if len(pred_df) > 2500
                        else pred_df
                    )
                    fig_reg, ax_reg = plt.subplots(figsize=(5.6, 3.8))
                    sns.scatterplot(
                        data=sample_pred,
                        x="Actual",
                        y="Predicted",
                        color="#0F766E",
                        alpha=0.65,
                        s=26,
                        ax=ax_reg,
                    )
                    low = float(min(sample_pred["Actual"].min(), sample_pred["Predicted"].min()))
                    high = float(max(sample_pred["Actual"].max(), sample_pred["Predicted"].max()))
                    ax_reg.plot(
                        [low, high],
                        [low, high],
                        linestyle="--",
                        color="#DC2626",
                        label="Perfect prediction (y = x)",
                    )
                    ax_reg.set_title("Actual vs. Predicted (ANN Test Set)", fontsize=12)
                    ax_reg.legend(frameon=False)
                    ax_reg.grid(alpha=0.2)
                    ax_reg.spines["top"].set_visible(False)
                    ax_reg.spines["right"].set_visible(False)
                    fig_reg.tight_layout()
                    st.pyplot(fig_reg, width="content")
                    plt.close(fig_reg)

                    with st.expander("View test predictions and residuals"):
                        st.dataframe(
                            pred_df.reset_index(drop=True),
                            width="stretch",
                            hide_index=True,
                            alt="Actual values, predicted values, and residuals on test set",
                        )

                with st.expander("Epoch-by-epoch training history"):
                    st.dataframe(
                        hist_df,
                        width="stretch",
                        hide_index=True,
                        alt="Table of per-epoch training and validation metrics",
                    )

            except Exception as exc:
                st.error(f"Deep Learning training failed: {exc}")
        else:
            st.info(
                "Select a compatible dataset and configure the hidden layers, activation, learning rate, "
                "and epochs on the left, then click **Train Neural Network**."
            )
