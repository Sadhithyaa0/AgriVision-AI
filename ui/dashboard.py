"""Data-backed model performance dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

def load_metrics(path: str | Path) -> dict[str, Any]:
    """Read the checked-in evaluation record; never synthesize missing values."""
    with Path(path).open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    results = data.get("cv_results")
    best = data.get("best_model")
    if not isinstance(results, list) or not results or not isinstance(best, dict):
        raise ValueError("The evaluation record is missing model comparison data.")
    for row in results:
        for key in ("mean_cv_accuracy", "mean_macro_f1", "train_time_sec"):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("The evaluation record contains a missing or invalid model metric.")
    return data


def render_performance_dashboard(metrics: dict[str, Any]) -> None:
    """Render recorded CV comparisons and the selected model's held-out result."""
    st.header("Model performance")
    st.write(
        "These values are read from the repository's saved PlantVillage evaluation record. "
        "They describe benchmark splits, not expected performance in a field."
    )
    rows = metrics["cv_results"]
    selected = metrics["best_model"]
    class_names = metrics.get("class_names", [])
    columns = st.columns(4)
    with columns[0]:
        st.metric("Selected model", str(selected.get("model", "Not recorded")))
        st.caption("Saved evaluation record")
    with columns[1]:
        st.metric("Supported labels", str(len(class_names)) if class_names else "Not recorded")
        st.caption("Classes in the artifact metadata")
    with columns[2]:
        value = selected.get("mean_cv_accuracy")
        st.metric("Mean CV accuracy", f"{value:.2%}" if isinstance(value, (int, float)) else "Not recorded")
        st.caption("5-fold stratified CV")
    with columns[3]:
        value = selected.get("held_out_test_accuracy")
        st.metric("Held-out test accuracy", f"{value:.2%}" if isinstance(value, (int, float)) else "Not recorded")
        st.caption("PlantVillage test split")

    st.subheader("Cross-validation model comparison")
    st.caption("Accuracy and macro F1 are shown as recorded. Held-out test scores are reported separately below.")
    fig = go.Figure()
    palette = ["#183d32" if row.get("model") == selected.get("model") else "#91aa99" for row in rows]
    fig.add_trace(go.Bar(
        name="Mean CV accuracy",
        x=[str(row.get("model", "Unknown")) for row in rows],
        y=[float(row["mean_cv_accuracy"]) * 100 for row in rows],
        marker_color=palette,
        customdata=[[float(row["std_cv_accuracy"]) * 100 if isinstance(row.get("std_cv_accuracy"), (int, float)) else None] for row in rows],
        hovertemplate="%{x}<br>Mean CV accuracy: %{y:.2f}%<br>Recorded fold std: %{customdata[0]:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Mean CV macro F1",
        x=[str(row.get("model", "Unknown")) for row in rows],
        y=[float(row["mean_macro_f1"]) * 100 for row in rows],
        marker_color="#d1a86b",
        hovertemplate="%{x}<br>Mean CV macro F1: %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        barmode="group", height=390, margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#31473a"), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(title="Score (%)", range=[0, 100], gridcolor="#e5e9e2", zeroline=False),
        xaxis=dict(title=None, tickangle=-10),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})

    heldout_accuracy = selected.get("held_out_test_accuracy")
    heldout_f1 = selected.get("held_out_test_macro_f1")
    if heldout_accuracy is not None or heldout_f1 is not None:
        st.subheader("Selected model · held-out test split")
        test_cols = st.columns(2)
        with test_cols[0]:
            st.metric("Held-out test accuracy", f"{heldout_accuracy:.2%}" if isinstance(heldout_accuracy, (int, float)) else "Not recorded")
            st.caption("Logistic Regression · PlantVillage")
        with test_cols[1]:
            st.metric("Held-out macro F1", f"{heldout_f1:.2%}" if isinstance(heldout_f1, (int, float)) else "Not recorded")
            st.caption("Logistic Regression · PlantVillage")

    with st.expander("Recorded training times and evaluation context"):
        time_fig = go.Figure(go.Bar(
            x=[str(row.get("model", "Unknown")) for row in rows],
            y=[float(row["train_time_sec"]) for row in rows],
            marker_color=palette,
            hovertemplate="%{x}<br>Reported training time: %{y:.2f} s<extra></extra>",
        ))
        time_fig.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(title="Seconds", gridcolor="#e5e9e2"), xaxis=dict(title=None),
        )
        st.plotly_chart(time_fig, width="stretch", config={"displaylogo": False, "responsive": True})
        config = metrics.get("config", {})
        st.caption(
            f"Reported dataset: {config.get('total_samples', 'Not recorded')} samples across "
            f"{config.get('n_classes', 'not recorded')} classes; "
            f"{config.get('n_folds', 'not recorded')}-fold StratifiedKFold and "
            f"{float(config.get('test_size', 0)):.0%} stratified held-out split, as stated in the saved record."
        )
    st.warning(
        "PlantVillage-trained models require additional field validation before agricultural deployment. "
        "These held-out results do not establish equivalent field performance."
    )
