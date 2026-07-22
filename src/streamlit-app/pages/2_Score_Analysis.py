import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import os

# Same folder options as the report viewer — keep these two lists in sync
FOLDER_OPTIONS = {
    "Qwen3-8B":     (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3-8B",     "qwen3:8b"),
    "Qwen3.6-27B":  (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3.6-27B",  "qwen3.6:27b"),
    "GLM-5.2":      (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\GLM-5.2",      "glm-5.2"),
}

st.set_page_config(page_title="Score Analysis", layout="wide")

title_col, folder_col = st.columns([3, 1])
with title_col:
    st.title("Score Analysis")
with folder_col:
    st.write("")
    selected_label = st.selectbox("Model / Folder", list(FOLDER_OPTIONS.keys()))

JSON_FOLDER, MODEL_NAME = FOLDER_OPTIONS[selected_label]


@st.cache_data
def load_scores(folder):
    scores = []
    for file in os.listdir(folder):
        if file.endswith(".json"):
            filepath = os.path.join(folder, file)
            with open(filepath) as f:
                data = json.load(f)
            scores.append(data["scores"])
    return pd.DataFrame(scores)


df = load_scores(JSON_FOLDER)

if df.empty:
    st.warning(f"No scored JSON files found in the {selected_label} folder.")
else:
    # put overall first if present
    columns_ordered = list(df.columns)
    if "overall" in columns_ordered:
        columns_ordered = ["overall"] + [c for c in columns_ordered if c != "overall"]

    for metric in columns_ordered:
        if metric == "overall":
            st.markdown("### Overall Score")

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[metric],
            xbins=dict(start=0.5, end=4.5, size=1),  # bins centered on 1,2,3,4
            marker_color="steelblue",
        ))

        fig.update_layout(
            title=metric.replace("_", " ").title(),
            xaxis=dict(title="Score", tickmode="array", tickvals=[1, 2, 3, 4], range=[0.5, 4.5]),
            yaxis_title="Number of Reports",
            bargap=0.2,
        )
        st.plotly_chart(fig, use_container_width=True)

        if metric == "overall":
            st.divider()