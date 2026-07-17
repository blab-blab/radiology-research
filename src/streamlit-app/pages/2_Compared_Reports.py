import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import os

st.title("Compared Reports")

# Add/edit folder paths here
FOLDER_PATHS = [
    r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsonsAQwen38B2",
    r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsonsAnotherModel",
    # r"C:\path\to\another\folder",
]

def load_scores(folder):
    scores = []
    for file in os.listdir(folder):
        if file.endswith(".json"):
            filepath = os.path.join(folder, file)
            with open(filepath) as f:
                data = json.load(f)
            scores.append(data["scores"])
    return pd.DataFrame(scores)

dfs = {}
for folder in FOLDER_PATHS:
    if not os.path.isdir(folder):
        st.warning(f"Not a valid folder: {folder}")
        continue
    try:
        dfs[folder] = load_scores(folder)
    except Exception as e:
        st.warning(f"Could not load {folder}: {e}")

if dfs:
    all_metrics = sorted(set().union(*[df.columns for df in dfs.values()]))

    colors = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA",
        "#FFA15A", "#19D3F3", "#FF6692", "#B6E880",
    ]

    for metric in all_metrics:
        fig = go.Figure()
        for i, (folder, df) in enumerate(dfs.items()):
            if metric not in df.columns:
                continue
            label = os.path.basename(os.path.normpath(folder)) or folder
            fig.add_trace(go.Histogram(
                x=df[metric],
                xbins=dict(start=0.5, end=4.5, size=1),
                name=label,
                marker_color=colors[i % len(colors)],
                opacity=0.65,
            ))

        fig.update_layout(
            title=metric.replace("_", " ").title(),
            xaxis=dict(title="Score", tickmode="array", tickvals=[1, 2, 3, 4], range=[0.5, 4.5]),
            yaxis_title="Number of Reports",
            barmode="overlay",
            bargap=0.2,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.2,
                xanchor="center",
                x=0.5,
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No valid folders found. Edit FOLDER_PATHS at the top of the script.")