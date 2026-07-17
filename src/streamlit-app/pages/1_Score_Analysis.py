import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

import os

st.title("Score Analysis")

JSON_FOLDER = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsonsAQwen38B2"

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

for metric in df.columns:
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