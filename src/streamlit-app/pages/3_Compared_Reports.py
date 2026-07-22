import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import os
import difflib

st.title("Compared Reports")

# Add/edit folder paths here
FOLDER_PATHS = [
    r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3-8B",
    r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3.6-27B",
    r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\GLM-5.2"
    # r"C:\path\to\another\folder",
]

SCORE_VALUES = [1, 2, 3, 4]
FUZZY_MATCH_THRESHOLD = 0.85  # how similar two metric names must be to merge


def normalize_key(name: str) -> str:
    """Lowercase + strip whitespace for comparison purposes."""
    return " ".join(name.strip().lower().split())


def build_canonical_map(all_raw_keys):
    """
    Groups raw metric names into canonical buckets using fuzzy matching,
    so typos like 'Cclarity Concision' merge into 'Clarity Concision'.
    Returns: dict mapping raw_key -> canonical_key, and a list of
    (canonical_key, [variant_keys]) for reporting duplicates found.
    """
    normalized_to_raw = {}
    for raw in all_raw_keys:
        normalized_to_raw.setdefault(normalize_key(raw), []).append(raw)

    unique_normalized = list(normalized_to_raw.keys())
    canonical_for_normalized = {}
    merges = []  # (canonical, [variants]) for reporting

    for key in unique_normalized:
        if key in canonical_for_normalized:
            continue
        # find close matches among remaining unassigned keys
        candidates = [k for k in unique_normalized if k not in canonical_for_normalized]
        close = difflib.get_close_matches(key, candidates, n=10, cutoff=FUZZY_MATCH_THRESHOLD)
        group = set(close) | {key}

        # canonical = the most common raw spelling in this group (by count of occurrences)
        raw_variants = [r for k in group for r in normalized_to_raw[k]]
        canonical_raw = max(set(raw_variants), key=raw_variants.count)
        canonical_norm = normalize_key(canonical_raw)

        for k in group:
            canonical_for_normalized[k] = canonical_norm

        if len(group) > 1:
            merges.append((canonical_raw, sorted({r for k in group for r in normalized_to_raw[k]})))

    # map every original raw key -> canonical normalized key
    raw_to_canonical = {}
    for norm_key, raw_list in normalized_to_raw.items():
        canon_norm = canonical_for_normalized[norm_key]
        # pick display name = most common raw spelling overall for that canonical group
        raw_to_canonical[norm_key] = canon_norm

    return raw_to_canonical, merges


def load_scores(folder):
    """Returns a DataFrame of scores plus a 'report_id' column (filename)."""
    rows = []
    for file in sorted(os.listdir(folder)):
        if file.endswith(".json"):
            filepath = os.path.join(folder, file)
            with open(filepath) as f:
                data = json.load(f)
            row = dict(data["scores"])
            row["report_id"] = file
            rows.append(row)
    return pd.DataFrame(rows)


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
    # collect all raw metric column names (excluding report_id) across every df
    raw_metric_names = set()
    for df in dfs.values():
        raw_metric_names.update(c for c in df.columns if c != "report_id")

    raw_to_canonical, merges = build_canonical_map(raw_metric_names)

    # rename each df's columns to canonical names, merging duplicate typo columns
    cleaned_dfs = {}
    for folder, df in dfs.items():
        rename_map = {
            col: raw_to_canonical[normalize_key(col)]
            for col in df.columns if col != "report_id"
        }
        df2 = df.rename(columns=rename_map)
        # if two raw columns collapsed into the same canonical name, coalesce them
        if df2.columns.duplicated().any():
            df2 = df2.T.groupby(level=0).first().T
        cleaned_dfs[folder] = df2

    dfs = cleaned_dfs

    # --- Diagnostic panel: surface any typo/duplicate metrics found ---
    if merges:
        with st.expander(f"⚠️ {len(merges)} metric name(s) had spelling/formatting variants — click to inspect", expanded=True):
            for canonical, variants in merges:
                st.markdown(f"**Canonical metric:** `{canonical}`")
                for variant in variants:
                    if variant == canonical:
                        continue
                    # find the first report_id where this variant appears
                    first_report = None
                    first_folder = None
                    for folder, df in dfs.items():
                        original_df = None
                        # re-check original (pre-rename) data for this variant
                        for f in FOLDER_PATHS:
                            pass  # variant lookup done below via raw scan
                    # scan raw files directly to find first offending report_id
                    for folder in FOLDER_PATHS:
                        if not os.path.isdir(folder):
                            continue
                        for file in sorted(os.listdir(folder)):
                            if file.endswith(".json"):
                                with open(os.path.join(folder, file)) as fh:
                                    raw_data = json.load(fh)
                                if variant in raw_data.get("scores", {}):
                                    first_report = file
                                    first_folder = os.path.basename(os.path.normpath(folder))
                                    break
                        if first_report:
                            break
                    st.write(f"- Variant spelling `\"{variant}\"` — first seen in **{first_folder}/{first_report}**")
                st.divider()

    all_metrics = sorted(set().union(*[df.columns for df in dfs.values() if "report_id" in df.columns or True]))
    all_metrics = [m for m in all_metrics if m != "report_id"]

    # put overall first if present
    if "overall" in all_metrics:
        all_metrics = ["overall"] + [m for m in all_metrics if m != "overall"]

    colors = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA",
        "#FFA15A", "#19D3F3", "#FF6692", "#B6E880",
    ]

    for metric in all_metrics:
        if metric == "overall":
            st.markdown("### Overall Score")

        fig = go.Figure()
        for i, (folder, df) in enumerate(dfs.items()):
            if metric not in df.columns:
                continue
            label = os.path.basename(os.path.normpath(folder)) or folder
            counts = df[metric].value_counts().reindex(SCORE_VALUES, fill_value=0)
            fig.add_trace(go.Bar(
                x=SCORE_VALUES,
                y=counts.values,
                name=label,
                marker_color=colors[i % len(colors)],
            ))

        fig.update_layout(
            title=metric.replace("_", " ").title(),
            xaxis=dict(title="Score", tickmode="array", tickvals=SCORE_VALUES),
            yaxis_title="Number of Reports",
            barmode="group",
            bargap=0.2,
            bargroupgap=0.05,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.2,
                xanchor="center",
                x=0.5,
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

        if metric == "overall":
            st.divider()
else:
    st.info("No valid folders found. Edit FOLDER_PATHS at the top of the script.")