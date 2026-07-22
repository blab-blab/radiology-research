import streamlit as st

st.set_page_config(page_title="Home", layout="wide")

st.title("LLM-as-Judge for Radiology Report Quality")

st.markdown(
    """
This project explores whether **large language models can act as structured, reproducible judges**
of radiology report quality.

**Repository:** [github.com/blab-blab/radiology-research](https://github.com/blab-blab/radiology-research)
"""
)

st.divider()

# ---------------------------------------------------------------------------
# PROJECT OVERVIEW
# ---------------------------------------------------------------------------
st.header("What:")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 1. Loads a public dataset")
    st.write(
        "Chest X-ray radiology reports (IU / Open-i) are parsed and normalized into "
        "a clean table of findings, impressions, and metadata."
    )

with col2:
    st.markdown("#### 2. Defines a quality rubric")
    st.write(
        "A multi-dimension rubric — completeness, clarity, internal consistency, "
        "clinical-actionability language, and hedging/uncertainty calibration."
    )

with col3:
    st.markdown("#### 3. Uses an LLM as judge")
    st.write(
        "Each report is scored by an LLM against the rubric, producing structured "
        "JSON: scores, rationales, and cited issues."
    )

st.divider()

# ---------------------------------------------------------------------------
# IMPLEMENTATION PLAN
# ---------------------------------------------------------------------------
st.header("What has been implemented:")

with st.expander("1) Data ingestion + normalization", expanded=False):
    st.markdown(
        """
- Download/parse IU / Open-i report XML into a normalized table:
  `report_id`, `findings_text`, `impression_text`, `comparison_text`, etc.
- Basic text cleanup: whitespace, section headers, de-identification artifacts.
"""
    )

with st.expander("2) Baseline non-LLM heuristics", expanded=False):
    st.markdown(
        """
Computed as cheap comparators, to show the LLM judge is adding real signal beyond
surface-level text stats:
- Section completeness flags
- Length statistics
- Readability (Flesch-like proxies)
- Keyword presence (e.g. "No acute cardiopulmonary abnormality" patterns)
"""
    )

with st.expander("3) LLM judge (structured output)", expanded=True):
    st.markdown(
        """
- A prompt template that defines the rubric with explicit scoring anchors.
- Requires **JSON-only** output — no free text.
- Forces the model to cite short **evidence excerpts** from the report text for each issue raised.
"""
    )

st.divider()

# ---------------------------------------------------------------------------
# MODELS UNDER EVALUATION
# ---------------------------------------------------------------------------
st.header("Models being evaluated")

# Edit this dictionary as you add/finish evaluating models.
# Add your own notes/insights in the "notes" field for each — these show up
# directly in the card below.
MODELS = {
    "Qwen3-8B": {
        "description": "Smaller open-weight model, run locally via Ollama.",
        "notes": "# TODO: add your observations here — e.g. speed, quirks in JSON formatting, scoring tendencies.",
    },
    "Qwen3.6-27B": {
        "description": "Larger variant of the Qwen3 family, run locally.",
        "notes": "# TODO: add your observations here.",
    },
    "GLM-5.2": {
        "description": "Z.ai's frontier reasoning model, accessed via their hosted API.",
        "notes": "# TODO: add your observations here — e.g. cost, caching behavior, calibration vs other models.",
    },
}

cols = st.columns(len(MODELS))

for col, (model_name, info) in zip(cols, MODELS.items()):
    with col:
        with st.container(border=True):
            st.markdown(f"#### {model_name}")
            st.write(info["description"])
            if info["notes"]:
                st.caption(info["notes"])

st.divider()
st.caption("Navigate using the sidebar: Individual Report View, Score Analysis, and Compared Reports.")