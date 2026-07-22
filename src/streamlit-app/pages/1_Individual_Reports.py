import streamlit as st
import pandas as pd
import json
import os

CLEAN_TABLE = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv"


FOLDER_OPTIONS = {
    "Qwen3-8B":     (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3-8B",     "qwen3:8b"),
    "Qwen3.6-27B":  (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3.6-27B",  "qwen3.6:27b"),
    "GLM-5.2":      (r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\GLM-5.2",      "glm-5.2"),
}

st.set_page_config(page_title="Radiology Report Viewer", layout="wide")

title_col, folder_col = st.columns([3, 1])
with title_col:
    st.title("Radiology Report Viewer")
with folder_col:
    st.write("")  # small vertical nudge so selectbox aligns near the title baseline
    selected_label = st.selectbox("Model / Folder", list(FOLDER_OPTIONS.keys()))

JSON_FOLDER, MODEL_NAME = FOLDER_OPTIONS[selected_label]


@st.cache_data  # dont reload after every click
def load():
    return pd.read_csv(CLEAN_TABLE)


df = load()

# range
min_id = df["report_id"].min()
max_id = df["report_id"].max()

st.write("Enter a report ID between " + str(min_id) + " and " + str(max_id))

chosen_id = st.number_input("Report ID", min_value=0, max_value=999999999, value=min_id, step=1)

if chosen_id < min_id or chosen_id > max_id:
    st.error("Out of range. Please enter a value between " + str(min_id) + " and " + str(max_id) + ".")
else:
    matching_rows = df[df["report_id"] == chosen_id]

    if len(matching_rows) == 0:
        st.warning("Nothing found for report ID " + str(chosen_id) + ".")
    else:
        row = matching_rows.iloc[0]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Findings")
            st.write(row["findings"])
        with col2:
            st.subheader("Impression")
            st.write(row["impression"])

        filename = f"Report{chosen_id}_{MODEL_NAME.replace(':', '-')}_response.json"
        filepath = os.path.join(JSON_FOLDER, filename)

        st.divider()

        file_exists = os.path.exists(filepath)

        if not file_exists:
            st.warning(f"No response file found for report ID {chosen_id} and model {MODEL_NAME}.")
            st.write("Expected file: " + filename)
        else:
            json_file = open(filepath)
            data = json.load(json_file)
            json_file.close()

            # scores

            st.subheader("Scores")

            scores_dict = data["scores"]

            if "overall" in scores_dict:
                st.metric("Overall", scores_dict["overall"])
                st.write("")

            for aspect in scores_dict:
                if aspect == "overall":
                    continue
                score_value = scores_dict[aspect]
                aspect_clean = aspect.replace("_", " ").title()
                st.write(aspect_clean + ": " + str(score_value))

            # issues

            st.subheader("Issues")

            issues_list = data["issues"]

            if len(issues_list) == 0:
                st.write("No issues found.")

            else:
                issue_number = 1
                for issue in issues_list:
                    st.write("Issue #" + str(issue_number))
                    st.write("Aspect: " + issue["aspect"])
                    st.write("Problem: " + issue["problem"])
                    st.write("Evidence: " + issue["evidence"])
                    st.write("---")
                    issue_number = issue_number + 1