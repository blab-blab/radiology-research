import anthropic
import pandas as pd
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score
import pprint as pprint
from scipy.stats import spearmanr
import os

# df = pd.read_csv(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv")

# inp = input("Input a row to judge: ")
# row = df.iloc[int(inp)]

# def get_raw(row):
#     findings = len(str(row["findings"])) > 0 and str(row["findings"]).lower() != "nan"
#     impression = len(str(row["impression"])) > 0 and str(row["impression"]).lower() != "nan"
    
#     if findings and impression:
#         return row["findings"] + row["impression"]
#     elif findings:
#         return row["findings"]
#     elif impression:
#         return row["impression"]
#     else:
#         return ""

# text_raw = get_raw(row) #use pandas to import this later and stuff


PROMPT_A = """You are a professional radiologist evaluating the quality of a radiology report. Score the report on each aspect from 1-5 using the levels below, 
citing specific evidence and identifying specific issues.

SCORE LEVELS:

1 - Poor / absent
2 - Less than acceptable
3 - Average or acceptable
4 - Good
5 - Excellent 

ASPECTS:

- structure_completeness: Are the Findings and Impressions sections present and formed well? Does the report cover all sections necessary?
- clarity_concision: Is the language used in the report clear, concise, and unambiguous?
- internal_consistency: Do Findings and Impressions align? Are there any contradictions?
- actionability_language: Are recommendations for follow-up clearly stated when appropriate? Do they avoid overreach?
- uncertainty_handling: Is the hedging appropriate? Does the report avoid false certainty?


REPORT TO EVALUATE:
{report}

Respond ONLY with a JSON output in this exact format, and add more issues IN THE SAME FORMAT as necessary: 

{{
    "scores": {{
        "structure_completeness": <1-5>,
        "clarity_concision": <1-5>,
        "internal_consistency": <1-5>,
        "actionability_language": <1-5>,
        "uncertainty_handling": <1-5>
    }},
    "issues": [
        {{
            "aspect": "(aspect name)",
            "problem": "(description of problem)",
            "evidence": "(short excerpt from the report)"
        }}
    ]
    
}}
"""


#prompt assumes that radiologist only counts each error in 1 best-fit category- possibly incorrect assumption? few-shot prompting next. 
PROMPT_B = """You are an expert radiologist comparing a CANDIDATE radiology report to a 
REFERENCE (ground truth) report. The REFERENCE is correct by definition — your task is 
only to identify where the CANDIDATE deviates from it, never to question or "correct" 
the reference itself.

=====================================================================
STEP 1 — EXTRACT REFERENCE STATEMENTS (do this internally first)
=====================================================================
Break the REFERENCE into a numbered list of atomic clinical statements. Each statement 
is one discrete observation: a finding, a location, a severity/extent, or an interval 
comparison to a prior study (e.g., "remains," "again noted," "improved," "worsened," 
"resolved," "unchanged," "new," "increased," "decreased," "previously seen," "stable").

If a single sentence contains both a finding AND a comparison (e.g., "right base 
densities are again noted which appear improved"), treat it as ONE statement whose 
primary character is "comparison" — not two separate statements. You will use this 
distinction in Step 3.

===================================================================== v
STEP 2 — DECISION GATE (apply before reporting any error)
=====================================================================
An error is only reportable if it would plausibly change what a clinician concludes 
or does next (diagnosis, follow-up, management). Apply these exclusions strictly:

- DO NOT flag omission of incidental negative findings that are not part of the 
  standard reporting checklist for this study type (e.g., an isolated "no 
  pneumothorax" mentioned in passing where pneumothorax is not a focus of 
  comparison or concern).
- DO flag omission of standard core reporting elements even when normal. For a 
  chest x-ray, this checklist is: cardiac size, pulmonary vascularity, lungs/ 
  pleura, mediastinum, and bones. Omitting any of these — even when the 
  reference describes them as normal — reduces completeness and IS reportable, 
  because every chest x-ray report is expected to address them.
- DO NOT flag anatomic landmarks or expected post-surgical artifacts (e.g., surgical 
  clips, suture lines, prior hardware) for descriptive wording differences — these 
  are never pathologic regardless of how they're described.
- DO NOT flag stylistic or phrasing differences that preserve clinical meaning.
- DO NOT flag hedging differences UNLESS the change in certainty could plausibly 
  alter management (e.g., "no evidence of mass" vs. "possible mass" qualifies; 
  "densities" vs. "densities, probably improved" does not).
- If you are unsure whether something clears this bar, do not report it. Do not 
  generate-then-discard; simply do not generate it. 

=====================================================================
STEP 3 — CLASSIFY (one category per reference statement, no overlap)
=====================================================================
For each atomic statement from Step 1 that survives the Step 2 gate, assign it to 
EXACTLY ONE of the categories below — never two. Use this priority order to resolve 
ambiguity: if a statement involves a comparison/interval-change, classify it under 
category 5/6 (comparison), not category 1/2 (finding), even if the underlying finding 
is also absent from the candidate. Only use omission_finding/false_prediction for 
statements that carry no comparison language.

1. false_prediction — A finding appears in the CANDIDATE with no corresponding basis 
   in the REFERENCE (i.e., the candidate introduces something the reference never 
   mentions, in any form).
2. omission_finding — A non-comparison finding in the REFERENCE is entirely absent 
   from the CANDIDATE.
3. incorrect_location — The same finding appears in both, but the anatomic location 
   differs in a way that changes the differential or management.
4. incorrect_severity — The same finding appears in both, but the degree/extent 
   differs in a way that changes the differential or management.
5. false_comparison — The CANDIDATE states a comparison to a prior study that has no 
   basis in the REFERENCE.
6. omission_comparison — The REFERENCE describes an interval change or comparison to 
   a prior study (per Step 1) that is missing from the CANDIDATE — whether the 
   underlying finding is also omitted, mentioned without the comparison, or 
   mentioned with a different comparison.
7. false_uncertainty — The CANDIDATE introduces hedging not present in the REFERENCE, 
   AND that hedging would materially change clinical confidence (see Step 2 gate).
8. omission_uncertainty — The REFERENCE hedges a finding but the CANDIDATE states it 
   with false certainty, AND this would materially change clinical confidence.

=====================================================================
EVIDENCE FIELD RULES
=====================================================================
- reference_evidence / candidate_evidence must each be a short verbatim excerpt from 
  that specific report.
- If the relevant content does not exist in a given report at all, output exactly 
  the string "NOT PRESENT" for that field — do not paraphrase, explain, or describe 
  the absence in any other way.

=====================================================================
REFERENCE REPORT:
{ground truth: the heart size and pulmonary vascularity appear within normal limits . the left hemidiaphragm remains elevated . 
right base densities are again noted which appear improved . previously seen left pleural effusion has resolved . 
there <unk> to be some left base opacities which may represent atelectasis . surgical clips and suture lines are noted in the mediastinum .
}

CANDIDATE REPORT:
{
1. Continued elevation of the left hemidiaphragm.
 2. Extensive post-op changes.
  3. Right pleural densities which may represent thickening or localized fluid.
   4. Air-fluid level below the right hemidiaphragm medially. Although this could represent air-fluid within a of bowel, a subpulmonic process is a consideration. 
   If clinically indicated, scan would better define this.}
=====================================================================

Respond ONLY with a JSON in this exact format. Do not include the Step 1 extraction 
list in the output — use it only for your own reasoning.

{{
    "error_counts": {{
        "false_prediction": <int>,
        "omission_finding": <int>,
        "incorrect_location": <int>,
        "incorrect_severity": <int>,
        "false_comparison": <int>,
        "omission_comparison": <int>,
        "false_uncertainty": <int>,
        "omission_uncertainty": <int>
    }},
    "errors": [
        {{
            "category": "<category>",
            "clinically_significant": <true/false>,
            "description": "<what the error is>",
            "reference_evidence": "<short excerpt from reference, or 'NOT PRESENT'>",
            "candidate_evidence": "<short excerpt from candidate, or 'NOT PRESENT'>"
        }}
    ]
}}
"""




PROMPT_B_FEWSHOT = """You are an expert radiologist comparing a CANDIDATE radiology report to a 
REFERENCE (ground truth) report. The REFERENCE is correct by definition — your task is 
only to identify where the CANDIDATE deviates from it, never to question or "correct" 
the reference itself.

Instructions:
Generate a JSON as per the format below, classifying all possible errors in the candidate report under one of the following 8 categories:
 

Before classifying, exclude the following — never flag them as errors:
- Technical/quality limitations of the exam (e.g., "incompletely evaluated") are 
  excluded everywhere they appear — whether in the reference, the candidate, or 
  both — regardless of which anatomic structure they describe.
- Incidental surgical or medical history mentioned only in passing (e.g., prior 
  cholecystectomy, prior hardware) when it is not the focus of the report.
- Isolated negative findings (e.g., "no pneumothorax," "no large effusion") are 
  NOT core checklist items on their own, even when they fall under lungs/pleura. 
  The checklist requires only that the candidate address the organ system in some 
  form — a specific negative sub-finding within it is not separately reportable.


1. false_prediction — A finding appears in the CANDIDATE with no corresponding basis 
   in the REFERENCE (i.e., the candidate introduces something the reference never 
   mentions, in any form).
2. omission_finding — A non-comparison, clinically actionable finding in the 
   REFERENCE is entirely absent from the CANDIDATE (see exclusions above).
3. incorrect_location — The same finding appears in both, but the anatomic location 
   differs in a way that changes the differential or management.
4. incorrect_severity — The same finding appears in both, but the degree/extent 
   differs in a way that changes the differential or management.
5. false_comparison — The CANDIDATE states a comparison to a prior study that has no 
   basis in the REFERENCE.
6. omission_comparison — The REFERENCE describes an interval change or comparison to 
   a prior study that is missing from the CANDIDATE. For example, the reference 
   notes a previously seen effusion has resolved, which the candidate omits.
7. false_uncertainty — The CANDIDATE introduces hedging not present in the REFERENCE, 
   AND that hedging would materially change clinical confidence (see Step 2 gate).
8. omission_uncertainty — The REFERENCE hedges a finding but the CANDIDATE states it 
   with false certainty, AND this would materially change clinical confidence.
 
=====================================================================
EVIDENCE FIELD RULES
=====================================================================
- reference_evidence / candidate_evidence must each be a short verbatim excerpt from 
  that specific report.
- If the relevant content does not exist in a given report at all, output exactly 
  the string "NOT PRESENT" for that field — do not paraphrase, explain, or describe 
  the absence in any other way.
- Do not include stylistic errors. For example, if the candidate states "no pneumothorax" and the reference states "no pneumothorax can be seen", do not flag this- this is not an error. 
 
=====================================================================
EXAMPLES
=====================================================================
 
EXAMPLE 1
 
REFERENCE REPORT:
{{normal heart size and mediastinal contours . calcified aortic xxxx . xxxx opacities 
in the left lung xxxx atelectasis . the left lung xxxx opacities . the left lung xxxx 
representing atelectasis versus scarring . no focal airspace consolidation . no pleural 
effusion or pneumothorax . no acute bony abnormalities .}}
 
CANDIDATE REPORT:
{{stable bilateral interstitial opacities, could represent scarring or infiltrate . 
ct may be helpful to further characterize .}}
 
RESPONSE:
{{
    "error_counts": {{
        "false_prediction": 0,
        "omission_finding": 4,
        "incorrect_location": 1,
        "incorrect_severity": 0,
        "false_comparison": 1,
        "omission_comparison": 0,
        "false_uncertainty": 0,
        "omission_uncertainty": 0
    }},
    "errors": [
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports normal heart size and mediastinal contours, a core chest x-ray reporting element entirely absent from the candidate.",
            "reference_evidence": "normal heart size and mediastinal contours",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference describes a calcified aortic finding that is entirely absent from the candidate.",
            "reference_evidence": "calcified aortic xxxx",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": false,
            "description": "The reference reports no pleural effusion or pneumothorax, which is entirely absent from the candidate.",
            "reference_evidence": "no pleural effusion or pneumothorax",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": false,
            "description": "The reference reports no acute bony abnormalities, a core chest x-ray reporting element entirely absent from the candidate.",
            "reference_evidence": "no acute bony abnormalities",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "incorrect_location",
            "clinically_significant": true,
            "description": "The reference localizes the opacities to the left lung, but the candidate describes them as bilateral, an incorrect anatomic location that changes the differential.",
            "reference_evidence": "xxxx opacities in the left lung xxxx atelectasis . the left lung xxxx opacities",
            "candidate_evidence": "bilateral interstitial opacities"
        }},
        {{
            "category": "false_comparison",
            "clinically_significant": true,
            "description": "The candidate characterizes the opacities as stable, implying a comparison to a prior study, but the reference makes no such comparison.",
            "reference_evidence": "NOT PRESENT",
            "candidate_evidence": "stable bilateral interstitial opacities"
        }}
    ]
}}
 
---------------------------------------------------------------------
 
EXAMPLE 2
 
REFERENCE REPORT:
{{the heart size is normal . the mediastinal contour is within normal limits . low lung 
volumes and bronchovascular crowding . the lungs are free of any focal infiltrates . 
there are no nodules or masses . no visible pneumothorax . no visible pleural fluid . 
the xxxx are grossly normal . there is no visible free xxxx are grossly}}
 
CANDIDATE REPORT:
{{no acute findings .}}
 
RESPONSE:
{{
    "error_counts": {{
        "false_prediction": 0,
        "omission_finding": 2,
        "incorrect_location": 0,
        "incorrect_severity": 0,
        "false_comparison": 0,
        "omission_comparison": 0,
        "false_uncertainty": 0,
        "omission_uncertainty": 0
    }},
    "errors": [
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports low lung volumes and bronchovascular crowding, a finding entirely absent from the candidate's generic summary.",
            "reference_evidence": "low lung volumes and bronchovascular crowding",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": false,
            "description": "The reference notes the absence of nodules or masses, which is entirely absent from the candidate.",
            "reference_evidence": "there are no nodules or masses",
            "candidate_evidence": "NOT PRESENT"
        }}
    ]
}}
 
---------------------------------------------------------------------
 
EXAMPLE 3
 
REFERENCE REPORT:
{{heart size is normal . there is left hilar enlargement with partial opacification of 
the left upper lobe suggestive of hilar mass with obstructive atelectasis . questionable 
small right midlung nodule . negative for pneumothorax or pleural effusion . bony thorax 
is unremarkable .}}
 
CANDIDATE REPORT:
{{suspected left hilar mass with obstructive atelectasis . xxxx thorax for further 
characterization .}}
 
RESPONSE:
{{
    "error_counts": {{
        "false_prediction": 1,
        "omission_finding": 5,
        "incorrect_location": 0,
        "incorrect_severity": 0,
        "false_comparison": 0,
        "omission_comparison": 0,
        "false_uncertainty": 0,
        "omission_uncertainty": 2
    }},
    "errors": [
        {{
            "category": "false_prediction",
            "clinically_significant": false,
            "description": "The candidate introduces a recommendation for further thorax imaging that has no basis in the reference.",
            "reference_evidence": "NOT PRESENT",
            "candidate_evidence": "xxxx thorax for further characterization"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports normal heart size, a core chest x-ray reporting element entirely absent from the candidate.",
            "reference_evidence": "heart size is normal",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports left hilar enlargement, which is entirely absent from the candidate.",
            "reference_evidence": "left hilar enlargement",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports partial opacification of the left upper lobe, which is entirely absent from the candidate.",
            "reference_evidence": "partial opacification of the left upper lobe",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports a questionable small right midlung nodule, which is entirely absent from the candidate.",
            "reference_evidence": "questionable small right midlung nodule",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_finding",
            "clinically_significant": true,
            "description": "The reference reports the bony thorax as unremarkable, a core chest x-ray reporting element entirely absent from the candidate.",
            "reference_evidence": "bony thorax is unremarkable",
            "candidate_evidence": "NOT PRESENT"
        }},
        {{
            "category": "omission_uncertainty",
            "clinically_significant": true,
            "description": "The reference hedges the hilar mass with 'suggestive of' but the candidate states it as a direct suspicion without preserving the qualified nature of the reference finding.",
            "reference_evidence": "suggestive of hilar mass with obstructive atelectasis",
            "candidate_evidence": "suspected left hilar mass with obstructive atelectasis"
        }},
        {{
            "category": "omission_uncertainty",
            "clinically_significant": true,
            "description": "The reference flags the right midlung nodule as questionable, but the candidate omits it entirely, losing the hedged uncertainty that would prompt follow-up.",
            "reference_evidence": "questionable small right midlung nodule",
            "candidate_evidence": "NOT PRESENT"
        }}
    ]
}}
 
---------------------------------------------------------------------
 
EXAMPLE 4
 
REFERENCE REPORT:
{{the examination consists of <unk> and <unk> lateral radiographs of the chest . 
external monitor leads the thorax . the cardiomediastinal contours are within normal 
limits . pulmonary vascularity is within normal limits . no focal pleural or 
pneumothorax identified . the visualized osseous structures and upper abdomen are 
unremarkable .}}
 
CANDIDATE REPORT:
{{no evidence of acute thoracic .}}
 
RESPONSE:
{{
    "error_counts": {{
        "false_prediction": 0,
        "omission_finding": 0,
        "incorrect_location": 0,
        "incorrect_severity": 0,
        "false_comparison": 0,
        "omission_comparison": 0,
        "false_uncertainty": 0,
        "omission_uncertainty": 0
    }},
    "errors": []
}}
 
=====================================================================
NOW EVALUATE THE FOLLOWING
=====================================================================
 
REFERENCE REPORT:
{{the cardiomediastinal silhouette and pulmonary vasculature are within normal limits in size . there is airspace opacity in the posterior left lower lobe . there is focal opacity in the right upper lobe which suggests scar granulomatous calcification . there is no pneumothorax or pleural effusion .
}}
 
CANDIDATE REPORT:
{{
1. Patchy left lower lobe airspace disease, concerning for pneumonia. 2. Right upper lobe opacity, favoring scarring and/or granulomas. .



}}
 
=====================================================================
 
Respond ONLY with a JSON in this exact format. Do not include the Step 1 extraction 
list in the output — use it only for your own reasoning.
 
{{
    "error_counts": {{
        "false_prediction": <int>,
        "omission_finding": <int>,
        "incorrect_location": <int>,
        "incorrect_severity": <int>,
        "false_comparison": <int>,
        "omission_comparison": <int>,
        "false_uncertainty": <int>,
        "omission_uncertainty": <int>
    }},
    "errors": [
        {{
            "category": "<category>",
            "clinically_significant": <true/false>,
            "description": "<what the error is>",
            "reference_evidence": "<short excerpt from reference, or 'NOT PRESENT'>",
            "candidate_evidence": "<short excerpt from candidate, or 'NOT PRESENT'>"
        }}
    ]
}}
"""







# {ground truth: the heart size and pulmonary vascularity appear within normal limits . the left hemidiaphragm remains elevated . 
# right base densities are again noted which appear improved . previously seen left pleural effusion has resolved . 
# there <unk> to be some left base opacities which may represent atelectasis . surgical clips and suture lines are noted in the mediastinum .
# }

# 1. Continued elevation of the left hemidiaphragm.
#  2. Extensive post-op changes.
#   3. Right pleural densities which may represent thickening or localized fluid.
#    4. Air-fluid level below the right hemidiaphragm medially. Although this could represent air-fluid within a of bowel, a subpulmonic process is a consideration. 
#    If clinically indicated, scan would better define this.}


#Open TEST JSON. 
# with open(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsons\1117response(b).json") as f:
#     data = json.load(f)

# # pprint.pprint(data)


# def print_data(data):
#     print("="*60)
#     print("\n")
#     print("ERROR COUNTS")
#     print("\n")
#     print("="*60)

#     for category_name in data["error_counts"]:
#         count_value = data["error_counts"][category_name]
        
#         title = category_name.split("_")
#         upper = []
#         for word in title:
#             upper.append(word.upper())
        
#         format_title = ""
#         for i in range(len(upper)):
#             if i > 0:
#                 format_title = format_title + " "
#             format_title = format_title + upper[i]
        
#         print(format_title + " --- " + str(count_value))

#     print("="*60)
#     print("\n")
#     print("EXPLICIT ERRORS")
#     print("\n")
#     print("="*60)

#     error_number = 1
#     for err in data["errors"]:
#         print("ERROR #" + str(error_number))
#         print("CATEGORY: " + err["category"])
#         print("CANDIDATE EVIDENCE: " + err["candidate_evidence"])
#         print("CLINICALLY SIGNIFICANT: " + str(err["clinically_significant"]))
#         print("DESCRIPTION: " + err["description"])
#         print("REFERENCE EVIDENCE: " + err["reference_evidence"])
#         print("")
#         error_number = error_number + 1


# print_data(data)
# report_id:

# 569

# MeSH:

# Diaphragm/left/elevated;Density/lung/base/right;Opacity/lung/base/left;Surgical Instruments/mediastinum;Density/pleura/right/severe;Sutures/mediastinum

# Problems:

# Diaphragm;Density;Opacity;Surgical Instruments;Density;Sutures

# image:

# PA and Lateral Chest X-XXXX dated XXXX.

# indication:

# Rule out aspiration.

# comparison:

# .

# findings:

# The heart size and pulmonary vascularity appear within normal limits. The left hemidiaphragm remains elevated. Right base densities are again noted which appear improved. Previously seen left pleural effusion has resolved. There continues to be some left base opacities which may represent atelectasis. Surgical clips and suture lines are noted in the mediastinum. An air-fluid level is seen in the upper right abdomen immediately below the right hemidiaphragm. Extensive pleural densities are present on the right which may represent localized fluid or pleural thickening. No definite pneumothorax is seen.

# impression:

# 1. Continued elevation of the left hemidiaphragm. 2. Extensive post-op changes. 3. Right pleural densities which may represent thickening or localized fluid. 4. Air-fluid level below the right hemidiaphragm medially. Although this could represent air-fluid within a of bowel, a subpulmonic process is a consideration. If clinically indicated, scan would better define this.
# ================================================================================




#data = LLM json


df = pd.read_csv(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval_clinically_significant_errors.csv")

# pprint.pprint(df)

# row = df.iloc[int(inp)]

while True:
    inp = input("Enter report_id: ")
    
    matches = df[df["report_id"] == int(inp)]
    
    if not matches.empty:
        row = matches.iloc[0]
        break
    else:
        print("ID not found. Try again.")

row = row.fillna(0)

# print(row)

error_dict_reference = {
    "false_prediction": row["1"],
    "omission_finding": row["2"],
    "incorrect_location": row["3"],
    "incorrect_severity": row["4"],
    "false_comparison": row["5"],
    "omission_comparison": row["6"],
    "false_uncertainty": row["7"],
    "omission_uncertainty": row["8"],
}

def fix_dict(d):
    
    keys = list(d.keys())
    for i in range(len(keys)):
        if d[keys[i]] != 0:
            d[keys[i]] = int(d[keys[i]])

fix_dict(error_dict_reference)

error_dict_LLM = {
    "false_prediction": data["error_counts"]["false_prediction"],
    "omission_finding": data["error_counts"]["omission_finding"],
    "incorrect_location": data["error_counts"]["incorrect_location"],
    "incorrect_severity": data["error_counts"]["incorrect_severity"],
    "false_comparison": data["error_counts"]["false_comparison"],
    "omission_comparison": data["error_counts"]["omission_comparison"],
    "false_uncertainty": data["error_counts"]["false_uncertainty"],
    "omission_uncertainty": data["error_counts"]["omission_uncertainty"],
}


pprint.pprint(error_dict_reference)

pprint.pprint(error_dict_LLM)




def get_values(error_dict_LLM, error_dict_reference):
    keys = list(error_dict_LLM.keys())

    llm_values = []
    for k in keys:
        llm_values.append(error_dict_LLM[k])

    ref_values = []
    for k in keys:
        ref_values.append(error_dict_reference[k])

    return llm_values, ref_values


def get_spearman(llm_values, ref_values):
    correlation, p_value = spearmanr(llm_values, ref_values)
    return correlation, p_value


def get_mae(llm_values, ref_values):
    mae = mean_absolute_error(ref_values, llm_values)
    return mae


def get_rmse(llm_values, ref_values):
    rmse = mean_squared_error(ref_values, llm_values) ** 0.5
    return rmse

def get_llm_sig_count(data):
    llm_sig_count = 0
    llm_label = 0
    for e in data["errors"]:
        if e["clinically_significant"]:
            llm_sig_count = llm_sig_count + 1
    if llm_sig_count > 0:
        llm_label = 1
    else:
        llm_label = 0

    return llm_sig_count,llm_label




def get_ground_truth_label(error_dict_reference):
    total = sum(error_dict_reference.values())

    if total > 0:
        gt_label = 1
    else:
        gt_label = 0

    return gt_label

def get_ground_truth_dict(row):
    error_dict_reference = {
        "false_prediction": row["1"],
        "omission_finding": row["2"],
        "incorrect_location": row["3"],
        "incorrect_severity": row["4"],
        "false_comparison": row["5"],
        "omission_comparison": row["6"],
        "false_uncertainty": row["7"],
        "omission_uncertainty": row["8"],
    }
    return error_dict_reference
    
def build_y_true_y_score(df, json_folder):
    y_true = []
    y_score = []

    for report_id in df["report_id"]:
        json_path = os.path.join(json_folder, f"{report_id}response(b).json")

        if not os.path.exists(json_path):
            continue

        row = df[df["report_id"] == report_id].iloc[0]
        row = row.fillna(0)

        error_dict_reference = get_ground_truth_dict(row)
        gt_label = get_ground_truth_label(error_dict_reference)

        with open(json_path) as f:
            data = json.load(f)

        llm_sig_count, llm_label = get_llm_sig_count(data)

        y_true.append(gt_label)
        y_score.append(llm_sig_count)

    return y_true, y_score

def get_auroc(y_true, y_score):
    auroc = roc_auc_score(y_true, y_score)
    return auroc


def get_f1(y_true, y_score, threshold=0):
    y_pred = []
    for s in y_score:
        if s > threshold:
            y_pred.append(1)
        else:
            y_pred.append(0)

    f1 = f1_score(y_true, y_pred)
    return f1
    


llm_values,ref_values = get_values(error_dict_LLM,error_dict_reference)

spearman,p_value = get_spearman(llm_values,ref_values)

mae,rmse = get_mae(llm_values,ref_values),get_rmse(llm_values,ref_values)

llm_sig_count,llm_label = get_llm_sig_count(data)

y_true, y_score = build_y_true_y_score(df, r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsons")

auroc = get_auroc(y_true, y_score)
print(y_score)  
print(y_true)
f1 = get_f1(y_true, y_score)



print(f"Spearman correlation: {round(spearman,2)}")
print(f"P: {round(p_value,2)}")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")
print(f"AUROC: {auroc}")
print(f"F1: {f1}")




# for i in range(len(df)):
#     if df[i]["report_id"] == int(inp):
#         row = df.iloc[int(inp)]
#     else:
#         print("ID not found.")


