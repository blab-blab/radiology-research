import anthropic
import pandas as pd
import json
import pprint as pprint

df = pd.read_csv(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv")

inp = input("Input a row to judge: ")
row = df.iloc[int(inp)]

def get_raw(row):
    findings = len(str(row["findings"])) > 0 and str(row["findings"]).lower() != "nan"
    impression = len(str(row["impression"])) > 0 and str(row["impression"]).lower() != "nan"
    
    if findings and impression:
        return row["findings"] + row["impression"]
    elif findings:
        return row["findings"]
    elif impression:
        return row["impression"]
    else:
        return ""

text_raw = get_raw(row) #use pandas to import this later and stuff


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

=====================================================================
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
with open(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\569response2.json") as f:
    data = json.load(f)

# pprint.pprint(data)


def print_data(data):
    print("="*60)
    print("\n")
    print("ERROR COUNTS")
    print("\n")
    print("="*60)

    for category_name in data["error_counts"]:
        count_value = data["error_counts"][category_name]
        
        title = category_name.split("_")
        upper = []
        for word in title:
            upper.append(word.upper())
        
        format_title = ""
        for i in range(len(upper)):
            if i > 0:
                format_title = format_title + " "
            format_title = format_title + upper[i]
        
        print(format_title + " --- " + str(count_value))

    print("="*60)
    print("\n")
    print("EXPLICIT ERRORS")
    print("\n")
    print("="*60)

    error_number = 1
    for err in data["errors"]:
        print("ERROR #" + str(error_number))
        print("CATEGORY: " + err["category"])
        print("CANDIDATE EVIDENCE: " + err["candidate_evidence"])
        print("CLINICALLY SIGNIFICANT: " + str(err["clinically_significant"]))
        print("DESCRIPTION: " + err["description"])
        print("REFERENCE EVIDENCE: " + err["reference_evidence"])
        print("")
        error_number = error_number + 1


print_data(data)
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