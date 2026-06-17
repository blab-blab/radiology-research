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

PROMPT_B = """ You are an expert radiologist comparing a CANDIDATE radiology report to a REFERENCE (ground truth) report.

Count errors in the candidate report by the following categories, and classify each as clinically significant or insignificant. 

BEFORE counting errors, complete this extraction step internally:

Step 1: List every phrase in the REFERENCE report that indicates an interval 
comparison to a prior study. Comparison language includes (but is not limited 
to): "remains," "again noted," "improved," "worsened," "resolved," "unchanged," 
"new," "increased," "decreased," "previously seen," "stable," "interval change."

Step 2: For each comparison phrase identified, check whether the candidate 
report conveys that SAME comparison (not just the same finding — the same 
directional change). If the candidate mentions the finding but drops the 
comparison/directionality, that is a separate omission_comparison error from 
any omission_finding error on the same sentence.

Step 3: Only after completing Steps 1-2, proceed to count errors using the 
categories below.



ERROR CATEGORIES:

1. false_prediction - False prediction of a finding- present in candidate but missing in reference. 
2. omission_finding - Finding is present in reference but missing from candidate 
3. incorrect_location - Finding is present but in wrong location
4. incorrect_severity - Finding is present but to the wrong degree or extent
5. false_comparison - Candidate report mentions a comparison to a prior study that is not present in the reference impression
6. omission_comparison - Reference describes a change or finding from a previous study but candidate leaves it out
7. false_uncertainty - Candidate uses hedging language that is not present in the reference
8. omission_uncertainty - Reference uses hedging language but candidate does not. (candidate states with false uncertainty)


Only report an error if it would plausibly affect clinical interpretation, 
follow-up recommendations, or patient management. Do NOT report errors for:
- Omission of normal/negative findings (e.g., "no pneumothorax," "heart size 
  normal") unless their absence itself is clinically misleading
- Minor wording/style differences that don't change clinical meaning
- Hedging language differences (e.g., "may represent" vs. "represents") 
  UNLESS the change in certainty could alter management
If you are uncertain whether a discrepancy meets this bar, do not report it.

Additionally, only flag false_uncertainty or omission_uncertainty if the change in hedging 
materially changes how confident a clinician would be in acting on the finding 
(e.g., "no evidence of mass" vs. "possible mass" is significant; "right base 
densities" vs. "right base densities, probably improved" is not).

After drafting your error list, review it once more and remove any error that 
a practicing radiologist would consider too minor to mention in a clinical 
quality review.

REFERENCE REPORT:
{ground truth: the heart size and pulmonary vascularity appear within normal limits . the left hemidiaphragm remains elevated . 
right base densities are again noted which appear improved . previously seen left pleural effusion has resolved . 
there <unk> to be some left base opacities which may represent atelectasis . surgical clips and suture lines are noted in the mediastinum .
}

CANDIDATE REPORT:


{1. Continued elevation of the left hemidiaphragm.
 2. Extensive post-op changes.
  3. Right pleural densities which may represent thickening or localized fluid.
   4. Air-fluid level below the right hemidiaphragm medially. Although this could represent air-fluid within a of bowel, a subpulmonic process is a consideration. 
   If clinically indicated, scan would better define this.}

Respond ONLY with a JSON in this exact format:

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
      "reference_evidence": "<short excerpt from reference>",
      "candidate_evidence": "<short excerpt from candidate>"
    }}
  ]
}}


"""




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