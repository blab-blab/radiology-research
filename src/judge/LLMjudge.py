import anthropic
import pandas as pd
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score
import pprint as pprint
from scipy.stats import spearmanr
import os

INCLUDE_INSIGNIFICANT_ERRORS = True



SIG_CSV_PATH   = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval_clinically_significant_errors.csv"
INSIG_CSV_PATH = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval-clinically_insignificant_errors.csv"
JSON_FOLDER    = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsons"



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


PROMPT_B_FEWSHOT = ""You are an expert radiologist comparing a CANDIDATE radiology report to a
REFERENCE (ground truth) report. The REFERENCE is correct by definition — your task is
only to identify where the CANDIDATE deviates from it, never to question or "correct"
the reference itself.

Instructions:
Generate a JSON as per the format below, classifying all possible errors in the candidate report under one of the following 8 categories:

Before classifying, exclude the following — never flag them as errors:


Technical/quality limitations of the exam (e.g., "incompletely evaluated") are
excluded everywhere they appear — whether in the reference, the candidate, or
both — regardless of which anatomic structure they describe.
Incidental surgical or medical history mentioned only in passing (e.g., prior
cholecystectomy, prior hardware) when it is not the focus of the report.
Isolated negative findings (e.g., "no pneumothorax," "no large effusion") are
NEVER independently reportable omission_finding errors, even when they appear
prominently in the reference. The checklist requires only that the candidate
address the organ system in some form — a specific negative sub-finding within
it is not separately reportable. Example: if the reference says "no pneumothorax
or pleural effusion" and the candidate addresses the lungs without mentioning
these specifically, this is NOT an error.
A structure described as normal, unremarkable, or within normal limits (e.g.,
"heart size is within normal limits," "trachea is midline," "bony structures are
unremarkable") is a negative finding phrased affirmatively rather than as "no X."
These fall under the SAME exclusion as isolated negative findings above and are
NOT independently reportable omission_finding errors when absent from the
candidate, UNLESS the candidate's omission of that structure also causes it to
miss a separate, actionable finding (e.g., omitting "cardiomediastinal contour
is normal" is not an error; omitting it because the candidate also fails to
mention an actual mass distorting that contour is — but the error in that case
is the missed mass, not the missed normalcy statement).



false_prediction — A finding appears in the CANDIDATE with no corresponding basis
in the REFERENCE (i.e., the candidate introduces something the reference never
mentions, in any form).
IMPORTANT: Do not flag etiologic or diagnostic interpretations as false_prediction
when they represent standard radiological framing of a finding the reference does
describe. For example, calling an airspace opacity "concerning for pneumonia" is
conventional radiological interpretation of an agreed-upon finding — not an
invented finding. Likewise, attaching a common benign-etiology label to a nodule
the reference already describes (e.g., calling a reference-confirmed nodule a
"granuloma," "hamartoma," or "old/healed nodule") is standard differential framing
of an agreed-upon finding, not an invented finding — even though the reference
itself does not characterize the nodule's etiology. Reserve false_prediction for
findings, structures, anatomic regions, or recommendations with no basis in the
reference at all.
omission_finding — A non-comparison, clinically actionable finding in the
REFERENCE is entirely absent from the CANDIDATE (see exclusions above).
IMPORTANT: This includes cases where the candidate restates a finding the
reference also describes, but drops a quantitative detail attached to it — such
as a measurement, size, or count — that materially affects management (e.g.,
nodule follow-up intervals depend on size). A finding stripped of its stated
measurement is not the "same" finding for checklist purposes; the missing
measurement is itself a reportable omission_finding, separate from whether the
finding's existence was otherwise preserved.
incorrect_location — The same finding appears in both, but the anatomic location
differs in a way that changes the differential or management.
IMPORTANT: Do not flag the omission of a sub-segment qualifier (e.g., "posterior,"
"medial," "superior") as an incorrect_location error unless that sub-segment
distinction materially changes the differential or management (e.g., RUL vs. RLL
does; "posterior LLL" vs. "LLL" on a plain film generally does not, given the
inherent limits of plain-film sub-segmental localization).
incorrect_severity — The same finding appears in both, but the degree/extent
differs in a way that changes the differential or management.
false_comparison — The CANDIDATE states a comparison to a prior study that has no
basis in the REFERENCE.
omission_comparison — The REFERENCE describes an interval change or comparison to
a prior study that is missing from the CANDIDATE. For example, the reference
notes a previously seen effusion has resolved, which the candidate omits.
false_uncertainty — The CANDIDATE introduces hedging not present in the REFERENCE,
AND that hedging would materially change clinical confidence.
IMPORTANT: false_uncertainty requires a genuinely weaker epistemic claim — e.g.,
the candidate uses "cannot exclude," "possible," or "may represent" where the
reference states a finding directly or with higher confidence. Synonym-level
variation in hedging language does NOT qualify. For example, "favoring X" vs.
"suggests X" are semantically equivalent hedges — do not flag this as an error.
omission_uncertainty — The REFERENCE hedges a finding but the CANDIDATE states it
with false certainty, AND this would materially change clinical confidence.


Every error you identify must also be marked with a "clinically_significant" field
(true or false). Clinically insignificant errors are real deviations from the
reference that a radiologist would still note on careful review, but that are
unlikely to change management or patient outcome (e.g., omitting a small incidental
calcified granuloma). Clinically significant errors are deviations that could
plausibly affect diagnosis, workup, or treatment. Always classify and report BOTH
significant and insignificant errors — do not discard an error just because it is
minor; mark it "clinically_significant": false instead.

=====================================================================
SENIOR RADIOLOGIST GATE

Before classifying any error, ask: would a senior radiologist reviewing both reports
side-by-side flag this as a reportable deviation, or would they consider the two
reports substantively equivalent on this point? If the reports are substantively
equivalent — even if the wording differs — do not classify it as an error.

=====================================================================
EVIDENCE FIELD RULES


reference_evidence / candidate_evidence must each be a short verbatim excerpt from
that specific report.
If the relevant content does not exist in a given report at all, output exactly
the string "NOT PRESENT" for that field — do not paraphrase, explain, or describe
the absence in any other way.
Do not include stylistic errors. For example, if the candidate states "no
pneumothorax" and the reference states "no pneumothorax can be seen," do not flag
this — this is not an error.


=====================================================================
EXAMPLES

EXAMPLE 1

REFERENCE REPORT:
{{stable heart size . diffuse bilateral interstitial opacities . no pneumothorax . no
effusions . no acute bony abnormalities .}}

CANDIDATE REPORT:
{{stable bilateral interstitial opacities, could represent scarring or infiltrate .
ct may be helpful to further characterize .}}

RESPONSE:
{{
"error_counts": {{
"false_prediction": 2,
"omission_finding": 2,
"incorrect_location": 1,
"incorrect_severity": 0,
"false_comparison": 0,
"omission_comparison": 1,
"false_uncertainty": 0,
"omission_uncertainty": 0
}},
"errors": [
{{
"category": "omission_finding",
"clinically_significant": true,
"description": "The reference reports stable heart size, a core chest x-ray reporting element entirely absent from the candidate.",
"reference_evidence": "stable heart size",
"candidate_evidence": "NOT PRESENT"
}},
{{
"category": "omission_finding",
"clinically_significant": true,
"description": "The reference reports no acute bony abnormalities, a core chest x-ray reporting element entirely absent from the candidate.",
"reference_evidence": "no acute bony abnormalities",
"candidate_evidence": "NOT PRESENT"
}},
{{
"category": "incorrect_location",
"clinically_significant": true,
"description": "The reference attributes the 'stable' interval-comparison descriptor to the heart size, but the candidate reattaches it to the lung opacities instead, shifting which finding is being described as unchanged from a prior exam.",
"reference_evidence": "stable heart size",
"candidate_evidence": "stable bilateral interstitial opacities"
}},
{{
"category": "omission_comparison",
"clinically_significant": true,
"description": "The reference's interval comparison for heart size (described as stable) is dropped entirely, since the candidate omits heart size altogether.",
"reference_evidence": "stable heart size",
"candidate_evidence": "NOT PRESENT"
}},
{{
"category": "false_prediction",
"clinically_significant": true,
"description": "The candidate introduces a differential of scarring or infiltrate for the opacities that has no basis in the reference.",
"reference_evidence": "NOT PRESENT",
"candidate_evidence": "could represent scarring or infiltrate"
}},
{{
"category": "false_prediction",
"clinically_significant": false,
"description": "The candidate recommends CT follow-up to further characterize the opacities, a recommendation with no basis in the reference.",
"reference_evidence": "NOT PRESENT",
"candidate_evidence": "ct may be helpful to further characterize"
}}
]
}}


EXAMPLE 2

REFERENCE REPORT:
{{the heart size is normal . the mediastinal contour is within normal limits . the lungs
are free of any focal infiltrates . there is a small calcified granuloma within the left
upper lobe . there are no nodules or masses . no visible pneumothorax . no visible
pleural fluid . the xxxx are grossly normal . there is no visible free intraperitoneal
air under the diaphragm .}}

CANDIDATE REPORT:
{{no acute findings .}}

RESPONSE:
{{
"error_counts": {{
"false_prediction": 0,
"omission_finding": 1,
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
"clinically_significant": false,
"description": "The reference reports a small calcified granuloma in the left upper lobe, a benign and incidental but still concrete finding entirely absent from the candidate's generic summary.",
"reference_evidence": "small calcified granuloma within the left upper lobe",
"candidate_evidence": "NOT PRESENT"
}}
]
}}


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
"omission_finding": 2,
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
"description": "The reference reports left hilar enlargement, which is entirely absent from the candidate.",
"reference_evidence": "left hilar enlargement",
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

NOTE: The reference's "heart size is normal" and "bony thorax is unremarkable" are
NOT flagged here, since affirmative normal-limits statements fall under the same
exclusion as isolated negative findings.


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
"omission_finding": 1,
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
"clinically_significant": false,
"description": "The reference notes external monitor leads overlying the thorax, a technical/device observation entirely absent from the candidate's generic summary.",
"reference_evidence": "external monitor leads the thorax",
"candidate_evidence": "NOT PRESENT"
}}
]
}}


=====================================================================
NOW EVALUATE THE FOLLOWING

REFERENCE REPORT (GROUND-TRUTH):
{{stable enlarged cardiac silhouette . persistent bilateral lower lobe airspace not significantly xxxx compared to prior
 . no pleural effusion or pneumothorax . no acute bony abnormality .

}}

CANDIDATE REPORT:
{{No significant change compared to prior. Bibasilar airspace disease may represent infection or mild edema.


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
"false_comparison": 0,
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





df_sig   = pd.read_csv(SIG_CSV_PATH)
df_insig = pd.read_csv(INSIG_CSV_PATH)


def get_row(df, report_id):
    matches = df[df["report_id"] == report_id]

    if matches.empty:
        return None
    
    row = matches.iloc[0].fillna(0)
    return row



def build_error_dict_from_row(row):
    error_dict = {
        "false_prediction":   int(row["1"]) if row["1"] != 0 else 0,
        "omission_finding":   int(row["2"]) if row["2"] != 0 else 0,
        "incorrect_location": int(row["3"]) if row["3"] != 0 else 0,
        "incorrect_severity": int(row["4"]) if row["4"] != 0 else 0,
        "false_comparison":   int(row["5"]) if row["5"] != 0 else 0,
        "omission_comparison":int(row["6"]) if row["6"] != 0 else 0,
        "false_uncertainty":  int(row["7"]) if row["7"] != 0 else 0,
        "omission_uncertainty":int(row["8"]) if row["8"] != 0 else 0,
    }
    return error_dict



def combine_error_dicts(dict_sig, dict_insig):
    combined = {}
    for key in dict_sig:
        combined[key] = dict_sig[key] + dict_insig[key]
    return combined


def build_llm_error_dict_sig_only(data):
    #only significant errors
    llm_dict = {
        "false_prediction":    0,
        "omission_finding":    0,
        "incorrect_location":  0,
        "incorrect_severity":  0,
        "false_comparison":    0,
        "omission_comparison": 0,
        "false_uncertainty":   0,
        "omission_uncertainty":0,
    }
    for error in data["errors"]:
        if error["clinically_significant"] == True:
            category = error["category"]
            if category in llm_dict:
                llm_dict[category] += 1
    return llm_dict


def build_llm_error_dict_all(data):
    #all errors
    llm_dict = {
        "false_prediction":    0,
        "omission_finding":    0,
        "incorrect_location":  0,
        "incorrect_severity":  0,
        "false_comparison":    0,
        "omission_comparison": 0,
        "false_uncertainty":   0,
        "omission_uncertainty":0,
    }
    for error in data["errors"]:
        category = error["category"]
        if category in llm_dict:
            llm_dict[category] += 1
    return llm_dict


def get_values(llm_dict, ref_dict):
    keys = list(llm_dict.keys())
    llm_values = [llm_dict[k] for k in keys]
    ref_values = [ref_dict[k] for k in keys]
    return llm_values, ref_values


def get_spearman(llm_values, ref_values):
    correlation, p_value = spearmanr(llm_values, ref_values)
    return correlation, p_value


def get_mae(llm_values, ref_values):
    return mean_absolute_error(ref_values, llm_values)


def get_rmse(llm_values, ref_values):
    return mean_squared_error(ref_values, llm_values) ** 0.5



# sig only
# y_true  = 1 only if the sig ground truth has any errors, otherwise it's 0
# y_score = # of significant errors (LLM)

def get_sig_label_from_dict(error_dict_sig):
    if sum(error_dict_sig.values()) > 0:
        return 1
    else:
        return 0


def get_llm_sig_count(data):
    count = 0
    for error in data["errors"]:
        if error["clinically_significant"] == True:
            count += 1
    return count


def build_auroc_inputs(df_sig, json_folder):

    y_true  = []
    y_score = []

    for report_id in df_sig["report_id"]:
        json_path = os.path.join(json_folder, f"{report_id}response(b).json")

        if not os.path.exists(json_path):
            continue

        row_sig = get_row(df_sig, report_id)
        if row_sig is None:
            continue

        error_dict_sig = build_error_dict_from_row(row_sig)
        gt_label       = get_sig_label_from_dict(error_dict_sig)

        with open(json_path) as f:
            data = json.load(f)

        llm_sig_count = get_llm_sig_count(data)

        y_true.append(gt_label)
        y_score.append(llm_sig_count)

    return y_true, y_score


def get_auroc(y_true, y_score):
    return roc_auc_score(y_true, y_score)


def get_f1(y_true, y_score, threshold=0):
    y_pred = [1 if s > threshold else 0 for s in y_score]
    return f1_score(y_true, y_pred)



def print_data(data):
    print("=" * 60)
    print("\nERROR COUNTS\n")
    print("=" * 60)
    for category_name in data["error_counts"]:
        count_value = data["error_counts"][category_name]
        format_title = " ".join(w.upper() for w in category_name.split("_"))
        print(format_title + " --- " + str(count_value))

    print("=" * 60)
    print("\nEXPLICIT ERRORS\n")
    print("=" * 60)
    for i, err in enumerate(data["errors"], start=1):
        print(f"ERROR #{i}")
        print("CATEGORY: "            + err["category"])
        print("CANDIDATE EVIDENCE: "  + err["candidate_evidence"])
        print("CLINICALLY SIGNIFICANT: " + str(err["clinically_significant"]))
        print("DESCRIPTION: "         + err["description"])
        print("REFERENCE EVIDENCE: "  + err["reference_evidence"])
        print("")



while True:
    inp = input("Enter report_id: ")

    row_sig   = get_row(df_sig,   int(inp))
    row_insig = get_row(df_insig, int(inp))

    if row_sig is not None:
        break
    else:
        print("ID not found in sig CSV. Try again.")


error_dict_sig   = build_error_dict_from_row(row_sig)
error_dict_insig = build_error_dict_from_row(row_insig) if row_insig is not None else {k: 0 for k in error_dict_sig}
error_dict_combined = combine_error_dicts(error_dict_sig, error_dict_insig)


with open(os.path.join(JSON_FOLDER, f"{inp}response(b).json")) as f:
    data = json.load(f)


llm_dict_sig_only = build_llm_error_dict_sig_only(data)
llm_dict_all      = build_llm_error_dict_all(data)

if INCLUDE_INSIGNIFICANT_ERRORS:
    print("\n[Toggle: Insignificant errors INCLUDED in Spearman/MAE/RMSE]")
    ref_dict_for_stats = error_dict_combined   
    llm_dict_for_stats = llm_dict_all        
else:
    print("\n[Toggle: Only SIGNIFICANT errors in Spearman/MAE/RMSE]")
    ref_dict_for_stats = error_dict_sig       
    llm_dict_for_stats = llm_dict_sig_only     


# print("\nGround truth (sig only):")
# pprint.pprint(error_dict_sig)

# if INCLUDE_INSIGNIFICANT_ERRORS:
#     print("\nGround truth (insig only):")
#     pprint.pprint(error_dict_insig)
#     print("\nGround truth (combined):")
#     pprint.pprint(error_dict_combined)

# print("\nLLM errors used for stats:")
# pprint.pprint(llm_dict_for_stats)


llm_values, ref_values = get_values(llm_dict_for_stats, ref_dict_for_stats)
spearman, p_value      = get_spearman(llm_values, ref_values)
mae                    = get_mae(llm_values, ref_values)
rmse                   = get_rmse(llm_values, ref_values)


y_true, y_score = build_auroc_inputs(df_sig, JSON_FOLDER)
auroc           = get_auroc(y_true, y_score)
f1              = get_f1(y_true, y_score)

print(f"\ny_score (LLM significant counts): {y_score}")
print(f"y_true  (Reference significant labels):  {y_true}")

print(f"\nSpearman correlation: {round(spearman, 2)}")
print(f"P-value:              {round(p_value, 2)}")
print(f"MAE:                  {mae}")
print(f"RMSE:                 {rmse}")
print(f"\nAUROC (sig only):     {auroc}")
print(f"F1    (sig only):     {f1}")



#questions:
#only comparing IMPRESSION of candidate to reference, correct?
#ask about the specificity and depth of nonllmjudge
#is there anywhere to find the annotations of the ground truth reports, not just the numbers?
#more specific guidelines for "clinically_significant"