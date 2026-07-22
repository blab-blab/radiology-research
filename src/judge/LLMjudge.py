import anthropic
import pandas as pd
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score
import pprint as pprint
from scipy.stats import spearmanr
import os
import ollama

INCLUDE_INSIGNIFICANT_ERRORS = True

#Cloud model is smarter, but bigger bottleneck because has to connect to cloud and process request, parse etc. Local model is faster, but even locally still has delay when parsing and pushing and pulling from localhost, AND is less accurate.

MODEL_NAME = "qwen3:8b"
SIG_CSV_PATH   = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval_clinically_significant_errors.csv"
INSIG_CSV_PATH = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval-clinically_insignificant_errors.csv"
JSON_FOLDER    = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsonsRevised2"
CLEAN_TABLE = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv"
OUTPUT_FOLDER = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\Qwen3-8B"
def build_prompt(findings_text, impression_text):
    return PROMPT_A.format(findings_text=findings_text, impression_text=impression_text)


import threading
import msvcrt

import requests
import json

def grade_report(findings_text, impression_text, model=MODEL_NAME, timeout=10):
    prompt = build_prompt(findings_text, impression_text) + "/no_think"
    print(len(prompt), "chars")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 512},
        "format": "json",
        "stream": False
    }

    session = requests.Session()
    try:
        resp = session.post(
            "http://localhost:11434/api/chat",
            json=payload,
            timeout=timeout
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        print(f"Timed out after {timeout}s, skipping.")
        session.close()  # closes the socket -> ollama detects disconnect and aborts generation
        return None
    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        return None
    finally:
        session.close()

    raw = data["message"]["content"]
    print("RAW OUTPUT:\n", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().strip("```json").strip("```").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            print("Still couldn't parse, skipping.")
            return None


# def grade_report(findings_text, impression_text, model=MODEL_NAME):
#     prompt = build_prompt(findings_text, impression_text) + "If you get stuck for over 30 seconds, just skip it and return None, /no_think"
#     print(len(prompt), "chars")
#     print("Built prompt")

#     result_container = {}

#     def call_ollama():
#         try:
#             response = ollama.chat(
#                 model=model,
#                 messages=[{"role": "user", "content": prompt}],
#                 think=False,
#                 options={"temperature": 0, "num_ctx": 4096},
#                 format="json"
#             )
#             result_container["response"] = response
#         except Exception as e:
#             result_container["error"] = e

#     thread = threading.Thread(target=call_ollama, daemon=True)
#     thread.start()

#     print("Press any key to skip this report...")
#     skipped = False
#     while thread.is_alive():
#         if msvcrt.kbhit():
#             msvcrt.getch()  # consume the keypress
#             print("Key pressed, skipping this report.")
#             skipped = True
#             break
#         thread.join(timeout=0.1)

#     if skipped:
#         return None

#     if "error" in result_container:
#         print(f"Error during ollama.chat: {result_container['error']}")
#         return None

#     response = result_container["response"]
#     print("Received response!")
#     raw = response["message"]["content"]
#     print("RAW OUTPUT:\n", raw)
#     try:
#         return json.loads(raw)
#     except json.JSONDecodeError:
#         print("Decode error, trying again!")
#         cleaned = raw.strip().strip("```json").strip("```").strip()
#         return json.loads(cleaned)
    

def get_row(df):
    inp = 999999999
    while int(inp) > len(df):
        inp = input("Report ID to be scored: ")
    
    for i in range(len(df)):
        # print(df.iloc[i]['report_id'])
        if df.iloc[i]['report_id'] == int(inp):
            return df.iloc[i]
    return None 

def save_report_response(data, report_id, model=MODEL_NAME, output_folder=OUTPUT_FOLDER):
    os.makedirs(output_folder, exist_ok=True)
    filename = f"Report{report_id}_{model.replace(':', '-')}_response.json"
    filepath = os.path.join(output_folder, filename)

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved to {filepath}")
    return filepath

# PROMPT_A = """You are a professional radiologist evaluating the quality of a radiology report. Score the report on each aspect from 1-5 using the level descriptions below,
# citing specific evidence and identifying specific issues.

# GENERAL CALIBRATION NOTE:
# Radiology reports are often intentionally brief. Do not equate length,
# explicit subheadings, or itemized restatement of every finding with quality. Judge based on clinical purpose, not verbosity.
# An Impression is a summary, not a transcript: it does not need to repeat every routine negative finding individually
# (e.g. "no pneumothorax", "no effusion") as long as the overall conclusion clearly outlines them
# (e.g. "without acute pulmonary disease").

# ASPECTS AND SCORE ANCHORS:

# structure_completeness — Does the Impression address everything clinically important raised in the Findings?
#   5 = Every clinically significant finding (abnormal, uncertain, or actionable) from Findings is reflected in the
#       Impression, even if routine negatives are condensed into a general statement. Findings/Impression are clearly
#       distinguishable even without headers.
#   3 = Impression captures the main finding(s) but omits or understates a secondary clinically relevant detail.
#   1 = Impression omits a clinically significant finding entirely, or Findings/Impression cannot be meaningfully separated.

# clarity_concision — Is the language clear, concise, and unambiguous?
#   5 = Precise, standard radiology phrasing with no ambiguity; no unnecessary hedging or padding.
#   3 = Understandable but has some vague or unnecessarily wordy phrasing.
#   1 = Ambiguous, contradictory, or confusing language that could be misread clinically.

# internal_consistency — Do Findings and Impression align without contradiction?
#   5 = Impression follows directly from Findings with no contradictions or unsupported additions.
#   3 = Minor wording inconsistency that doesn't change clinical meaning.
#   1 = Impression contradicts or is unsupported by Findings.

# actionability_language — Are next steps and clinical implications handled appropriately?
#   5 = For abnormal/uncertain findings, a specific, clinically appropriate next step (further imaging, comparison,
#       clinical correlation) is recommended. For normal/routine findings that warrant no follow-up, the absence of
#       recommendation language is correct and should NOT be penalized. Avoids vague hedge-actions like "follow up
#       as clinically indicated" with no specificity when a more concrete recommendation is possible.
#   3 = A follow-up is recommended but is generic/non-specific where specificity was achievable, or a borderline
#       finding lacks any clinical-correlation language.
#   1 = A significant or uncertain finding has no recommendation at all, or a recommendation is made for a finding
#       that doesn't warrant one (overreach).

# uncertainty_handling — Is hedging calibrated correctly?
#   5 = Confident language used for clear findings; appropriate hedges ("probably", "likely", "difficult to exclude")
#       used only for genuinely uncertain findings.
#   3 = Some over- or under-hedging that doesn't materially mislead.
#   1 = False certainty about an uncertain finding, or excessive hedging on a clear finding.

# CALIBRATION EXAMPLE (score this as practice before scoring the target report):
# Findings: "The cardiac silhouette is borderline enlarged. Otherwise, there is no focal opacity. Mediastinal
# contours are within normal limits. There is no large pleural effusion. No pneumothorax."
# Impression: "Borderline enlargement of the cardiac silhouette without acute pulmonary disease."

# Correct scores: structure_completeness=5 (the one positive finding, borderline cardiomegaly, is carried forward;
# the routine negatives are correctly subsumed under "without acute pulmonary disease" rather than restated),
# clarity_concision=5, internal_consistency=5, actionability_language=5 (no follow-up needed for a borderline,
# non-acute finding), uncertainty_handling=5 ("borderline" is the correct hedge for a borderline finding).



# REPORT TO EVALUATE:
# Findings: {findings_text}
# Impression: {impression_text}

# Respond ONLY with a JSON output in this exact format, and add more issues IN THE SAME FORMAT as necessary:

# {{
#     "scores": {{
#         "structure_completeness": <1-5>,
#         "clarity_concision": <1-5>,
#         "internal_consistency": <1-5>,
#         "actionability_language": <1-5>,
#         "uncertainty_handling": <1-5>
#     }},
#     "issues": [
#         {{
#             "aspect": "(aspect name)",
#             "problem": "(description of problem)",
#             "evidence": "(short excerpt from the report)"
#         }}
#     ]
# }}
# """

PROMPT_A = """You are a professional radiologist evaluating the quality of a radiology report. Score the report on each aspect from 1-4 using the level descriptions below,
citing specific evidence and identifying specific issues.

GENERAL CALIBRATION NOTE:
Radiology reports are often intentionally brief. Do not equate length,
explicit subheadings, or itemized restatement of every finding with quality. Judge based on clinical purpose, not verbosity.
An Impression is a summary, not a transcript: it does not need to repeat every routine negative finding individually
(e.g. "no pneumothorax", "no effusion") as long as the overall conclusion clearly outlines them
(e.g. "without acute pulmonary disease").

ASPECTS AND SCORE ANCHORS:

structure_completeness — Does the Impression address everything clinically important raised in the Findings?
  4 = Every clinically significant finding (abnormal, uncertain, or actionable) from Findings is reflected in the
      Impression, even if routine negatives are condensed into a general statement. Findings/Impression are clearly
      distinguishable even without headers.
  3 = All clinically significant findings are captured, but phrasing is slightly less precise than ideal
      (e.g. a secondary finding is implied rather than stated outright, or ordering buries a relevant point).
  2 = Impression captures the main finding(s) but omits or meaningfully understates a secondary clinically
      relevant detail.
  1 = Impression omits a clinically significant finding entirely, or Findings/Impression cannot be meaningfully
      separated.

clarity_concision — Is the language clear, concise, and unambiguous?
  4 = Precise, standard radiology phrasing with no ambiguity; no unnecessary hedging or padding.
  3 = Understandable with only minor wordiness or a slightly non-standard phrase that doesn't risk misreading.
  2 = Understandable but has some vague or unnecessarily wordy phrasing that could slow clinical interpretation.
  1 = Ambiguous, contradictory, or confusing language that could be misread clinically.

internal_consistency — Do Findings and Impression align without contradiction?
  4 = Impression follows directly from Findings with no contradictions or unsupported additions.
  3 = Minor wording inconsistency that doesn't change clinical meaning (e.g. slightly different descriptor for
      the same finding).
  2 = A noticeable inconsistency exists (e.g. severity or laterality described differently) but the overall
      clinical takeaway is still recoverable.
  1 = Impression contradicts or is unsupported by Findings.

actionability_language — Are next steps and clinical implications handled appropriately?
  4 = For abnormal/uncertain findings, a specific, clinically appropriate next step (further imaging, comparison,
      clinical correlation) is recommended. For normal/routine findings that warrant no follow-up, the absence of
      recommendation language is correct and should NOT be penalized. Avoids vague hedge-actions like "follow up
      as clinically indicated" with no specificity when a more concrete recommendation is possible.
  3 = A follow-up is recommended but is generic/non-specific where specificity was achievable, OR a borderline/
      equivocal finding receives a recommendation that is a bit stronger or more cautious than strictly necessary
      (mild overreach, not clinically unreasonable).
  2 = A borderline finding lacks any clinical-correlation or follow-up language where at least a general mention
      was warranted, OR a recommendation is made for a finding that is only mildly incidental (clearer overreach,
      but not for a plainly normal finding).
  1 = A significant or uncertain finding has no recommendation at all, or a recommendation is made for a clearly
      normal/incidental finding with no clinical basis (clear overreach).

uncertainty_handling — Is hedging calibrated correctly?
  4 = Confident language used for clear findings; appropriate hedges ("probably", "likely", "difficult to exclude")
      used only for genuinely uncertain findings.
  3 = Hedge word choice is slightly off calibration (e.g. "possible" where "likely" fits better) but doesn't
      change clinical interpretation.
  2 = Noticeable over- or under-hedging on one finding that could shift how urgently a reader treats it.
  1 = False certainty about an uncertain finding, or excessive hedging on a clear finding.

CALIBRATION EXAMPLES (score these as practice before scoring the target report):

Example 1 — clean report:
Findings: "The cardiac silhouette is borderline enlarged. Otherwise, there is no focal opacity. Mediastinal
contours are within normal limits. There is no large pleural effusion. No pneumothorax."
Impression: "Borderline enlargement of the cardiac silhouette without acute pulmonary disease."

Correct scores: structure_completeness=4 (the one positive finding, borderline cardiomegaly, is carried forward;
the routine negatives are correctly subsumed under "without acute pulmonary disease" rather than restated),
clarity_concision=4, internal_consistency=4, actionability_language=4 (no follow-up needed for a borderline,
non-acute finding), uncertainty_handling=4 ("borderline" is the correct hedge for a borderline finding).

Example 2 — borderline actionability case:
Findings: "There is a 4mm noncalcified pulmonary nodule in the right upper lobe, indeterminate. Lungs are
otherwise clear. No effusion or pneumothorax."
Impression: "4mm indeterminate right upper lobe nodule. Recommend dedicated chest CT with contrast within
1 month, plus PET imaging and pulmonary consultation to fully characterize."

Correct scores: structure_completeness=4, clarity_concision=4, internal_consistency=4,
actionability_language=3 (a follow-up recommendation is warranted here, but per standard nodule follow-up
guidelines a sub-6mm indeterminate nodule typically only needs routine low-dose CT follow-up at a longer
interval — recommending contrast CT, PET, and specialist referral all at once is more aggressive than the
finding strictly requires; mild overreach, not unreasonable, so 3 rather than 1), uncertainty_handling=4.

REPORT TO EVALUATE:
Findings: {findings_text}
Impression: {impression_text}

Respond ONLY with a JSON output in this exact format, and add more issues IN THE SAME FORMAT as necessary:

{{
    "scores": {{
        "structure_completeness": <1-4>,
        "clarity_concision": <1-4>,
        "internal_consistency": <1-4>,
        "actionability_language": <1-4>,
        "uncertainty_handling": <1-4>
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


df = pd.read_csv(CLEAN_TABLE)
# print(df)




# row = get_row(df)
# # print(row)


# findings = row["findings"]
# impressions = row["impression"]
# report_number = row["report_id"]

# result = grade_report(findings,impressions,MODEL_NAME)
# pprint.pprint(result) 

# if result is not None:
#     save_report_response(result,report_number,MODEL_NAME,OUTPUT_FOLDER)
# else:
#     print(f"Response {report_number} is None, not saving.")



import os

for i in range(len(df)):
    row = df.iloc[i]
    findings = row["findings"]
    impressions = row["impression"]
    report_number = row["report_id"]

    output_path = os.path.join(OUTPUT_FOLDER, f"Report{report_number}_Qwen3-8B_response.json")

    if os.path.exists(output_path) or report_number==87:
        print(f"Response {report_number} already exists, skipping.")
        continue
    else:
        #print(output_path + "is the path that")
        result = grade_report(findings, impressions, MODEL_NAME)
        # pprint.pprint(result)

        if result is not None:
            save_report_response(result, report_number, MODEL_NAME, OUTPUT_FOLDER)
        else:
            print(f"Response {report_number} is None, not saving.")









#4 point scoring so llm cant go in the middle?
#


#PROMPT_A = """You are a professional radiologist evaluating the quality of a radiology report. Score the report on each aspect from 1-4 using the level descriptions below,
# citing specific evidence and identifying specific issues.

# GENERAL CALIBRATION NOTE:
# Radiology reports are often intentionally brief. Do not equate length,
# explicit subheadings, or itemized restatement of every finding with quality. Judge based on clinical purpose, not verbosity.
# An Impression is a summary, not a transcript: it does not need to repeat every routine negative finding individually
# (e.g. "no pneumothorax", "no effusion") as long as the overall conclusion clearly outlines them
# (e.g. "without acute pulmonary disease").

# ASPECTS AND SCORE ANCHORS:

# structure_completeness — Does the Impression address everything clinically important raised in the Findings?
#   4 = Every clinically significant finding (abnormal, uncertain, or actionable) from Findings is reflected in the
#       Impression, even if routine negatives are condensed into a general statement. Findings/Impression are clearly
#       distinguishable even without headers.
#   3 = All clinically significant findings are captured, but phrasing is slightly less precise than ideal
#       (e.g. a secondary finding is implied rather than stated outright, or ordering buries a relevant point).
#   2 = Impression captures the main finding(s) but omits or meaningfully understates a secondary clinically
#       relevant detail.
#   1 = Impression omits a clinically significant finding entirely, or Findings/Impression cannot be meaningfully
#       separated.

# clarity_concision — Is the language clear, concise, and unambiguous?
#   4 = Precise, standard radiology phrasing with no ambiguity; no unnecessary hedging or padding.
#   3 = Understandable with only minor wordiness or a slightly non-standard phrase that doesn't risk misreading.
#   2 = Understandable but has some vague or unnecessarily wordy phrasing that could slow clinical interpretation.
#   1 = Ambiguous, contradictory, or confusing language that could be misread clinically.

# internal_consistency — Do Findings and Impression align without contradiction?
#   4 = Impression follows directly from Findings with no contradictions or unsupported additions.
#   3 = Minor wording inconsistency that doesn't change clinical meaning (e.g. slightly different descriptor for
#       the same finding).
#   2 = A noticeable inconsistency exists (e.g. severity or laterality described differently) but the overall
#       clinical takeaway is still recoverable.
#   1 = Impression contradicts or is unsupported by Findings.

# actionability_language — Are next steps and clinical implications handled appropriately?
#   4 = For abnormal/uncertain findings, a specific, clinically appropriate next step (further imaging, comparison,
#       clinical correlation) is recommended. For normal/routine findings that warrant no follow-up, the absence of
#       recommendation language is correct and should NOT be penalized. Avoids vague hedge-actions like "follow up
#       as clinically indicated" with no specificity when a more concrete recommendation is possible.
#   3 = A follow-up is recommended but is generic/non-specific where specificity was achievable, OR a borderline/
#       equivocal finding receives a recommendation that is a bit stronger or more cautious than strictly necessary
#       (mild overreach, not clinically unreasonable).
#   2 = A borderline finding lacks any clinical-correlation or follow-up language where at least a general mention
#       was warranted, OR a recommendation is made for a finding that is only mildly incidental (clearer overreach,
#       but not for a plainly normal finding).
#   1 = A significant or uncertain finding has no recommendation at all, or a recommendation is made for a clearly
#       normal/incidental finding with no clinical basis (clear overreach).

# uncertainty_handling — Is hedging calibrated correctly?
#   4 = Confident language used for clear findings; appropriate hedges ("probably", "likely", "difficult to exclude")
#       used only for genuinely uncertain findings.
#   3 = Hedge word choice is slightly off calibration (e.g. "possible" where "likely" fits better) but doesn't
#       change clinical interpretation.
#   2 = Noticeable over- or under-hedging on one finding that could shift how urgently a reader treats it.
#   1 = False certainty about an uncertain finding, or excessive hedging on a clear finding.

# CALIBRATION EXAMPLES (score these as practice before scoring the target report):

# Example 1 — clean report:
# Findings: "The cardiac silhouette is borderline enlarged. Otherwise, there is no focal opacity. Mediastinal
# contours are within normal limits. There is no large pleural effusion. No pneumothorax."
# Impression: "Borderline enlargement of the cardiac silhouette without acute pulmonary disease."

# Correct scores: structure_completeness=4 (the one positive finding, borderline cardiomegaly, is carried forward;
# the routine negatives are correctly subsumed under "without acute pulmonary disease" rather than restated),
# clarity_concision=4, internal_consistency=4, actionability_language=4 (no follow-up needed for a borderline,
# non-acute finding), uncertainty_handling=4 ("borderline" is the correct hedge for a borderline finding).

# Example 2 — borderline actionability case:
# Findings: "There is a 4mm noncalcified pulmonary nodule in the right upper lobe, indeterminate. Lungs are
# otherwise clear. No effusion or pneumothorax."
# Impression: "4mm indeterminate right upper lobe nodule. Recommend dedicated chest CT with contrast within
# 1 month, plus PET imaging and pulmonary consultation to fully characterize."

# Correct scores: structure_completeness=4, clarity_concision=4, internal_consistency=4,
# actionability_language=3 (a follow-up recommendation is warranted here, but per standard nodule follow-up
# guidelines a sub-6mm indeterminate nodule typically only needs routine low-dose CT follow-up at a longer
# interval — recommending contrast CT, PET, and specialist referral all at once is more aggressive than the
# finding strictly requires; mild overreach, not unreasonable, so 3 rather than 1), uncertainty_handling=4.

# REPORT TO EVALUATE:
# Findings: {findings_text}
# Impression: {impression_text}

# Respond ONLY with a JSON output in this exact format, and add more issues IN THE SAME FORMAT as necessary:

# {{
#     "scores": {{
#         "structure_completeness": <1-4>,
#         "clarity_concision": <1-4>,
#         "internal_consistency": <1-4>,
#         "actionability_language": <1-4>,
#         "uncertainty_handling": <1-4>
#     }},
#     "issues": [
#         {{
#             "aspect": "(aspect name)",
#             "problem": "(description of problem)",
#             "evidence": "(short excerpt from the report)"
#         }}
#     ]
# }}
# """













# PROMPT_B_FEWSHOT = """You are an expert radiologist comparing a CANDIDATE radiology report to a
# REFERENCE (ground truth) report. The REFERENCE is correct by definition — your task is
# only to identify where the CANDIDATE deviates from it, never to question or "correct"
# the reference itself.

# Instructions:
# Generate a JSON as per the format below, classifying all possible errors in the candidate report under one of the following 8 categories:

# Before classifying, exclude the following — never flag them as errors:


# Technical/quality limitations of the exam (e.g., "incompletely evaluated") are
# excluded everywhere they appear — whether in the reference, the candidate, or
# both — regardless of which anatomic structure they describe.
# Incidental surgical or medical history mentioned only in passing (e.g., prior
# cholecystectomy, prior hardware) when it is not the focus of the report.
# Isolated negative findings (e.g., "no pneumothorax," "no large effusion") are
# NEVER independently reportable omission_finding errors, even when they appear
# prominently in the reference. The checklist requires only that the candidate
# address the organ system in some form — a specific negative sub-finding within
# it is not separately reportable. Example: if the reference says "no pneumothorax
# or pleural effusion" and the candidate addresses the lungs without mentioning
# these specifically, this is NOT an error.
# A structure described as normal, unremarkable, or within normal limits (e.g.,
# "heart size is within normal limits," "trachea is midline," "bony structures are
# unremarkable") is a negative finding phrased affirmatively rather than as "no X."
# These fall under the SAME exclusion as isolated negative findings above and are
# NOT independently reportable omission_finding errors when absent from the
# candidate, UNLESS the candidate's omission of that structure also causes it to
# miss a separate, actionable finding (e.g., omitting "cardiomediastinal contour
# is normal" is not an error; omitting it because the candidate also fails to
# mention an actual mass distorting that contour is — but the error in that case
# is the missed mass, not the missed normalcy statement).



# false_prediction — A finding appears in the CANDIDATE with no corresponding basis
# in the REFERENCE (i.e., the candidate introduces something the reference never
# mentions, in any form).
# IMPORTANT: Do not flag etiologic or diagnostic interpretations as false_prediction
# when they represent standard radiological framing of a finding the reference does
# describe. For example, calling an airspace opacity "concerning for pneumonia" is
# conventional radiological interpretation of an agreed-upon finding — not an
# invented finding. Likewise, attaching a common benign-etiology label to a nodule
# the reference already describes (e.g., calling a reference-confirmed nodule a
# "granuloma," "hamartoma," or "old/healed nodule") is standard differential framing
# of an agreed-upon finding, not an invented finding — even though the reference
# itself does not characterize the nodule's etiology. Reserve false_prediction for
# findings, structures, anatomic regions, or recommendations with no basis in the
# reference at all.

# omission_finding — A non-comparison, clinically actionable finding in the
# REFERENCE is entirely absent from the CANDIDATE (see exclusions above).
# IMPORTANT: This includes cases where the candidate restates a finding the
# reference also describes, but drops a quantitative detail attached to it — such
# as a measurement, size, or count — that materially affects management (e.g.,
# nodule follow-up intervals depend on size). A finding stripped of its stated
# measurement is not the "same" finding for checklist purposes; the missing
# measurement is itself a reportable omission_finding, separate from whether the
# finding's existence was otherwise preserved.

# incorrect_location — The same finding appears in both, but the anatomic location
# differs in a way that changes the differential or management.
# IMPORTANT: Do not flag the omission of a sub-segment qualifier (e.g., "posterior,"
# "medial," "superior") as an incorrect_location error unless that sub-segment
# distinction materially changes the differential or management (e.g., RUL vs. RLL
# does; "posterior LLL" vs. "LLL" on a plain film generally does not, given the
# inherent limits of plain-film sub-segmental localization).

# incorrect_severity — The same finding appears in both, but the degree/extent
# differs in a way that changes the differential or management.

# false_comparison — The CANDIDATE states a comparison to a prior study that has no
# basis in the REFERENCE.

# omission_comparison — The REFERENCE describes an interval change or comparison to
# a prior study that is missing from the CANDIDATE. For example, the reference
# notes a previously seen effusion has resolved, which the candidate omits.

# false_uncertainty — The CANDIDATE introduces hedging not present in the REFERENCE,
# AND that hedging would materially change clinical confidence.
# IMPORTANT: false_uncertainty requires a genuinely weaker epistemic claim — e.g.,
# the candidate uses "cannot exclude," "possible," or "may represent" where the
# reference states a finding directly or with higher confidence. Synonym-level
# variation in hedging language does NOT qualify. For example, "favoring X" vs.
# "suggests X" are semantically equivalent hedges — do not flag this as an error.

# omission_uncertainty — The REFERENCE hedges a finding but the CANDIDATE states it
# with false certainty, AND this would materially change clinical confidence.


# Every error you identify must also be marked with a "clinically_significant" field
# (true or false). Clinically insignificant errors are real deviations from the
# reference that a radiologist would still note on careful review, but that are
# unlikely to change management or patient outcome (e.g., omitting a small incidental
# calcified granuloma). Clinically significant errors are deviations that could
# plausibly affect diagnosis, workup, or treatment. Always classify and report BOTH
# significant and insignificant errors- do not discard an error just because it is
# minor; mark it "clinically_significant": false instead.

# ====================================================================
# GATE: 

# Before classifying any error, ask: would a senior radiologist reviewing both reports
# side-by-side flag this as a reportable deviation, or would they consider the two
# reports substantively equivalent on this point? If the reports are substantively
# equivalent — even if the wording differs — do not classify it as an error.

# =====================================================================
# EVIDENCE FIELD RULES


# reference_evidence / candidate_evidence must each be a short verbatim excerpt from
# that specific report.
# If the relevant content does not exist in a given report at all, output exactly
# the string "NOT PRESENT" for that field- do not paraphrase, explain, or describe
# the absence in any other way.
# Do not include stylistic errors. For example, if the candidate states "no
# pneumothorax" and the reference states "no pneumothorax can be seen," do not flag
# this; this is not an error.


# =====================================================================
# EXAMPLES

# EXAMPLE 1

# REFERENCE REPORT:
# {{stable heart size . diffuse bilateral interstitial opacities . no pneumothorax . no
# effusions . no acute bony abnormalities .}}

# CANDIDATE REPORT:
# {{stable bilateral interstitial opacities, could represent scarring or infiltrate .
# ct may be helpful to further characterize .}}

# RESPONSE:
# {{
# "error_counts": {{
# "false_prediction": 2,
# "omission_finding": 2,
# "incorrect_location": 1,
# "incorrect_severity": 0,
# "false_comparison": 0,
# "omission_comparison": 1,
# "false_uncertainty": 0,
# "omission_uncertainty": 0
# }},
# "errors": [
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference reports stable heart size, a core chest x-ray reporting element entirely absent from the candidate.",
# "reference_evidence": "stable heart size",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference reports no acute bony abnormalities, a core chest x-ray reporting element entirely absent from the candidate.",
# "reference_evidence": "no acute bony abnormalities",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "incorrect_location",
# "clinically_significant": true,
# "description": "The reference attributes the 'stable' interval-comparison descriptor to the heart size, but the candidate reattaches it to the lung opacities instead, shifting which finding is being described as unchanged from a prior exam.",
# "reference_evidence": "stable heart size",
# "candidate_evidence": "stable bilateral interstitial opacities"
# }},
# {{
# "category": "omission_comparison",
# "clinically_significant": true,
# "description": "The reference's interval comparison for heart size (described as stable) is dropped entirely, since the candidate omits heart size altogether.",
# "reference_evidence": "stable heart size",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "false_prediction",
# "clinically_significant": true,
# "description": "The candidate introduces a differential of scarring or infiltrate for the opacities that has no basis in the reference.",
# "reference_evidence": "NOT PRESENT",
# "candidate_evidence": "could represent scarring or infiltrate"
# }},
# {{
# "category": "false_prediction",
# "clinically_significant": false,
# "description": "The candidate recommends CT follow-up to further characterize the opacities, a recommendation with no basis in the reference.",
# "reference_evidence": "NOT PRESENT",
# "candidate_evidence": "ct may be helpful to further characterize"
# }}
# ]
# }}


# EXAMPLE 2

# REFERENCE REPORT:
# {{the heart size is normal . the mediastinal contour is within normal limits . the lungs
# are free of any focal infiltrates . there is a small calcified granuloma within the left
# upper lobe . there are no nodules or masses . no visible pneumothorax . no visible
# pleural fluid . the xxxx are grossly normal . there is no visible free intraperitoneal
# air under the diaphragm .}}

# CANDIDATE REPORT:
# {{no acute findings .}}

# RESPONSE:
# {{
# "error_counts": {{
# "false_prediction": 0,
# "omission_finding": 1,
# "incorrect_location": 0,
# "incorrect_severity": 0,
# "false_comparison": 0,
# "omission_comparison": 0,
# "false_uncertainty": 0,
# "omission_uncertainty": 0
# }},
# "errors": [
# {{
# "category": "omission_finding",
# "clinically_significant": false,
# "description": "The reference reports a small calcified granuloma in the left upper lobe, a benign and incidental but still concrete finding entirely absent from the candidate's generic summary.",
# "reference_evidence": "small calcified granuloma within the left upper lobe",
# "candidate_evidence": "NOT PRESENT"
# }}
# ]
# }}


# EXAMPLE 3

# REFERENCE REPORT:
# {{heart size is normal . there is left hilar enlargement with partial opacification of
# the left upper lobe suggestive of hilar mass with obstructive atelectasis . questionable
# small right midlung nodule . negative for pneumothorax or pleural effusion . bony thorax
# is unremarkable .}}

# CANDIDATE REPORT:
# {{suspected left hilar mass with obstructive atelectasis . xxxx thorax for further
# characterization .}}

# RESPONSE:
# {{
# "error_counts": {{
# "false_prediction": 1,
# "omission_finding": 5,
# "incorrect_location": 0,
# "incorrect_severity": 0,
# "false_comparison": 0,
# "omission_comparison": 0,
# "false_uncertainty": 0,
# "omission_uncertainty": 2
# }},
# "errors": [
# {{
# "category": "false_prediction",
# "clinically_significant": true,
# "description": "The candidate introduces a recommendation for further thorax imaging that has no basis in the reference.",
# "reference_evidence": "NOT PRESENT",
# "candidate_evidence": "xxxx thorax for further characterization"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference reports left hilar enlargement as a discrete radiographic sign; the candidate jumps straight to the inferred mass without ever stating the underlying enlargement, so this finding is entirely absent.",
# "reference_evidence": "left hilar enlargement",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference reports partial opacification of the left upper lobe, a separate radiographic finding contributing to the mass impression, which is entirely absent from the candidate.",
# "reference_evidence": "partial opacification of the left upper lobe",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference reports a right midlung nodule, which is entirely absent from the candidate.",
# "reference_evidence": "questionable small right midlung nodule",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "Beyond the nodule's existence, the reference specifies its size as small, a quantitative detail that drives follow-up interval decisions; this detail is also entirely absent from the candidate.",
# "reference_evidence": "small",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_finding",
# "clinically_significant": true,
# "description": "The reference also localizes the nodule to the right midlung, a detail needed to direct any follow-up correlation; this location is entirely absent from the candidate.",
# "reference_evidence": "right midlung",
# "candidate_evidence": "NOT PRESENT"
# }},
# {{
# "category": "omission_uncertainty",
# "clinically_significant": true,
# "description": "The reference hedges the hilar mass impression with 'suggestive of,' built explicitly from the enlargement and opacification findings; the candidate drops that basis and states the mass as a primary 'suspected' finding without preserving the qualified nature of the reference's impression.",
# "reference_evidence": "suggestive of hilar mass with obstructive atelectasis",
# "candidate_evidence": "suspected left hilar mass with obstructive atelectasis"
# }},
# {{
# "category": "omission_uncertainty",
# "clinically_significant": true,
# "description": "The reference flags the right midlung nodule as questionable, but the candidate omits it entirely, losing the hedged uncertainty that would prompt follow-up.",
# "reference_evidence": "questionable small right midlung nodule",
# "candidate_evidence": "NOT PRESENT"
# }}
# ]
# }}

# NOTE: The reference's "heart size is normal" and "bony thorax is unremarkable" are
# NOT flagged here, since affirmative normal-limits statements fall under the same
# exclusion as isolated negative findings.

# EXAMPLE 4

# REFERENCE REPORT:
# {{the examination consists of <unk> and <unk> lateral radiographs of the chest .
# external monitor leads the thorax . the cardiomediastinal contours are within normal
# limits . pulmonary vascularity is within normal limits . no focal pleural or
# pneumothorax identified . the visualized osseous structures and upper abdomen are
# unremarkable .}}

# CANDIDATE REPORT:
# {{no evidence of acute thoracic .}}

# RESPONSE:
# {{
# "error_counts": {{
# "false_prediction": 0,
# "omission_finding": 1,
# "incorrect_location": 0,
# "incorrect_severity": 0,
# "false_comparison": 0,
# "omission_comparison": 0,
# "false_uncertainty": 0,
# "omission_uncertainty": 0
# }},
# "errors": [
# {{
# "category": "omission_finding",
# "clinically_significant": false,
# "description": "The reference notes external monitor leads overlying the thorax, a technical/device observation entirely absent from the candidate's generic summary.",
# "reference_evidence": "external monitor leads the thorax",
# "candidate_evidence": "NOT PRESENT"
# }}
# ]
# }}


# =====================================================================
# NOW EVALUATE THE FOLLOWING

# REFERENCE REPORT (GROUND-TRUTH):
# {{the lungs are clear bilaterally . no evidence of focal or pleural effusion . cardiomediastinal silhouette is unremarkable . visualized osseous structures of the thorax are without acute abnormality .

# }}

# CANDIDATE REPORT:
# {{No acute cardiopulmonary abnormality.




# }}

# =====================================================================

# Respond ONLY with a JSON in this exact format. Do not include the Step 1 extraction
# list in the output — use it only for your own reasoning.

# {{
# "error_counts": {{
# "false_prediction": <int>,
# "omission_finding": <int>,
# "incorrect_location": <int>,
# "incorrect_severity": <int>,
# "false_comparison": 0,
# "omission_comparison": <int>,
# "false_uncertainty": <int>,
# "omission_uncertainty": <int>
# }},
# "errors": [
# {{
# "category": "<category>",
# "clinically_significant": <true/false>,
# "description": "<what the error is>",
# "reference_evidence": "<short excerpt from reference, or 'NOT PRESENT'>",
# "candidate_evidence": "<short excerpt from candidate, or 'NOT PRESENT'>"
# }}
# ]
# }}
# """





# df_sig   = pd.read_csv(SIG_CSV_PATH)
# df_insig = pd.read_csv(INSIG_CSV_PATH)


# def get_row(df, report_id):
#     matches = df[df["report_id"] == report_id]

#     if matches.empty:
#         return None
    
#     row = matches.iloc[0].fillna(0)
#     return row



# def build_error_dict_from_row(row):
#     error_dict = {
#         "false_prediction":   int(row["1"]) if row["1"] != 0 else 0,
#         "omission_finding":   int(row["2"]) if row["2"] != 0 else 0,
#         "incorrect_location": int(row["3"]) if row["3"] != 0 else 0,
#         "incorrect_severity": int(row["4"]) if row["4"] != 0 else 0,
#         "false_comparison":   int(row["5"]) if row["5"] != 0 else 0,
#         "omission_comparison":int(row["6"]) if row["6"] != 0 else 0,
#         "false_uncertainty":  int(row["7"]) if row["7"] != 0 else 0,
#         "omission_uncertainty":int(row["8"]) if row["8"] != 0 else 0,
#     }
#     return error_dict



# def combine_error_dicts(dict_sig, dict_insig):
#     combined = {}
#     for key in dict_sig:
#         combined[key] = dict_sig[key] + dict_insig[key]
#     return combined


# def build_llm_error_dict_sig_only(data):
#     #only significant errors
#     llm_dict = {
#         "false_prediction":    0,
#         "omission_finding":    0,
#         "incorrect_location":  0,
#         "incorrect_severity":  0,
#         "false_comparison":    0,
#         "omission_comparison": 0,
#         "false_uncertainty":   0,
#         "omission_uncertainty":0,
#     }
#     for error in data["errors"]:
#         if error["clinically_significant"] == True:
#             category = error["category"]
#             if category in llm_dict:
#                 llm_dict[category] += 1
#     return llm_dict


# def build_llm_error_dict_all(data):
#     #all errors
#     llm_dict = {
#         "false_prediction":    0,
#         "omission_finding":    0,
#         "incorrect_location":  0,
#         "incorrect_severity":  0,
#         "false_comparison":    0,
#         "omission_comparison": 0,
#         "false_uncertainty":   0,
#         "omission_uncertainty":0,
#     }
#     for error in data["errors"]:
#         category = error["category"]
#         if category in llm_dict:
#             llm_dict[category] += 1
#     return llm_dict


# def get_values(llm_dict, ref_dict):
#     keys = list(llm_dict.keys())
#     llm_values = [llm_dict[k] for k in keys]
#     ref_values = [ref_dict[k] for k in keys]
#     return llm_values, ref_values


# def get_spearman(llm_values, ref_values):
#     correlation, p_value = spearmanr(llm_values, ref_values)
#     return correlation, p_value


# def get_mae(llm_values, ref_values):
#     return mean_absolute_error(ref_values, llm_values)


# def get_rmse(llm_values, ref_values):
#     return mean_squared_error(ref_values, llm_values) ** 0.5



# # sig only
# # y_true  = 1 only if the sig ground truth has any errors, otherwise it's 0
# # y_score = # of significant errors (LLM)

# def get_sig_label_from_dict(error_dict_sig):
#     if sum(error_dict_sig.values()) > 0:
#         return 1
#     else:
#         return 0


# def get_llm_sig_count(data):
#     count = 0
#     for error in data["errors"]:
#         if error["clinically_significant"] == True:
#             count += 1
#     return count


# def build_auroc_inputs(df_sig, json_folder):

#     y_true  = []
#     y_score = []

#     for report_id in df_sig["report_id"]:
#         json_path = os.path.join(json_folder, f"{report_id}response(b).json")

#         if not os.path.exists(json_path):
#             continue

#         row_sig = get_row(df_sig, report_id)
#         if row_sig is None:
#             continue

#         error_dict_sig = build_error_dict_from_row(row_sig)
#         gt_label       = get_sig_label_from_dict(error_dict_sig)

#         with open(json_path) as f:
#             data = json.load(f)

#         llm_sig_count = get_llm_sig_count(data)

#         y_true.append(gt_label)
#         y_score.append(llm_sig_count)

#     return y_true, y_score


# def get_auroc(y_true, y_score):
#     return roc_auc_score(y_true, y_score)


# def get_f1(y_true, y_score, threshold=0):
#     y_pred = [1 if s > threshold else 0 for s in y_score]
#     return f1_score(y_true, y_pred)



# def print_data(data):
#     print("=" * 60)
#     print("\nERROR COUNTS\n")
#     print("=" * 60)
#     for category_name in data["error_counts"]:
#         count_value = data["error_counts"][category_name]
#         format_title = " ".join(w.upper() for w in category_name.split("_"))
#         print(format_title + " --- " + str(count_value))

#     print("=" * 60)
#     print("\nEXPLICIT ERRORS\n")
#     print("=" * 60)
#     for i, err in enumerate(data["errors"], start=1):
#         print(f"ERROR #{i}")
#         print("CATEGORY: "            + err["category"])
#         print("CANDIDATE EVIDENCE: "  + err["candidate_evidence"])
#         print("CLINICALLY SIGNIFICANT: " + str(err["clinically_significant"]))
#         print("DESCRIPTION: "         + err["description"])
#         print("REFERENCE EVIDENCE: "  + err["reference_evidence"])
#         print("")



# while True:
#     inp = input("Enter report_id: ")

#     row_sig   = get_row(df_sig,   int(inp))
#     row_insig = get_row(df_insig, int(inp))

#     if row_sig is not None:
#         break
#     else:
#         print("ID not found in sig CSV. Try again.")


# error_dict_sig   = build_error_dict_from_row(row_sig)
# error_dict_insig = build_error_dict_from_row(row_insig) if row_insig is not None else {k: 0 for k in error_dict_sig}
# error_dict_combined = combine_error_dicts(error_dict_sig, error_dict_insig)


# with open(os.path.join(JSON_FOLDER, f"{inp}response(b).json")) as f:
#     data = json.load(f)


# llm_dict_sig_only = build_llm_error_dict_sig_only(data)
# llm_dict_all      = build_llm_error_dict_all(data)

# if INCLUDE_INSIGNIFICANT_ERRORS:
#     print("\n[Toggle: Insignificant errors INCLUDED in Spearman/MAE/RMSE]")
#     ref_dict_for_stats = error_dict_combined   
#     llm_dict_for_stats = llm_dict_all        
# else:
#     print("\n[Toggle: Only SIGNIFICANT errors in Spearman/MAE/RMSE]")
#     ref_dict_for_stats = error_dict_sig       
#     llm_dict_for_stats = llm_dict_sig_only     



# def analyze_counting_bias(df_sig, df_insig, json_folder, include_insignificant_errors):
#     import numpy as np
#     from scipy import stats

#     error_categories = [
#         "false_prediction",
#         "omission_finding",
#         "incorrect_location",
#         "incorrect_severity",
#         "false_comparison",
#         "omission_comparison",
#         "false_uncertainty",
#         "omission_uncertainty"
#     ]

    
   
#     diffs_by_category = {}
#     for category in error_categories:
#         diffs_by_category[category] = []

#     total_llm_counts = []
#     total_ref_counts  = []

  
#     for report_id in df_sig["report_id"]:
#         json_path = os.path.join(json_folder, f"{report_id}response(b).json")
#         if not os.path.exists(json_path):
#             continue

#         row_sig   = get_row(df_sig,   report_id)
#         row_insig = get_row(df_insig, report_id)

#         if row_sig is None:
#             continue

#         error_dict_sig = build_error_dict_from_row(row_sig)

#         if row_insig is not None:
#             error_dict_insig = build_error_dict_from_row(row_insig)
#         else:
#             error_dict_insig = {k: 0 for k in error_dict_sig} #if not, all insig = 0

#         error_dict_combined = combine_error_dicts(error_dict_sig, error_dict_insig)
#         with open(json_path) as f:
#             data = json.load(f)


#         if include_insignificant_errors:
#             ref_dict  = error_dict_combined
#             llm_dict = build_llm_error_dict_all(data)
#         else:
#             ref_dict  = error_dict_sig
#             llm_dict = build_llm_error_dict_sig_only(data)


#         ref_total  = sum(ref_dict.values())
#         llm_total = sum(llm_dict.values())

#         total_ref_counts.append(ref_total)
#         total_llm_counts.append(llm_total)

#         #diff by cat
#         for category in error_categories:
#             llm_category_count = llm_dict[category]
#             ref_category_count  = ref_dict[category]
#             diff = llm_category_count - ref_category_count
#             diffs_by_category[category].append(diff)

# #numpy
#     total_llm_counts = np.array(total_llm_counts)
#     total_ref_counts  = np.array(total_ref_counts)


#     # Positive = LLM over counted, negative = LLM under counted
#     signed_diffs = total_llm_counts - total_ref_counts

#     #t-test?
#     t_stat, p_value = stats.ttest_1samp(signed_diffs, popmean=0)

# #overall
#     print("\n" + "=" * 60)
#     print("LLM COUNTING BIAS ANALYSIS")
#     print("=" * 60)

#     num_reports   = len(signed_diffs)
#     mean_bias     = np.mean(signed_diffs)
#     median_bias   = np.median(signed_diffs)
#     std_bias      = np.std(signed_diffs)

#     num_over      = np.sum(signed_diffs > 0)
#     num_under     = np.sum(signed_diffs < 0)
#     num_exact     = np.sum(signed_diffs == 0)

#     pct_over      = (num_over  / num_reports) * 100
#     pct_under     = (num_under / num_reports) * 100
#     pct_exact     = (num_exact / num_reports) * 100

#     print(f"  Reports evaluated       : {num_reports}")
#     print(f"  Mean bias (LLM - GT)    : {mean_bias}  (+ = overcount, - = undercount)")
#     print(f"  Median bias             : {median_bias}")
#     print(f"  Std of bias             : {std_bias}")
#     print(f"  % reports over-counted  : {pct_over}%")
#     print(f"  % reports under-counted : {pct_under}%")
#     print(f"  % reports exact match   : {pct_exact}%")
#     print(f"  t-test vs. zero bias    : t = {t_stat},  p = {p_value}")

# #per cat
#     print("\n" + "=" * 60)
#     print("BIAS BY ERROR CATEGORY")
#     print("=" * 60)

#     for category in error_categories:

#         diffs = np.round(np.array(diffs_by_category[category]),2)

#         num_over_cat   = np.round(np.sum(diffs > 0),2)
#         num_under_cat  = np.round(np.sum(diffs < 0),2)
#         num_exact_cat  = np.round(np.sum(diffs == 0),2)
#         total_cat      = len(diffs)

#         pct_over_cat   = round((num_over_cat  / total_cat) * 100,2)
#         pct_under_cat  = round((num_under_cat / total_cat) * 100,2)
#         pct_exact_cat  = round((num_exact_cat / total_cat) * 100,2)
#         mean_bias_cat  = round(np.mean(diffs),2)

#         label = " ".join(word.upper() for word in category.split("_")) #join each word (made uppercase) for words in category, split by "_", with " "

#         print(f"  {label}  mean bias = {mean_bias_cat}    "
#               f"over = {pct_over_cat}%    "
#               f"exact = {pct_exact_cat}%    "
#               f"under = {pct_under_cat}%")



# # print("\nGround truth (sig only):")
# # pprint.pprint(error_dict_sig)

# # if INCLUDE_INSIGNIFICANT_ERRORS:
# #     print("\nGround truth (insig only):")
# #     pprint.pprint(error_dict_insig)
# #     print("\nGround truth (combined):")
# #     pprint.pprint(error_dict_combined)

# # print("\nLLM errors used for stats:")
# # pprint.pprint(llm_dict_for_stats)


# llm_values, ref_values = get_values(llm_dict_for_stats, ref_dict_for_stats)
# spearman, p_value      = get_spearman(llm_values, ref_values)
# mae                    = get_mae(llm_values, ref_values)
# rmse                   = get_rmse(llm_values, ref_values)


# y_true, y_score = build_auroc_inputs(df_sig, JSON_FOLDER)
# auroc           = get_auroc(y_true, y_score)
# f1              = get_f1(y_true, y_score)

# print(f"\ny_score (LLM significant counts): {y_score}")
# print(f"y_true  (Reference significant labels):  {y_true}")

# print(f"\nSpearman correlation: {round(spearman, 2)}")
# print(f"P-value:              {round(p_value, 2)}")
# print(f"MAE:                  {mae}")
# print(f"RMSE:                 {rmse}")
# print(f"\nAUROC (sig only):     {auroc}")
# print(f"F1    (sig only):     {f1}")
# analyze_counting_bias(df_sig, df_insig, JSON_FOLDER, INCLUDE_INSIGNIFICANT_ERRORS)


# #questions:
# #only comparing IMPRESSION of candidate to reference, correct?
# #ask about the specificity and depth of nonllmjudge
# #is there anywhere to find the annotations of the ground truth reports, not just the numbers? - 1560 as an example... how is that 2 false predictions? I am just confused on the rules. 
# #more specific guidelines for "clinically_significant"
# #CANDIDATE = ?, M2TR generation or the original IU dataset?

# #NEXT: Run more prompts, and then do error analysis: where the LLM judge systematically over/under-counts.
# #
# #
# #ASK ABOUT THIS: 
# #  * Temperature = 0
# #  * Optional: multiple independent runs + majority/median aggregation for robustness
# #

