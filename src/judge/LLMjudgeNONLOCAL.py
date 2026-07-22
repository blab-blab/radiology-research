from zai import ZaiClient
import pandas as pd
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score
import pprint as pprint
from scipy.stats import spearmanr
import os
import concurrent.futures

INCLUDE_INSIGNIFICANT_ERRORS = True

# client = ZaiClient(api_key="sk-0e3c1d8f-4b7e-4a2c-a9f5-6d8e3c1d8f4a")
client = ZaiClient(api_key=os.environ["ZAI_API_KEY"])

MODEL_NAME = "glm-5.2"
SIG_CSV_PATH   = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval_clinically_significant_errors.csv"
INSIG_CSV_PATH = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\RadEval-clinically_insignificant_errors.csv"
JSON_FOLDER    = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\jsonsRevised2"
CLEAN_TABLE = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv"
OUTPUT_FOLDER = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\GLM-5.2"

# Same guardrail timeout you used for the Qwen/ollama run. The Zai SDK doesn't expose
# a simple per-request timeout the way `requests` does, so we run the call in a worker
# thread and bail out if it doesn't come back in time. Note: unlike closing a requests
# session, this does NOT cancel the in-flight HTTP call server-side -- it just stops
# waiting on it and lets your script move on to the next report.
REQUEST_TIMEOUT = 60


def build_user_prompt(findings_text, impression_text):
    return f"""
    REPORT TO EVALUATE:

    Findings: {findings_text}

    Impression: {impression_text}
    """


def _call_zai(findings_text, impression_text):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": build_user_prompt(findings_text, impression_text),
            },
        ],
        thinking={"type": "disabled"},   # or enabled if desired
        temperature=0,
        max_tokens=1024,
    )
    usage = response.usage
    cached = getattr(usage.prompt_tokens_details, 'cached_tokens', 0) if hasattr(usage, 'prompt_tokens_details') else 0
    print(f"Total: {usage.total_tokens}, Cached: {cached}")
    return response.choices[0].message.content


def grade_report(findings_text, impression_text, timeout=REQUEST_TIMEOUT):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_call_zai, findings_text, impression_text)
        try:
            raw = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            print(f"Timed out after {timeout}s, skipping.")
            return None
        except Exception as e:
            print(f"Request error: {e}")
            return None

    print(raw)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print("Decode error, trying again!")
        cleaned = raw.strip().strip("```json").strip("```").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            print("Still couldn't parse, skipping.")
            return None


def get_row(df):
    inp = 999999999
    while int(inp) > len(df):
        inp = input("Report ID to be scored: ")

    for i in range(len(df)):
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


SYSTEM_PROMPT = """You are a professional radiologist evaluating the quality of a radiology report. Score the report on each aspect from 1-4 using the level descriptions below,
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

for i in range(len(df)):
    row = df.iloc[i]
    findings = row["findings"]
    impressions = row["impression"]
    report_number = row["report_id"]

    output_path = os.path.join(OUTPUT_FOLDER, f"Report{report_number}_{MODEL_NAME.replace(':', '-')}_response.json")

    if os.path.exists(output_path):
        print(f"Response {report_number} already exists, skipping.")
        continue

    result = grade_report(findings, impressions)

    if result is not None:
        save_report_response(result, report_number, MODEL_NAME, OUTPUT_FOLDER)
    else:
        print(f"Response {report_number} is None, not saving.")