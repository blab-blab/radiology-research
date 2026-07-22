import json
from pathlib import Path

# Set your folder path here
FOLDER_PATH = r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\GLM-5.2"


def process_file(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return f"SKIPPED (invalid JSON): {path.name} — {e}"

    scores = data.get("scores")
    if not isinstance(scores, dict):
        return f"SKIPPED (no 'scores' dict): {path.name}"

    if "overall" in scores:
        return f"SKIPPED (already has 'overall'): {path.name}"

    numeric_scores = [v for v in scores.values() if isinstance(v, (int, float))]
    if not numeric_scores:
        return f"SKIPPED (no numeric scores found): {path.name}"

    avg = round(sum(numeric_scores) / len(numeric_scores))
    scores["overall"] = avg

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return f"UPDATED: {path.name} — overall = {avg}"


def main():
    folder = Path(FOLDER_PATH)
    if not folder.is_dir():
        print(f"Error: {folder} is not a valid directory")
        return

    json_files = sorted(folder.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {folder}")
        return

    for path in json_files:
        print(process_file(path))


if __name__ == "__main__":
    main()