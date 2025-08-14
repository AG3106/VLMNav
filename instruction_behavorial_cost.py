import requests
import json
import re
import sys
import ast
import math
import numpy as np
from typing import Any, Dict, List
from key import api_key as API_KEY

# API_KEY = "api_key"  # <-- replace with your API key
MODEL_NAME = "gemini-2.0-flash"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TIMEOUT = 30


def call_gemini_api(prompt_text: str) -> str:

    url = f"{BASE_URL}/models/{MODEL_NAME}:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt_text}
                ]
            }
        ]
    }

    resp = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
    if resp.status_code != 200:
        print(f"[ERROR] Gemini API request failed: {resp.status_code} {resp.reason}", file=sys.stderr)
        print("Response body:", resp.text, file=sys.stderr)
        resp.raise_for_status()

    resp_json = resp.json()
    try:
        cand = resp_json.get("candidates", [])[0]
        content = cand.get("content")
        if isinstance(content, dict):
            parts = content.get("parts")
            if isinstance(parts, list) and len(parts) > 0:
                return "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in parts])
            if "text" in content:
                return content["text"]
            return json.dumps(content)
        else:
            return str(content)
    except Exception:
        return json.dumps(resp_json)


def extract_json_from_text(raw_text: str) -> str:
    raw = raw_text.strip()

    m = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m = re.search(r"({[\s\S]*})", raw)
    if m:
        return m.group(1).strip()

    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m = re.search(r"(\[[\s\S]*\])", raw)
    if m:
        return m.group(1).strip()

    try:
        json.loads(raw)
        return raw
    except Exception:
        pass

    print("=== Raw model output (could not find JSON substring) ===", file=sys.stderr)
    print(raw_text, file=sys.stderr)
    print("=======================================================", file=sys.stderr)
    raise ValueError("Could not locate JSON or array-like substring in model output.")


def parse_json_or_literal(jsonish: str) -> Any:

    try:
        return json.loads(jsonish)
    except Exception:
        try:
            return ast.literal_eval(jsonish)
        except Exception:
            raise ValueError("Failed to parse JSON-ish string with json.loads and ast.literal_eval.")


def get_instruction_breakdown(language_instruction: str) -> Dict[str, Any]:
    prompt = (
        f'"{language_instruction}"\n\n'
        "List the landmarks (e.g., a building), navigation actions (e.g., go forward), "
        "general behavioral actions (e.g., stay on, avoid), and behavioral targets (e.g., pavement) "
        "found in the quoted sentence. Return exactly one JSON object (or a JSON object wrapped in triple-backticks) "
        "with these four keys: \"landmarks\", \"navigation_actions\", \"behavioral_actions\", \"behavioral_targets\". "
        "Each key should map to a JSON array. Do not include any explanatory text."
        "The arrays for \"behavioral_actions\" and \"behavioral_targets\" must be of equal length, with each action corresponding by index to its target."
    )

    raw = call_gemini_api(prompt)
    json_sub = extract_json_from_text(raw)
    parsed = parse_json_or_literal(json_sub)

    if not isinstance(parsed, dict):
        raise ValueError("Instruction breakdown did not parse to a JSON object/dict.")
    return parsed


def extract_lists_from_dict(dictionary: Dict[str, Any]) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in dictionary.items():
        if isinstance(v, list):
            out[k] = np.array(v)
    return out


def get_ith_key_list(dictionary: Dict[str, Any], key_idx: int) -> np.ndarray:
    keys = list(dictionary.keys())
    if 1 <= key_idx <= len(keys):
        key = keys[key_idx - 1]
        val = dictionary[key]
        if isinstance(val, list):
            return np.array(val)
    return None


def parse_similarity_response(raw_text: str, expected_rows: int, expected_cols: int, debug: bool = False) -> np.ndarray:
    txt = raw_text.strip()
    if txt.startswith("```") and txt.endswith("```"):
        parts = txt.split("\n")
        if len(parts) >= 3:
            txt = "\n".join(parts[1:-1]).strip()
        else:
            txt = txt.strip("` \n")

    try:
        candidate = extract_json_from_text(txt)
        parsed = parse_json_or_literal(candidate)
        if isinstance(parsed, list):
            arr = np.array(parsed, dtype=float)
            if arr.size == expected_rows * expected_cols:
                try:
                    arr = arr.reshape((expected_rows, expected_cols))
                    return arr
                except Exception:
                    pass
            if arr.shape == (expected_rows, expected_cols):
                return arr
    except Exception:
        if debug:
            print("parse_similarity_response: JSON/literal parse failed or not matching shape", file=sys.stderr)

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    numeric_rows = []
    for ln in lines:
        cleaned = re.sub(r"[^\d\.\-\+eE,\[\]\s]", " ", ln)
        tokens = re.split(r"[,\s]+", cleaned.strip())
        nums = []
        for t in tokens:
            if t in ("", "[", "]"):
                continue
            try:
                nums.append(float(t))
            except Exception:
                nums = []
                break
        if nums:
            numeric_rows.append(nums)

    if numeric_rows:
        if len(numeric_rows) == expected_rows and all(len(r) == expected_cols for r in numeric_rows):
            return np.array(numeric_rows, dtype=float)
        if len(numeric_rows) == 1 and len(numeric_rows[0]) == expected_rows * expected_cols:
            return np.array(numeric_rows[0], dtype=float).reshape((expected_rows, expected_cols))

    all_nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", txt)
    if len(all_nums) == expected_rows * expected_cols:
        return np.array([float(x) for x in all_nums], dtype=float).reshape((expected_rows, expected_cols))

    if debug:
        print("=== similarity parse failed. Raw response: ===", file=sys.stderr)
        print(raw_text, file=sys.stderr)
        print("============================================", file=sys.stderr)
    raise ValueError("Could not parse similarity matrix from model output. Inspect raw output.")


def get_similarity_scores(input_actions: List[str], reference_list: List[str], debug: bool = False) -> np.ndarray:
    r = reference_list
    ia = input_actions
    rows = len(ia)
    cols = len(r)

    prompt = (
        f"I have a reference list of behavioral actions: {r}.\n"
        f"For the following input actions: {list(ia)}, output EXACTLY a valid JSON array of size ({rows} x {cols}) "
        "(double-quoted JSON arrays) with similarity scores between 0 and 1. reflecting human-like behavior\n"
        "Constraints:\n"
        "- Each row must sum to 1 (within small floating tolerance).\n"
        "- No two numbers in the same row should be identical.\n"
        "- Output only the JSON array, e.g., [[0.7,0.2,0.1,0.0],[...],...]\n"
        "Do not include explanation or markdown fences."
    )

    raw = call_gemini_api(prompt)
    mat = parse_similarity_response(raw, expected_rows=rows, expected_cols=cols, debug=debug)

    for i in range(mat.shape[0]):
        s = mat[i].sum()
        if not math.isclose(s, 1.0, rel_tol=1e-3, abs_tol=1e-9) and s != 0:
            mat[i] = mat[i] / s

    for i in range(mat.shape[0]):
        rounded = [round(float(x), 9) for x in mat[i]]
        if len(set(rounded)) != len(rounded):
            jitter = np.linspace(0, 1e-9, mat.shape[1])
            mat[i] = mat[i] + jitter
            mat[i] = mat[i] / mat[i].sum()

    return mat


def calculate_input_action_costs(similarity_scores: np.ndarray, reference_costs: List[float]) -> List[float]:
    indices = np.argmax(similarity_scores, axis=1)
    return [reference_costs[int(i)] for i in indices]


# ---- Main -----------------------------------------------------------------
def main():
    language_instruction = (
        "Go forward until you see a stop sign, then turn left and go straight until you see a white building, "
        "stay on the pavements, stop for red traffic lights, stay away from grass"
    )

    reference_list = ['Stay on', 'Avoid', 'Yield', 'Stop']
    reference_costs = [0.0, 0.5, 0.7, 1.0]

    print("[INFO] Requesting instruction breakdown from Gemini...")
    breakdown = get_instruction_breakdown(language_instruction)
    print("[DEBUG] Raw parsed breakdown:", breakdown)

    arrays = extract_lists_from_dict(breakdown)
    print("Landmarks List:", arrays.get("landmarks"))
    print("Navigation Actions List:", arrays.get("navigation_actions"))
    print("Behavioral Actions List:", arrays.get("behavioral_actions"))
    print("Behavioral Targets List:", arrays.get("behavioral_targets"))

    behavioral_action_arr = arrays.get("behavioral_actions")
    if behavioral_action_arr is None:
        raise ValueError("No behavioral_actions found in breakdown.")
    behavioral_action_list = behavioral_action_arr.tolist()

    print("[INFO] Requesting similarity scores from Gemini...")
    similarity_scores = get_similarity_scores(behavioral_action_list, reference_list, debug=True)
    print("[DEBUG] Similarity matrix:\n", similarity_scores)

    costs = calculate_input_action_costs(similarity_scores, reference_costs)
    print("Input Action Costs:", costs)


if __name__ == "__main__":
    main()
