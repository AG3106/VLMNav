import requests
import json
import re
import base64
import sys
import numpy as np
from typing import Dict, Any
from key import api_key as API_KEY
# Replace with your API key
# API_KEY = "api_key"

MODEL_ID = "gemini-2.5-flash"  # Vision-capable Gemini model
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def call_gemini_with_image(image_b64: str, prompt_text: str, api_key: str = API_KEY, model: str = MODEL_ID) -> Dict[str, Any]:

    url = f"{BASE_URL}/models/{model}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}

    body = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_b64
                        }
                    },
                    {
                        "text": prompt_text
                    }
                ]
            }
        ]
    }

    resp = requests.post(url, headers=headers, json=body, timeout=60)
    if resp.status_code != 200:
        print(f"Request failed: {resp.status_code} {resp.reason}", file=sys.stderr)
        print("Response body:", file=sys.stderr)
        print(resp.text, file=sys.stderr)
        resp.raise_for_status()
    return resp.json()

def extract_text_from_candidate(response_json: Dict[str, Any]) -> str:
    candidates = response_json.get("candidates")
    if not candidates:
        raise ValueError("No 'candidates' in response JSON")

    candidate = candidates[0]
    content = candidate.get("content", {})

    if isinstance(content, dict):
        parts = content.get("parts", [])
        texts = []
        for part in parts:
            if isinstance(part, dict) and "text" in part:
                texts.append(part["text"])
        return "".join(texts)
    return str(content)

def extract_json_string(raw_text: str) -> str:
    fence_re = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", raw_text, re.IGNORECASE)
    if fence_re:
        return fence_re.group(1).strip()

    brace_re = re.search(r"(\{[\s\S]*\})", raw_text)
    if brace_re:
        return brace_re.group(1).strip()

    array_re = re.search(r"(\[[\s\S]*\])", raw_text)
    if array_re:
        return array_re.group(1).strip()

    raise ValueError("No JSON found in output.")

def parse_json(json_str: str) -> Dict[str, Any]:
    return json.loads(json_str)

def convert_lists_to_arrays(dictionary: Dict[str, Any]) -> Dict[str, np.ndarray]:
    arrays = {}
    for key, value in dictionary.items():
        if isinstance(value, list):
            arrays[key] = np.array(value)
    return arrays
def bbox_to_center(bbox):
    if bbox == [-1, -1, -1, -1]:
        return [-1, -1]
    x_min, y_min, x_max, y_max = bbox
    x_center = int((x_min + x_max) / 2)
    y_center = int((y_min + y_max) / 2)
    return [x_center, y_center]

def landmark_detector(landmarks, image_path):
    # if len(sys.argv) < 2:
    #     print("Usage: python landmark-locations.py <image_path>", file=sys.stderr)
    #     sys.exit(1)

    #image_path = sys.argv[1]
    image_b64 = encode_image_to_base64(image_path)

    # Example landmarks list
    #landmarks = ["stop sign", "white building", "traffic light"]

    prompt_text = (
        f"You are a precise visual landmark detector.\n"
        f"Given the provided image, locate the following landmarks: {landmarks}.\n\n"
        "Instructions:\n"
        "1. The image coordinate system starts at the top-left pixel as (0,0), "
        "with x increasing to the right and y increasing downward.\n"
        "2. For each landmark, return a bounding box as [x_min, y_min, x_max, y_max] "
        "representing the smallest axis-aligned rectangle that fully contains the landmark.\n"
        "3. All coordinates must be integers and within the image boundaries.\n"
        "4. If the landmark is absent OR more than 50% of it is outside the frame, return [-1, -1, -1, -1].\n"
        "5. If multiple instances of the same landmark exist, choose the one most centered in the frame.\n"
        "6. Be conservative: only return a bounding box if you are confident the landmark is present.\n"
        "7. Ensure x_min < x_max and y_min < y_max; if not possible, return [-1, -1, -1, -1].\n"
        "8. Output must be a single JSON object with exactly the landmark names as keys "
        "and arrays of four integers as values.\n"
        "9. Output only the JSON object, with no explanatory text, optionally inside a markdown ```json block.\n"
    )

    try:
        resp_json = call_gemini_with_image(image_b64, prompt_text)
    except Exception as e:
        print("Error calling Gemini API:", e, file=sys.stderr)
        sys.exit(1)

    raw_text = extract_text_from_candidate(resp_json)

    try:
        json_str = extract_json_string(raw_text)
    except ValueError as e:
        print("Failed to extract JSON from output:\n", raw_text, file=sys.stderr)
        sys.exit(1)

    try:
        landmark_bboxes = parse_json(json_str)
    except json.JSONDecodeError as e:
        print("Invalid JSON:", e, file=sys.stderr)
        sys.exit(1)

    landmark_centers = {k: bbox_to_center(v) for k, v in landmark_bboxes.items()}
    arrays = convert_lists_to_arrays(landmark_centers)
    for key, arr in arrays.items():
        print(f"{key}: {arr}")
    return arrays
if __name__ == "__main__":
    image_path = "image.jpg"
    landmarks = ["stop sign", "white building", "traffic light", "tree"]
    landmark_detector(landmarks, image_path)