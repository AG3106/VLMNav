from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation, CLIPTokenizer
import torch
import torch.nn.functional as F
import time
import numpy as np
import cv2
from PIL import Image as PILImage
from instruction_behavorial_cost import extract_lists_from_dict, get_instruction_breakdown, get_similarity_scores, calculate_input_action_costs
from landmark_detection import landmark_detector

language_instruction = (
        "Walk forward along the paved pathway. Continue straight until you reach the edge of the grassy hill. Then, turn right and follow the sidewalk past the tree. Stay on the pavement at all times, avoid stepping on the grass, and be mindful of any barriers or fencing. Look for a white building with columns on your right as your destination."
    )
print(language_instruction)

reference_list = ['Stay on', 'Avoid', 'Yield', 'Stop']
reference_costs = [0.0, 0.5, 0.7, 1.0]

print("[INFO] Requesting instruction breakdown from Gemini...")
breakdown = get_instruction_breakdown(language_instruction)
# print("[DEBUG] Raw parsed breakdown:", breakdown)

arrays = extract_lists_from_dict(breakdown)
print("Landmarks List:", arrays.get("landmarks"))
print("Navigation Actions List:", arrays.get("navigation_actions"))
print("Behavioral Actions List:", arrays.get("behavioral_actions"))
print("Behavioral Targets List:", arrays.get("behavioral_targets"))

# Ensure behavioral_action_list is a Python list for the prompt
behavioral_action_arr = arrays.get("behavioral_actions")
if behavioral_action_arr is None:
    raise ValueError("No behavioral_actions found in breakdown.")
behavioral_action_list = behavioral_action_arr.tolist()

similarity_scores = get_similarity_scores(behavioral_action_list, reference_list, debug=True)
# print("[DEBUG] Similarity matrix:\n", similarity_scores)
costs = calculate_input_action_costs(similarity_scores, reference_costs)
print("Input Action Costs:", costs)

landmarks = landmark_detector(list(arrays.get("landmarks")), "image.jpg")
landmark_pos = landmarks.values()

t1 = time.time()
cv_image = cv2.imread("image.jpg")
img_h, img_w, _ = cv_image.shape
image = PILImage.fromarray(cv_image)
publish_outputs = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device)
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
print('Segmentation Model loaded')
# print(time.time() - t1)
prompts = list(arrays.get("behavioral_targets"))  # Prompts for segmentation
cost_values = costs
inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=77)
image_inputs = processor(images=[image] * len(prompts), return_tensors="pt")
inputs.update(image_inputs)
inputs = {k: v.to(device) for k, v in inputs.items()}

start_time = time.time()
with torch.no_grad():
    outputs = model(**inputs)
inference_time = time.time() - start_time
print(f'Inference Time: {inference_time}')
preds = torch.sigmoid(outputs.logits)

combined_cost_map = np.full((img_h, img_w), 128, dtype=np.float32)

preds_resized = F.interpolate(preds.unsqueeze(1), size=(img_h, img_w), mode="bilinear",
                              align_corners=False).squeeze(1).cpu().numpy()

for i, pred_resized in enumerate(preds_resized):
    mask = pred_resized > 0.1
    combined_cost_map[mask] = pred_resized[mask] * 255 * cost_values[i]  # Update only segmented regions

combined_cost_map = np.clip(combined_cost_map, 0, 255).astype(np.uint8)
behav_costmap = combined_cost_map

if publish_outputs:
    combined_cost_map_colored = cv2.applyColorMap(combined_cost_map, cv2.COLORMAP_JET)
    overlaid_image = cv2.addWeighted(cv_image, 0.4, combined_cost_map_colored, 0.6, 0)
    for coord in landmark_pos:
        x, y = coord
        if x >= 0 and x < img_w and y >= 0 and y < img_h:
            cv2.circle(overlaid_image, (x, y), 8, (0, 0, 255), -1)
    cv2.imshow("Image", overlaid_image)
    cv2.waitKey(0)
