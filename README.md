# VLMNav  
*Using LLMs + VLMs for human-aligned robot navigation*

### Current Progress
1. **Instruction Parsing (LLM – gemini-2.0-flash)**  
   - Extracts landmarks, actions, behavioral actions, and targets.

2. **Behavioral Cost Estimation (LLM)**  
   - Calculates cost for behavioral actions.

3. **Landmark Detection (VLM – gemini-2.5-flash)**  
   - Identifies landmarks in visual input.

4. **Target Segmentation (CLIPSeg)**  
   - Segments camera feed for behavioral targets.

5. **Behavioral Cost Map**  
   - Combines costs with segmentation to guide navigation.  

 
**To Do**: Integrate into path planning.

### Run
Create key.py and add your api key
```bash
# key.py
api_key = "your_gemini_api_key"
```
```bash
# run file
python3 image_seg.py
```

References:

BehAV: Behavioral Rule Guided Autonomy Using VLMs for Robot Navigation in Outdoor Scenes
<br>
https://arxiv.org/pdf/2409.16484