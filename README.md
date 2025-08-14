# VLMNav

Using LLMs and VLMs to make robots navigation more aligned to human behavior

### Current Progress

 - LLM (gemini-2.0-flash) breaks down instruction prompt into landmarks, actions, behavioral actions, targets.
 - Another prompt is used to calculate cost of input behavioral actions
 - VLM (gemini-2.5-flash) is used to detect to landmarks
 - CLIPSeg is used for segmentation of camera vision for detection of behavioral targets
 - input costs are multiplied to segmentation map to get behavioral cost map

Later, cost map will be used to change robot's path.

**Run Code**:
- Create a python file `key.py` containing variable `api_key = "your_gemini_api_key"`
- Run image_seg.py file
```bash
python3 image_seg.py
```