# Facade Studios LoRA Catalog

Copy this file to `/workspace/h3.user.data/lora/LORA_CATALOG.md` (or let Facade Studios generate and update it automatically when you import LoRAs in **Project Settings**).

This is the human-readable source of truth for LoRA common names, trigger words, and default strengths:
- **Common Name**: Space-free identifier (letters, numbers, `.`, `_`, `-`). Use in YOLO shot lists as `prompt/////CommonName` or multiple comma-separated LoRAs as `prompt/////CommonA,CommonB`.
- **Safetensors File**: Filename inside `/workspace/h3.user.data/lora/` (Facade accepts either bare filenames or the `h3_studio/` ComfyUI prefix).
- **Mandatory Keywords**: Exact trigger text prepended at the top of the final prompt as `Mandatory LoRA Keywords: ...`. Leave blank if the LoRA has no trigger words.
- **Default Strength**: Optional 4th column (`0.0` to `2.0`, defaults to `1.0` if omitted).

| Common Name | Safetensors File | Mandatory Keywords | Default Strength |
|---|---|---|---|
| `CinematicGrade` | `h3_studio/cinematic_grade_v1.safetensors` | cinematic color grading, filmic contrast, subtle halation | 0.6 |
| `HandheldDoc` | `h3_studio/handheld_doc.safetensors` | handheld documentary camera, natural lens breathing | 0.85 |
| `NoTriggerExample` | `h3_studio/lighting_polish.safetensors` | | 1 |
