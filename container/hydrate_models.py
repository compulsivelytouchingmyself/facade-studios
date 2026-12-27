"""Hydrate the persistent Facade model volume from canonical Hub repositories."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download


WORKSPACE = Path(os.environ.get("FACADE_WORKSPACE", "/workspace/facade"))
MODELS = WORKSPACE / "models"
REWRITER = WORKSPACE / "rewriter-models"
PROMPT_REWRITER_BACKEND = os.environ.get("H3_PROMPT_REWRITER_BACKEND", "comfy").strip().lower()


def select_text_encoder() -> str:
    override = os.environ.get("H3_TEXT_ENCODER", "").strip()
    if override:
        return override if "/" in override else f"text_encoders/{override}"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=2.0,
        ).strip()
        cap = float(out.splitlines()[0].strip()) if out else 10.0
    except Exception:
        cap = 10.0
    # Blackwell (sm_100+, incl. GB10 sm_121) supports native NVFP4; Hopper/Ada/Ampere (H200/H100/L40S/A100) use INT8 ConvRot.
    if cap < 10.0:
        return "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    return "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"


MODEL_FILES = [
    (
        "OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion",
        "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors",
        MODELS / "diffusion_models",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        select_text_encoder(),
        MODELS / "text_encoders",
    ),
    (
        "Kijai/MiniMax-H3-experimental",
        "minimax_h3_video_vae_int8_convrot.safetensors",
        MODELS / "vae",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        MODELS / "vae",
    ),
    (
        "LBH-123-AI/Minimax_h3_latent_Upscaler",
        "minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        MODELS / "latent_upscale_models",
    ),
]

COMFY_REWRITER_FILES = [
    (
        "kozak23/MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-REF2VA-Heretic-ARA_int8_convrot-ComfyUI",
        "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-Heretic-ARA-int8_convrot.safetensors",
        MODELS / "text_encoders",
    ),
    (
        "kozak23/MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-REF2VA-Heretic-ARA_int8_convrot-ComfyUI",
        "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-Ref2VA-Heretic-ARA-int8_convrot.safetensors",
        MODELS / "text_encoders",
    ),
]

REWRITER_FILES = [
    "MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf",
    "mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf",
]

CREATIVE_FILES = [
    ("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf"),
]


def link_download(repo: str, filename: str, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / Path(filename).name
    if destination.exists() and destination.stat().st_size > 1024 * 1024:
        print(f"[facade] cached: {destination}", flush=True)
        return
    downloaded = Path(hf_hub_download(repo_id=repo, filename=filename))
    destination.unlink(missing_ok=True)
    destination.symlink_to(downloaded)
    print(f"[facade] ready: {destination}", flush=True)


def main() -> None:
    for repo, filename, target_dir in MODEL_FILES:
        link_download(repo, filename, target_dir)
    if PROMPT_REWRITER_BACKEND == "llama":
        for filename in REWRITER_FILES:
            link_download(
                "pytraveler/MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-GGUF",
                filename,
                REWRITER,
            )
    else:
        for repo, filename, target_dir in COMFY_REWRITER_FILES:
            link_download(repo, filename, target_dir)
    for repo, filename in CREATIVE_FILES:
        link_download(repo, filename, REWRITER)


if __name__ == "__main__":
    main()
