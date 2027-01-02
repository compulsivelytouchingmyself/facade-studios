"""Shared GB10 model provisioning and per-shot sampling policy."""
import os
import platform
import re
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

Mode = Literal["draft", "production", "quality"]
BASE = "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_bf16.safetensors"
BASE_REPO = "OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA"
SULPHUR = "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors"
TURBO_REPO = "lightx2v/Minimax-H3-Turbo-Fusion"
SYSTEM_DIR = "facade_acceleration"
PRESETS = {
    "draft": (4, "euler"),
    "production": (8, "euler"),
    "quality": (20, "res_multistep"),
}
ADAPTERS = {
    mode: f"minimax_h3_ref2v_turbo_fusion_{steps}step_v1.0_pruned_comfyui.safetensors"
    for mode, (steps, _) in PRESETS.items() if mode != "quality"
}
_lock = threading.Lock()


@lru_cache(maxsize=1)
def enabled() -> bool:
    override = os.getenv("H3_GB10_MODES")
    if override is not None:
        return override == "1"
    if platform.machine().lower() not in ("aarch64", "arm64"):
        return False
    try:
        names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "GB10" in names.upper() or "DGX SPARK" in names.upper()


def configure(shot, mode: Mode | None):
    """Apply the host model and optional speed profile to a shot."""
    host_is_gb10 = enabled()
    if host_is_gb10:
        shot.model_name = BASE
        if mode is None:
            mode = "production"
    elif mode is not None:
        # Explicit mode requests are still represented by the clean base; the
        # API rejects them on x64 rather than silently running the wrong stack.
        shot.model_name = BASE
    if mode is not None:
        shot.generation_mode = mode
        shot.steps, shot.sampler = PRESETS[mode]
        shot.scheduler = "simple"
    return shot


def with_acceleration(mode: Mode | None, loras: list[dict]) -> list[dict]:
    if not mode:
        return loras
    for item in loras:
        name = item.get("name", "").lower()
        if item.get("enabled") and (SYSTEM_DIR in name or re.search(
            r"(?:^|[^a-z0-9])(?:turbo(?:fusion)?|lightx2v|pika[-_ ]*flex|lightning|[48][-_ ]*step)", Path(name).name
        )):
            raise ValueError(f"Remove the manual acceleration LoRA before using {mode}: {name}")
    if mode == "quality":
        return loras
    return [{"name": f"{SYSTEM_DIR}/{ADAPTERS[mode]}", "enabled": True, "strength": 1.0}, *loras]


def provision(root: Path) -> None:
    """Install once into ComfyUI's model tree, including on the first legacy update."""
    if not enabled() or os.getenv("FACADE_SKIP_MODEL_DOWNLOAD") == "1":
        return
    files = [(BASE_REPO, BASE, root / "diffusion_models" / BASE, 40310234896)]
    for name in ADAPTERS.values():
        files.append((TURBO_REPO, "pruned/" + name, root / "loras" / SYSTEM_DIR / name, 5220193444))
    with _lock:
        for repo, source, dest, size in files:
            if dest.is_file() and dest.stat().st_size == size:
                continue
            if dest.exists():
                raise RuntimeError(f"Unexpected file size at {dest}. Check this file before retrying.")
            from huggingface_hub import hf_hub_download
            print(f"[facade] Installing {source}", flush=True)
            cached = Path(hf_hub_download(repo_id=repo, filename=source))
            if cached.stat().st_size != size:
                raise RuntimeError(f"Unexpected download size for {source}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_symlink():
                dest.unlink()
            dest.symlink_to(cached.absolute())


if __name__ == "__main__":
    provision(Path(sys.argv[1]))
