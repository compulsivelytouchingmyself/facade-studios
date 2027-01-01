# Facade Studios

Facade Studios is a linear, browser-based production interface for **MiniMax H3** video generation. ComfyUI handles rendering under the hood; Facade manages projects, scene subfolders, references, prompts, takes, overlapping continuations, unattended YOLO queues, color matching, and Hugging Face bucket backups—without making you live inside a node graph.

## Quick Start

### Option 1 — One-Command Linux Install (Recommended)

Run directly on any Ubuntu CUDA cloud GPU instance (`arm64` or `x86_64`):

```bash
curl -fsSL https://raw.githubusercontent.com/compulsivelytouchingmyself/facade-studios/main/install.sh | bash
```

This clones (or updates) Facade Studios into `/workspace/h3-studio`, installs dependencies, downloads the H3 model stack + architecture-appropriate text encoder, builds the React UI, and registers the Supervisor services (`h3-prompt-rewriter`, `h3-creative-expander`, `comfyui-h3`, and `h3-studio`).

Then open a private SSH tunnel from your local computer and visit `http://127.0.0.1:7860`:

```bash
ssh -N -L 7860:127.0.0.1:7860 -p <PORT> root@<HOST>
```

### Option 2 — Download from GitHub Releases

Grab the standalone launcher from **[Releases](https://github.com/compulsivelytouchingmyself/facade-studios/releases)**:

| Platform | Asset | Usage |
| --- | --- | --- |
| **Windows** | `FacadeStudiosLauncher.exe` | Double-click, paste your provider's SSH command, and wait for your browser to open `http://127.0.0.1:7860`. Pass `--tunnel-only` to reconnect without reinstalling. |
| **Linux / Cloud GPU** | `install.sh` | Run `bash install.sh` directly on the GPU instance. |

> **Windows source checkout:** `install.bat` and `install.ps1` remain in the repo if you prefer launching from a cloned copy.

## Verified Hardware

Facade Studios auto-detects CPU architecture (`arm64` / `x86_64`), host driver CUDA version (`nvidia-smi`), VRAM, and GPU count:

| Configuration | Architecture | Mode | Typical 12s Generation | Notes |
| --- | --- | --- | --- | --- |
| **NVIDIA H200** | `x86_64` | Single GPU | — | Auto-selects `int8_convrot` text encoder + `--highvram` |
| **NVIDIA RTX PRO 6000** | `x86_64` | Single GPU | ~5–6 min | Auto-detected CUDA/VRAM settings |
| **NVIDIA GB10** | `arm64` | Single GPU | ~10 min | Unified memory, `nvfp4_awq` text encoder + `--highvram` |
| **2× NVIDIA RTX PRO 6000** | `x86_64` | Dual GPU | ~2.5 min | Auto-spawns 2 ComfyUI workers (`:8188`, `:8189`) |

## GB10 generation modes

On ARM64 hosts reporting GB10 or DGX Spark through nvidia-smi, new shots and YOLO batches default to Production. Choose a mode in the shot editor or batch controls. Choosing a mode on an older shot replaces its saved checkpoint and sampling settings. Other shots keep their original settings. The x64 defaults are unchanged.

| Mode | Steps | Sampler | Acceleration |
| --- | ---: | --- | --- |
| Draft | 4 | Euler | Pruned Ref2VA Turbo Fusion 4-step |
| Production | 8 | Euler | Pruned Ref2VA Turbo Fusion 8-step |
| Quality | 20 | res_multistep | None |

All modes use the same [non-Turbo Singularity V3 × 10ErosMax Ref2VA BF16 checkpoint](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA), simple scheduling and video/audio shifts of 12/3. Quality uses the [ComfyUI Ref2VA template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json) as a starting point. Draft and Production apply one [LightX2V pruned adapter](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/tree/main/pruned) at strength 1 before user LoRAs. Keep speed LoRAs out of the user stack.

Allow about 47.3 GiB of additional disk space for the three files. The installer and container startup retain Sulphur3 for old shots. The updated manager provisions the files on update. When updating from an older manager, the first mode render may download them. To prefetch after a source update, use the backend Python environment from the repository root.

```bash
python3 backend/generation_modes.py "${H3_COMFY_DIR:-/workspace/ComfyUI}/models"
```

Set H3_GB10_MODES=1 to force detection or 0 to disable it in both setup and the Studio service. FACADE_SKIP_MODEL_DOWNLOAD=1 skips automatic provisioning of these files. A saved V3 shot requires the profile to be enabled on the render host.

For hardware validation, repeat the same seeded shot in Production, Draft, Quality and Production again. Check ComfyUI logs for unmatched LoRA keys, base model reloads and offloading. Monitor disk reads and peak unified memory during transitions and decoding. The graph reuses the same base loader and keeps high VRAM mode enabled by default. Actual residency and the 110 GiB peak target require verification on the GB10.

## Features

- **Shot Studio (Normal & YOLO modes):** Configure takes per shot, approve and continue seamlessly with overlapping frames, append new takes without overwriting prior ones, or queue an entire prompt list unattended.
- **Two-Stage Prompt Pipeline:**
  - **Creative Expand** (Gemma 3 4B, token-capped, context-aware; optional **Abliterated** model selectable in Project Settings).
  - **H3 Prompt Rewriter** (formats the description into MiniMax H3's structured Ref2VA schema).
- **Learned H3 Latent Upscaler:** Enabled per shot (`MiniMaxH3LatentUpscale2DT8`) with configurable target megapixels and sharpness.
- **Audio & Seam Control:** Soundtrack upload + auto-slicing, exact aligned slice playback inside every take, and a dual-sided **Seam Overlap Tuner** with 3s transition previews.
- **Color Match Tab:** 16-bit Hald CLUT color normalization (`hero` or `chain` modes) across assembled masters or uploaded MP4s.
- **Multi-GPU & Mobile Friendly:** Parallel take rendering across attached GPUs, live corner GPU monitor, **STOP ALL** kill switch, 480p cached browser playback proxies, and 4 MB resumable chunked uploads with live progress.
- **LoRA Library & Catalog:** Import from CivitAI, Hugging Face, or direct `.safetensors` URLs with per-LoRA common names, mandatory trigger keywords, default strength (`0.0–2.0`), and a **Refresh** button. See [LORA_CATALOG.example.md](LORA_CATALOG.example.md).
- **Projects & Scene Subfolders:** Projects save under readable folder names and support optional nested `scenes/` subfolders that inherit parent settings.
- **Non-Destructive Hugging Face Bucket Sync:** Pull from Bucket (`↓`) and Two-Way Sync (`↕`) across multiple GPU instances without deleting files on either side.

## User Data Layout

All user-owned files live together under one directory (override with `H3_DATA_ROOT`):

```text
/workspace/h3.user.data/
├── lora/      # .safetensors files + LORA_CATALOG.md (symlinked into ComfyUI)
├── projects/  # Projects (and optional scenes/ subfolders), references, takes & masters
└── outputs/   # Raw ComfyUI render outputs (symlinked from ComfyUI/output)
```

## Updating an Existing Instance

From `/workspace/h3-studio`:

```bash
python3 -m manager update
```

To also incrementally pull starter H3 LoRAs (and `LORA_CATALOG.md` if present) from a Hugging Face bucket into `/workspace/h3.user.data/lora/`:

```bash
python3 -m manager update --extras
```

Override the bucket with `H3_EXTRAS_BUCKET=username/bucket`. Useful checks:

```bash
python3 -m manager status
python3 -m manager update --dry-run
python3 -m manager repair-comfy
```

## Prerequisites (Linux Cloud Instances)

- Ubuntu Linux (`aarch64` or `x86_64`) with NVIDIA driver (CUDA 12.x or 13.x)
- Python virtualenv at `/venv/main` with CUDA-enabled PyTorch preinstalled
- `git`, `curl`, `supervisorctl`, and Node.js/npm (e.g., via `/opt/nvm`)
- `HF_TOKEN` exported in the environment (or `/opt/supervisor-scripts/utils/environment.sh`) with access to the H3 model repositories
- Optional: `CIVITAI_TOKEN` for gated CivitAI LoRA downloads

### Manual Install

```bash
git clone https://github.com/compulsivelytouchingmyself/facade-studios.git /workspace/h3-studio
cd /workspace/h3-studio
# Optional overrides:
# export H3_DATA_ROOT=/workspace/h3.user.data
# export H3_TEXT_ENCODER=qwen3vl_32b_minimax_h3_int8_convrot.safetensors
# export H3_COMFY_VRAM_FLAG="--highvram"
bash deploy/remote_setup_gb10.sh
```

## Agent Workstation

Facade includes a narrow SSH-tunneled CLI workstation under [`agent/`](agent/) for persistent automation agents. Every call routes through the configured SSH tunnel to Facade's loopback API on port `7860`.

## Cast and named picture references

In Settings, open **Cast & references** and choose **Add character or reference**. Give the entry a display name, a unique tag such as Amber, and appearance or retention instructions. Select or upload pictures in the order you want H3 to see them. Use letters A–Z, digits, underscores and internal hyphens in tags. Save the reference. New scenes copy the parent project's cast at creation.

In Shot Studio or YOLO, click a name to insert its tag at the cursor, or type it directly. For example, `@Amber walks past @Studio and looks back at @Lee`. The first mention determines order. A three-picture character uses three of nine picture slots, even if mentioned repeatedly. Manual pictures follow named pictures and count once. Remove the last mention to release automatically selected pictures. Previously selected manual pictures remain attached until deselected. Uploading from the cast editor avoids automatic attachment in project-wide reference mode.

Creative Expand keeps the tags. **Upscale with H3 Prompt AI** expands them into subject definitions, numbered pictures and name bindings before the H3 rewrite. Run it again after changing tags, definitions, picture assignments or project direction. YOLO performs this step automatically. Keep fixed picture numbers out of project directions when using dynamic references. The backend rejects missing or excess pictures, unknown tags and conflicting assignments instead of dropping inputs.
