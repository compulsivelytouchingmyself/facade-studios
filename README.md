# Facade Studios

Facade Studios is a local-first production interface for MiniMax H3 video generation. ComfyUI does the rendering; Facade handles projects, references, prompts, takes, continuation, overnight queues, and backups without making you live inside a node graph. Prompt AI defaults to Kozak23's native ComfyUI Qwen3.5 9B Heretic INT8 rewriters, selecting the FL2VA or Ref2VA checkpoint to match the shot; set `H3_PROMPT_REWRITER_BACKEND=llama` to retain the older 27B llama.cpp service path.

The repository is a public snapshot of the working GB10 studio. Model weights, rendered clips, project data, credentials, and Hugging Face bucket contents are deliberately not included.

## Verified Hardware

Facade Studios has been tested and confirmed working end-to-end on:

| Configuration | Architecture | Mode | Typical 12s Generation | Notes |
| --- | --- | --- | --- | --- |
| **NVIDIA H200** | `x86_64` | Single GPU | — | Auto-selects `int8_convrot` text encoder + `--highvram` |
| **NVIDIA RTX PRO 6000** | `x86_64` | Single GPU | ~5–6 min | Auto-detected CUDA/VRAM settings |
| **NVIDIA GB10** | `arm64` | Single GPU | ~10 min | Unified memory, `nvfp4_awq` text encoder + `--highvram` |
| **2× NVIDIA RTX PRO 6000** | `x86_64` | Dual GPU | ~2.5 min | Auto-spawns 2 ComfyUI workers (`:8188`, `:8189`) |

## What is in the Studio

- Normal mode with configurable takes, per-shot review, approval, cancellation, and continuation.
- YOLO mode for loading a long prompt list and letting a one-take-per-shot chain run unattended.
- Retry that resumes the failed YOLO shot and then continues through the remaining chain.
- A project-wide direction field injected before each shot prompt and before prompt expansion.
- A local multimodal H3 prompt rewriter powered by Kozak23's native ComfyUI Qwen3.5 9B Heretic INT8 checkpoints (FL2VA / Ref2VA), with optional fallback to the older Qwen3.8 27B Ref2VA GGUF service (`H3_PROMPT_REWRITER_BACKEND=llama`).
- A Markdown-backed LoRA catalog with space-free common names, mandatory prompt keywords, and per-LoRA default strengths (`0.0`–`2.0`). See [LORA_CATALOG.example.md](LORA_CATALOG.example.md) for the exact format to place at `/workspace/h3.user.data/lora/LORA_CATALOG.md`. YOLO lists can select one or more inline with `prompt/////CommonA,CommonB`; unknown names are skipped without stopping the chain.
- Per-shot LoRA selection and a reusable browser-side reference-image library.
- A persisted live elapsed timer on the take that is actually rendering.
- Audio chunk playback at the shot level, reference-audio preservation instructions, and overlapping continuation.
- Non-destructive Hugging Face bucket Push, Pull, and Two-Way Sync via `huggingface_hub`'s `sync_bucket` engine (the same engine behind `hf sync`), including incremental backup after generation batches.
- Persistent projects and a clickable running-job indicator.
- Top-level Shot Studio, Track Splitting, Outputs & Queue, and Project Settings workspaces.
- Multiline handwritten shot prompts and one complete editable refined H3 prompt document.

## Fast cloud install

The included installer supports both **ARM64** (`aarch64`, e.g., NVIDIA GB10 / DGX Spark) and **x86_64 / x64** (`amd64`, e.g., H200, H100, B200, L40S, RTX 6000) cloud instances based on Vast's PyTorch image, with `/venv/main`, `/workspace`, Supervisor, Git, curl, Node/npm through `/opt/nvm`, and SSH access.

Before launching it:

1. Create the cloud instance and make sure its Hugging Face token can read the H3 model repositories.
2. On a Windows machine, clone or download this repository.
3. Double-click `install.bat`.
4. Paste the complete SSH command supplied by the cloud provider and press Enter.

For example, the pasted line can look like this:

```text
ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080
```

Facade extracts the SSH host and port from that line. Any provider-added `-L 8080...` is ignored. After installation, the script creates the correct private tunnel and opens:

```text
http://127.0.0.1:7860
```

Keep the installer window open while using the Studio. Press `Ctrl+C` in that window to close the tunnel.

You can launch it from PowerShell instead:

```powershell
.\install.ps1
```

Or pass the SSH command directly:

```powershell
.\install.ps1 'ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080'
```

## What the installer does

The installer packages only the application source and sends it over SSH. On the cloud instance it then:

1. Installs the Python backend dependencies without replacing the image's existing CUDA-enabled PyTorch.
2. Installs or reuses ComfyUI and the H3 custom nodes.
3. Downloads the H3 diffusion model, architecture-appropriate text encoder (`nvfp4_awq` on Blackwell `sm_100+` / GB10; `int8_convrot` on Hopper/Ada/Ampere such as H200, H100, L40S, and A100; override with `H3_TEXT_ENCODER`), video/audio VAEs, spatial latent upscaler, and (by default) Kozak23's native ComfyUI Qwen3.5 9B Heretic INT8 prompt rewriters (FL2VA and Ref2VA).
4. Auto-detects CPU architecture (`arm64` / `x64`) and CUDA major version (`12.8` / `13.5`) to download the matching CUDA `llama.cpp` runtime and Gemma 3 4B creative expander model (plus the legacy Q5 H3 Ref2VA 27B prompt-rewriter model only when `H3_PROMPT_REWRITER_BACKEND=llama`).
5. Builds the React frontend.
6. Registers ComfyUI (enabling `--highvram` automatically for unified-memory or `>= 64 GB` VRAM GPUs; on multi-GPU hosts, automatically spawns one pinned ComfyUI worker per GPU on ports `8188`, `8189`, … and exports `H3_COMFY_URLS`; override with `H3_COMFY_VRAM_FLAG`), the creative expander, the optional legacy 27B prompt rewriter (`autostart=true` only when `H3_PROMPT_REWRITER_BACKEND=llama`), and Facade backend as Supervisor services.
7. Runs the Studio on remote port 7860 and opens a private local SSH tunnel to it.

Large model assets are cached under `/workspace`, so rerunning the installer reuses completed downloads. All user-owned files live together in one unified folder:

```text
/workspace/h3.user.data/
├── lora/      # Imported LoRA .safetensors + LORA_CATALOG.md (symlinked into ComfyUI)
├── projects/  # Project JSON, soundtracks, reference images, takes & assembled masters
└── outputs/   # Raw ComfyUI render outputs (symlinked from ComfyUI/output)
```

## One-command Linux cloud install

Run directly on your **ARM64** (GB10 / DGX Spark) or **x86_64** (H200, H100, B200, L40S, RTX 6000) Linux cloud instance:

```bash
curl -fsSL https://raw.githubusercontent.com/compulsivelytouchingmyself/facade-studios/main/install.sh | bash
```

This clones (or cleanly updates) Facade Studios into `/workspace/h3-studio`, runs `deploy/remote_setup_gb10.sh` (auto-detecting CPU architecture, CUDA version, GPU compute capability, and VRAM), builds the React UI, and registers/starts `h3-prompt-rewriter`, `comfyui-h3`, and `h3-studio` under Supervisor.

## Manual install (on the Linux cloud instance)

If you prefer to clone and run each step yourself on the cloud instance:

1. **Prerequisites** (included on Vast's PyTorch images):
   - Ubuntu Linux (`aarch64` or `x86_64`) with NVIDIA driver + CUDA toolkit
   - Python virtualenv at `/venv/main` (with CUDA-enabled PyTorch preinstalled)
   - `git`, `curl`, `supervisorctl`, and Node.js/npm (via `/opt/nvm`)
   - `HF_TOKEN` exported in the environment (or sourced from `/opt/supervisor-scripts/utils/environment.sh`) with read access to the H3 model repositories

2. **Clone the repository:**

   ```bash
   git clone https://github.com/compulsivelytouchingmyself/facade-studios.git /workspace/h3-studio
   cd /workspace/h3-studio
   ```

3. **(Optional) Override defaults with environment variables:**

   ```bash
   export H3_STUDIO_DIR=/workspace/h3-studio
   export H3_COMFY_DIR=/workspace/ComfyUI
   export H3_DATA_ROOT=/workspace/h3.user.data
   export H3_REWRITER_DIR=/workspace/h3-rewriter
   # Optional: force a specific text encoder (nvfp4_awq, int8_convrot, or bf16)
   # export H3_TEXT_ENCODER=qwen3vl_32b_minimax_h3_int8_convrot.safetensors
   # Optional: override ComfyUI VRAM flag ("--highvram" or "")
   # export H3_COMFY_VRAM_FLAG="--highvram"
   ```

4. **Run the setup script:**

   ```bash
   chmod +x deploy/remote_setup_gb10.sh
   bash deploy/remote_setup_gb10.sh
   ```

   This installs backend dependencies (preserving PyTorch), clones ComfyUI and H3 custom nodes, downloads the H3 models and matching `llama.cpp` CUDA runtime (`b13572`), builds the React frontend, and starts the Supervisor services on port `7860`.

5. **Verify services:**

   ```bash
   supervisorctl status h3-prompt-rewriter comfyui-h3 h3-studio
   curl -fsS http://127.0.0.1:7860/api/health
   ```

6. **Open the Studio privately from your local machine:**

   ```bash
   ssh -N -L 7860:127.0.0.1:7860 -p <PORT> root@<HOST>
   ```

   Then browse to `http://127.0.0.1:7860`.

## Container images (ARM64 & x86_64)

Facade Studios builds container images for both architectures using `container/Dockerfile.gb10` (auto-selecting the matching `llama.cpp` CUDA build via `TARGETARCH`):

- **ARM64 (GB10 / DGX Spark):** `cr.hf.co/quantumbraid/facade-studios-gb10:latest`
- **AMD64 / x86_64 (H200, H100, B200, L40S, RTX):** `cr.hf.co/quantumbraid/facade-studios-x64:latest`

The image contains the Studio backend and compiled frontend, pinned ComfyUI and H3 custom nodes, the matching CUDA `llama.cpp` server, and the PyTorch/CUDA runtime. Model weights and projects live in a persistent `/workspace` volume. On first launch, the container downloads the H3 stack matched to the attached GPU (`nvfp4_awq` on Blackwell `sm_100+`, `int8_convrot` on H200/H100/Ada/Ampere); subsequent launches reuse it.

```bash
export HF_TOKEN=hf_your_read_token
docker run --rm -it \
  --gpus all \
  --ipc=host \
  -p 7860:7860 \
  -e HF_TOKEN \
  -v facade-workspace:/workspace \
  cr.hf.co/quantumbraid/facade-studios-gb10:latest
```

Then open `http://127.0.0.1:7860`. The first start is a model-hydration run; progress is printed in the container log. You can also copy `container/compose.yaml` and run `docker compose up -d`.

The image intentionally does not bake model weights, personal LoRAs, projects, credentials, or renders into public layers. The persistent volume holds all of those runtime assets. Set `FACADE_SKIP_MODEL_DOWNLOAD=1` only when the volume is already populated with the expected model layout.

## Manual service checks

On the cloud instance:

```bash
supervisorctl status h3-prompt-rewriter comfyui-h3 h3-studio
curl -fsS http://127.0.0.1:7860/api/health
```

Logs are written under `/workspace/logs/`.

## Updating a source installation

From the Facade Studios Git checkout, run:

```bash
python3 -m manager update
```

The manager prints every phase and command. It fetches the active branch from GitHub, stops the Supervisor-managed Studio or any checkout-owned Vite/FastAPI processes, fast-forwards without overwriting local tracked edits, refreshes Python and npm dependencies, rebuilds React, relaunches the Studio, and waits for the health endpoint. In production, the compiled React frontend is served by FastAPI on port 7860, so both halves relaunch together as `h3-studio`. ComfyUI and the prompt-rewriter remain resident while the interface updates.

To also pull the H3 LoRA pack (and its `LORA_CATALOG.md`, if present) from `hf://buckets/Quantumbraid/h3.lora` into `/workspace/h3.user.data/lora/`:

```bash
python3 -m manager update --extras
```

It incrementally copies `hf://buckets/Quantumbraid/h3.lora` into `/workspace/h3.user.data/lora` through the Hugging Face Python filesystem API before relaunching, so it does not depend on which `hf` CLI variant is installed. Override the bucket with `H3_EXTRAS_BUCKET=username/bucket` if needed.

Useful checks:

```bash
python3 -m manager status
python3 -m manager update --dry-run
python3 -m manager update --extras --dry-run
```

The updater is for Git source installations. A running immutable container should be replaced with the latest `cr.hf.co/quantumbraid/facade-studios-gb10` image instead of modifying its filesystem in place.

## Agent workstation

Facade includes a deliberately narrow local workstation for persistent Linux agents such as Muse, Codex, or another automation environment. The workstation stays on the agent's machine; the GB10 remains the render server. Every operation travels through the configured SSH connection to Facade's loopback API. The tool does not expose a general remote shell or ComfyUI workflow controls.

Install it in the agent's environment:

```bash
curl -fsSL https://raw.githubusercontent.com/compulsivelytouchingmyself/facade-studios/main/agent/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
```

Connect one or more Facade deployments using the complete provider command:

```bash
facade connect spark-a --ssh 'ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080'
facade connect spark-b --ssh 'ssh -p 23456 root@203.0.113.11 -L 8080:localhost:8080'
facade use spark-a
facade refresh
```

Provider-added forwarding flags are removed by the workstation. It reaches remote `127.0.0.1:7860` through authenticated SSH directly. Reconnecting an existing profile name hot-swaps its SSH command, so a recycled Vast instance requires no reinstall:

```bash
facade connect spark-a --activate --ssh 'ssh -p 34567 root@203.0.113.12 -L 8080:localhost:8080'
facade refresh
```

The principal production commands are:

```bash
facade guide
facade schema --example normal
facade schema --example yolo
facade projects
facade references PROJECT_ID
facade loras
facade import-lora --source 'https://civitai.com/models/123/example?modelVersionId=456' --common-name DreamLens --keywords 'dreamlens, cinematic motion'
facade submit job.json
facade watch --project PROJECT_ID
facade outputs --project PROJECT_ID
facade fetch --project PROJECT_ID --shot SHOT_ID --take TAKE_ID
facade fetch --project PROJECT_ID --shot SHOT_ID --take TAKE_ID --last-frame
facade fetch-audio --project PROJECT_ID --shot SHOT_ID
facade approve --project PROJECT_ID --shot SHOT_ID --take TAKE_ID --advance continue
facade assemble --project PROJECT_ID
```

Soundtracks and reference audio have separate upload commands and separate semantics. `facade guide` is the agent operating contract: it tells the agent to be inventive about the film while staying inside the supported control surface. JSON jobs are described by `agent/job.schema.json`; normal and YOLO examples ship with the workstation.

The Studio and agent client both import LoRAs directly from CivitAI model pages, version links, and `/api/download/models/...` links. Vast-injected `CIVITAI_TOKEN`, `CIVITAI_API_TOKEN`, and `CIVITAI_API_KEY` are recognized automatically; credentials never pass through the browser or agent request. Public downloads need no key. Hugging Face repo/file URLs and ordinary direct `.safetensors` URLs remain supported.

## Hugging Face backups

In Facade's settings, enter the bucket as:

```text
username/bucket
```

The Studio supplies the `hf://buckets/` prefix and syncs via `huggingface_hub`'s `HfApi.sync_bucket` (the same non-destructive engine behind `hf sync`). **Push**, **Pull**, and **Two-Way Sync** keep local and remote files intact without deleting files from either side; Two-Way Sync pulls strictly newer remote updates without overwriting newer size-changed local edits, then pushes local updates back. Completed generation batches also trigger an incremental backup when bucket sync is configured.

## Upstream projects and models

Facade Studios orchestrates ComfyUI, community H3 nodes, MiniMax H3 weights, the TriPRISM TurboFusion finetune, and the Kozak23/LightX2V/pytraveler H3 prompt rewriters. Those projects and model files retain their own licenses and terms. Review and accept the applicable upstream terms before downloading or using them.
