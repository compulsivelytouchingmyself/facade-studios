#!/usr/bin/env bash
set -Eeuo pipefail

# Multi-arch (ARM64 GB10/DGX Spark & x86_64 H200/H100/B200/RTX) setup for Facade Studios + headless ComfyUI
STUDIO_DIR="${H3_STUDIO_DIR:-/workspace/h3-studio}"
COMFY_DIR="${H3_COMFY_DIR:-/workspace/ComfyUI}"
# Always use the unified /workspace/h3.user.data layout unless explicitly set to another custom dir
if [[ -z "${H3_DATA_ROOT:-}" ]] || [[ "$H3_DATA_ROOT" == "/workspace/facade/data" ]] || [[ "$H3_DATA_ROOT" == "/workspace/h3_studio_data" ]]; then
  DATA_ROOT="/workspace/h3.user.data"
else
  DATA_ROOT="$H3_DATA_ROOT"
fi
LORA_DIR="$DATA_ROOT/lora"
PROJECTS_DATA_DIR="$DATA_ROOT/projects"
OUTPUTS_DATA_DIR="$DATA_ROOT/outputs"
echo "[facade] Unified user data: $DATA_ROOT (lora, projects, outputs)"
REWRITER_DIR="${H3_REWRITER_DIR:-/workspace/h3-rewriter}"
H3_PROMPT_REWRITER_BACKEND="${H3_PROMPT_REWRITER_BACKEND:-comfy}"
VENV="/venv/main"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) LLAMA_ARCH="arm64" ;;
  x86_64|amd64)  LLAMA_ARCH="x64" ;;
  *) echo "[facade] Unsupported CPU architecture: $ARCH" >&2; exit 1 ;;
esac

# Ensure system CUDA Toolkit is installed so standalone llama-server can use the GPU
# (PyTorch bundles its own CUDA runtime, but llama.cpp links against system CUDA libs).
if ! command -v nvcc >/dev/null 2>&1; then
  echo "[facade] System CUDA Toolkit (nvcc) not found; installing cuda-toolkit..."
  apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-toolkit \
    || echo "[facade] WARNING: Could not auto-install cuda-toolkit; llama-server may fall back to CPU."
fi

# Detect CUDA major version from the HOST DRIVER (nvidia-smi) first so llama.cpp PTX
# never exceeds what the driver can execute (apt cuda-toolkit may be newer than the driver).
CUDA_MAJOR=""
if command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_MAJOR="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -n1)"
fi
if [[ -z "$CUDA_MAJOR" ]] && command -v nvcc >/dev/null 2>&1; then
  CUDA_MAJOR="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -n1)"
fi
if [[ "${CUDA_MAJOR:-0}" -ge 13 ]]; then
  LLAMA_CUDA="13.5"
elif [[ "${CUDA_MAJOR:-0}" -ge 12 ]]; then
  LLAMA_CUDA="12.8"
elif [[ "$LLAMA_ARCH" == "arm64" ]]; then
  LLAMA_CUDA="13.5"
else
  LLAMA_CUDA="12.8"
fi
echo "[facade] Host driver CUDA major=${CUDA_MAJOR:-unknown}; selecting llama.cpp cuda-${LLAMA_CUDA}-${LLAMA_ARCH}"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo 'CUDA GPU')"
GPU_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 || echo '10.0')"
GPU_MEM_RAW="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo '')"
if [[ -z "${H3_TEXT_ENCODER:-}" ]]; then
  if awk "BEGIN { exit !(${GPU_CAP:-10.0} < 10.0) }"; then
    H3_TEXT_ENCODER="qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
  else
    H3_TEXT_ENCODER="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
  fi
fi
if [[ -z "${H3_COMFY_VRAM_FLAG+x}" ]]; then
  if [[ "$GPU_MEM_RAW" =~ ^[0-9]+$ ]] && [[ "$GPU_MEM_RAW" -lt 64000 ]]; then
    H3_COMFY_VRAM_FLAG=""
  else
    # Unified memory (GB10 reports N/A) and >=64GB GPUs (H200/H100/B200/RTX 6000) keep models pinned in VRAM
    H3_COMFY_VRAM_FLAG="--highvram"
  fi
fi
echo "[facade] Arch=$ARCH ($LLAMA_ARCH) CUDA=$LLAMA_CUDA GPU='$GPU_NAME' sm=${GPU_CAP} text_encoder=$H3_TEXT_ENCODER vram_flag='${H3_COMFY_VRAM_FLAG}'"

# Export provider-injected tokens (HF_TOKEN, CIVITAI_*) from /etc/environment and Vast's environment.sh
set -a
[[ -f /etc/environment ]] && source /etc/environment 2>/dev/null || true
[[ -f /opt/supervisor-scripts/utils/environment.sh ]] && source /opt/supervisor-scripts/utils/environment.sh 2>/dev/null || true
set +a
echo "[facade] Tokens detected: HF_TOKEN=$([[ -n "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ]] && echo yes || echo no), CIVITAI=$([[ -n "${CIVITAI_TOKEN:-}${CIVITAI_API_TOKEN:-}${CIVITAI_API_KEY:-}" ]] && echo yes || echo no)"

echo "[facade] Using Python: $($PY --version)"
mkdir -p "$LORA_DIR" "$PROJECTS_DATA_DIR" "$OUTPUTS_DATA_DIR" /workspace/logs

# One-time non-destructive migration from legacy /workspace/h3_studio_data -> /workspace/h3.user.data
if [[ -d /workspace/h3_studio_data/projects ]] && [[ -z "$(ls -A "$PROJECTS_DATA_DIR" 2>/dev/null)" ]]; then
  echo "[facade] Migrating existing projects into $PROJECTS_DATA_DIR..."
  cp -a /workspace/h3_studio_data/projects/. "$PROJECTS_DATA_DIR/"
fi

# The Windows installer transfers a compact source archive without .git.
# Attach that working tree to GitHub so future `python3 -m manager update`
# commands can perform safe fast-forward updates in place.
if [[ ! -d "$STUDIO_DIR/.git" ]]; then
  echo "[facade] Attaching Studio checkout to GitHub for managed updates..."
  git -C "$STUDIO_DIR" init -b main
  git -C "$STUDIO_DIR" remote add origin https://github.com/compulsivelytouchingmyself/facade-studios.git
  git -C "$STUDIO_DIR" fetch origin main
  git -C "$STUDIO_DIR" reset --mixed origin/main
elif ! git -C "$STUDIO_DIR" remote get-url origin >/dev/null 2>&1; then
  git -C "$STUDIO_DIR" remote add origin https://github.com/compulsivelytouchingmyself/facade-studios.git
fi

# 1. Backend Python dependencies (preserve existing PyTorch cu130!)
"$PIP" install --no-cache-dir -r "$STUDIO_DIR/backend/requirements.txt"
"$PIP" install --no-cache-dir comfy-kitchen || true
# Ensure torchaudio is available (comfyui-minimax-h3-audio-T8 requires it for the upscaler).
if ! "$PY" -c "import torchaudio" >/dev/null 2>&1; then
  if [[ "$LLAMA_ARCH" == "arm64" ]]; then
    echo "[facade] Installing torchaudio for ARM64/GB10..."
    "$PIP" install --no-cache-dir torchaudio \
      || echo "[facade] WARNING: Could not install torchaudio on ARM64/GB10"
  else
    TORCH_SPEC="$("$PY" -c "import torch; v=torch.__version__; base=v.split('+')[0]; cu=v.split('+')[1] if '+' in v else ''; print(f'{base}|{cu}')" 2>/dev/null || echo '')"
    TORCH_BASE="${TORCH_SPEC%%|*}"
    TORCH_CU="${TORCH_SPEC#*|}"
    if [[ -n "$TORCH_BASE" ]]; then
      echo "[facade] Installing matching torchaudio==${TORCH_BASE} (${TORCH_CU:-pypi}) with --no-deps..."
      if [[ -n "$TORCH_CU" ]]; then
        "$PIP" install --no-cache-dir --force-reinstall --no-deps "torchaudio==${TORCH_BASE}" --index-url "https://download.pytorch.org/whl/${TORCH_CU}" \
          || "$PIP" install --no-cache-dir --force-reinstall --no-deps torchaudio --index-url "https://download.pytorch.org/whl/${TORCH_CU}" \
          || "$PIP" install --no-cache-dir --no-deps "torchaudio==${TORCH_BASE}" \
          || "$PIP" install --no-cache-dir --no-deps torchaudio \
          || echo "[facade] WARNING: Could not install torchaudio for torch==${TORCH_BASE}+${TORCH_CU}"
      else
        "$PIP" install --no-cache-dir --force-reinstall --no-deps "torchaudio==${TORCH_BASE}" \
          || "$PIP" install --no-cache-dir --no-deps torchaudio \
          || echo "[facade] WARNING: Could not install matching torchaudio==${TORCH_BASE}"
      fi
    fi
  fi
  if ! "$PY" -c "import torchaudio" >/dev/null 2>&1; then
    echo "[facade] WARNING: torchaudio is still not importable after install; the T8 H3 upscaler node may not register."
  fi
fi

# 2. Headless ComfyUI + H3 custom nodes
if [[ -f "$COMFY_DIR/main.py" ]]; then
  echo "[facade] Reusing existing ComfyUI at $COMFY_DIR"
elif [[ ! -d "$COMFY_DIR" ]] || [[ -z "$(ls -A "$COMFY_DIR" 2>/dev/null)" ]]; then
  echo "[facade] Cloning ComfyUI into $COMFY_DIR..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
else
  echo "[facade] Existing non-empty directory at $COMFY_DIR has no main.py; falling back to /workspace/ComfyUI"
  COMFY_DIR="/workspace/ComfyUI"
  if [[ ! -f "$COMFY_DIR/main.py" ]]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
  fi
fi
if [[ -d "$COMFY_DIR/.git" ]]; then
  CORE_DIRTY="$(git -C "$COMFY_DIR" status --porcelain --untracked-files=no | grep -v '^ D output/_output_images_will_be_put_here$' || true)"
  if [[ -z "$CORE_DIRTY" ]]; then
    echo "[facade] Updating ComfyUI core to stay compatible with current H3 custom nodes..."
    git -C "$COMFY_DIR" pull --ff-only || true
  else
    echo "[facade] WARNING: ComfyUI core has tracked local changes; preserving them and skipping its update."
  fi
fi
"$PIP" install --no-cache-dir -r "$COMFY_DIR/requirements.txt"

CUSTOM_NODES="$COMFY_DIR/custom_nodes"
mkdir -p "$CUSTOM_NODES"

# Wire ComfyUI's h3_studio LoRA folder and output folder directly into the unified user data dir
mkdir -p "$COMFY_DIR/models/loras" "$LORA_DIR" "$OUTPUTS_DATA_DIR"
if [[ -d "$COMFY_DIR/models/loras/h3_studio" ]] && [[ ! -L "$COMFY_DIR/models/loras/h3_studio" ]]; then
  echo "[facade] Moving existing LoRAs into $LORA_DIR..."
  cp -an "$COMFY_DIR/models/loras/h3_studio/." "$LORA_DIR/" || true
  rm -rf "$COMFY_DIR/models/loras/h3_studio"
fi
if [[ -f "$COMFY_DIR/models/loras/LORA_CATALOG.md" ]] && [[ ! -f "$LORA_DIR/LORA_CATALOG.md" ]]; then
  cp -a "$COMFY_DIR/models/loras/LORA_CATALOG.md" "$LORA_DIR/LORA_CATALOG.md"
fi
ln -sfn "$LORA_DIR" "$COMFY_DIR/models/loras/h3_studio"

if [[ -d "$COMFY_DIR/output" ]] && [[ ! -L "$COMFY_DIR/output" ]]; then
  cp -an "$COMFY_DIR/output/." "$OUTPUTS_DATA_DIR/" || true
  rm -rf "$COMFY_DIR/output"
fi
ln -sfn "$OUTPUTS_DATA_DIR" "$COMFY_DIR/output"

clone_node() {
  local url="$1"
  local name="$2"
  if [[ ! -d "$CUSTOM_NODES/$name" ]]; then
    echo "[facade] Installing custom node: $name"
    git clone --depth 1 "$url" "$CUSTOM_NODES/$name" || true
    if [[ -f "$CUSTOM_NODES/$name/requirements.txt" ]]; then
      "$PIP" install --no-cache-dir -r "$CUSTOM_NODES/$name/requirements.txt" || true
    fi
  elif [[ -d "$CUSTOM_NODES/$name/.git" ]]; then
    echo "[facade] Updating custom node: $name"
    if [[ -z "$(git -C "$CUSTOM_NODES/$name" status --porcelain --untracked-files=no)" ]]; then
      git -C "$CUSTOM_NODES/$name" pull --ff-only || true
      if [[ -f "$CUSTOM_NODES/$name/requirements.txt" ]]; then
        "$PIP" install --no-cache-dir -r "$CUSTOM_NODES/$name/requirements.txt" || true
      fi
    else
      echo "[facade] WARNING: $name has tracked local changes; preserving them and skipping its update."
    fi
  fi
}

clone_node "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git" "ComfyUI-VideoHelperSuite"
clone_node "https://github.com/kijai/ComfyUI-KJNodes.git" "ComfyUI-KJNodes"
clone_node "https://github.com/igorls/comfyui-h3-editor.git" "comfyui-h3-editor"
clone_node "https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod.git" "ComfyUI-MiniMaxH3Mod"
clone_node "https://github.com/T8mars/comfyui-minimax-h3-audio-T8.git" "comfyui-minimax-h3-audio-T8"
clone_node "https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder.git" "ComfyUI-Fantastic-MiniMaxH3-PromptBuilder"
clone_node "https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git" "ComfyUI-MiniMaxH3-PrefixStream"
clone_node "https://github.com/rgthree/rgthree-comfy.git" "rgthree-comfy"

# Facade-owned residency policy: keep H3 generation models hot and evict only
# the native prompt-rewriter CLIP after its short idle window.
mkdir -p "$CUSTOM_NODES/facade_residency"
cp "$STUDIO_DIR/container/facade_residency.py" "$CUSTOM_NODES/facade_residency/__init__.py"

# 3. Download arch/GPU-appropriate H3 models (skip if already present to save bandwidth)
echo "[facade] Verifying / downloading exact H3 models..."
"$PY" - "$COMFY_DIR" "$H3_TEXT_ENCODER" "$H3_PROMPT_REWRITER_BACKEND" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

comfy = Path(sys.argv[1])
text_encoder = sys.argv[2]
rewriter_backend = sys.argv[3].strip().lower()
models = [
    ("OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion",
     "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors",
     comfy / "models" / "diffusion_models"),
    ("Comfy-Org/MiniMax-H3",
     f"text_encoders/{text_encoder}",
     comfy / "models" / "text_encoders"),
    ("Kijai/MiniMax-H3-experimental",
     "minimax_h3_video_vae_int8_convrot.safetensors",
     comfy / "models" / "vae"),
    ("Comfy-Org/MiniMax-H3",
     "vae/minimax_h3_audio_vae_fp32.safetensors",
     comfy / "models" / "vae"),
    ("LBH-123-AI/Minimax_h3_latent_Upscaler",
     "minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
     comfy / "models" / "latent_upscale_models"),
]
if rewriter_backend != "llama":
    models.extend([
        ("kozak23/MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-REF2VA-Heretic-ARA_int8_convrot-ComfyUI",
         "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-Heretic-ARA-int8_convrot.safetensors",
         comfy / "models" / "text_encoders"),
        ("kozak23/MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-FL2VA-REF2VA-Heretic-ARA_int8_convrot-ComfyUI",
         "MiniMax-H3-Prompt-Rewriter-Qwen3.5-9B-Ref2VA-Heretic-ARA-int8_convrot.safetensors",
         comfy / "models" / "text_encoders"),
    ])

for repo, filename, target_dir in models:
    target_dir.mkdir(parents=True, exist_ok=True)
    local_name = Path(filename).name
    dest = target_dir / local_name
    if dest.is_file() and dest.stat().st_size > 1024 * 1024:
        print(f"  [cached] {dest}")
        continue
    print(f"  [download] {repo} -> {filename}")
    downloaded = Path(hf_hub_download(repo_id=repo, filename=filename))
    if not dest.exists():
        dest.symlink_to(downloaded)
PY

"$PY" "$STUDIO_DIR/backend/generation_modes.py" "$COMFY_DIR/models"

# 4. Install the local llama.cpp runtime (Creative Expander always uses Gemma 3;
#    the legacy 27B prompt rewriter GGUF is only downloaded when H3_PROMPT_REWRITER_BACKEND=llama).
LLAMA_RELEASE="${LLAMA_RELEASE:-b13572}"
LLAMA_ARCHIVE="${LLAMA_ARCHIVE:-llama-${LLAMA_RELEASE}-bin-ubuntu-cuda-${LLAMA_CUDA}-${LLAMA_ARCH}.tar.gz}"
LLAMA_PARENT="$REWRITER_DIR/runtime/${LLAMA_RELEASE}-cuda-${LLAMA_CUDA}-${LLAMA_ARCH}"
LLAMA_DIR="$LLAMA_PARENT/llama-$LLAMA_RELEASE"
MODEL_DIR="$REWRITER_DIR/models"
mkdir -p "$LLAMA_PARENT" "$MODEL_DIR"

if [[ ! -x "$LLAMA_DIR/llama-server" ]]; then
  echo "[facade] Downloading llama.cpp ${LLAMA_ARCH} CUDA ${LLAMA_CUDA} runtime (${LLAMA_ARCHIVE})..."
  curl -fL --retry 5 --retry-delay 3 \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_RELEASE/$LLAMA_ARCHIVE" \
    -o "$REWRITER_DIR/runtime/$LLAMA_ARCHIVE"
  tar -xzf "$REWRITER_DIR/runtime/$LLAMA_ARCHIVE" -C "$LLAMA_PARENT"
fi
if ! LD_LIBRARY_PATH="$LLAMA_DIR:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" "$LLAMA_DIR/llama-server" --list-devices 2>/dev/null | grep -qi "CUDA"; then
  echo "[facade] WARNING: llama-server did not detect a CUDA GPU device (--list-devices). Prompt enhancing may run on CPU."
fi

echo "[facade] Verifying / downloading llama.cpp prompt models..."
"$PY" - "$MODEL_DIR" "$H3_PROMPT_REWRITER_BACKEND" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

target = Path(sys.argv[1])
rewriter_backend = sys.argv[2].strip().lower()
if rewriter_backend == "llama":
    repo = "pytraveler/MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-GGUF"
    files = [
        "MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf",
        "mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf",
    ]
    for filename in files:
        dest = target / filename
        if dest.is_file() and dest.stat().st_size > 1024 * 1024:
            print(f"  [cached] {dest}")
            continue
        print(f"  [download] {repo} -> {filename}")
        hf_hub_download(repo_id=repo, filename=filename, local_dir=target)

creative_repo = "unsloth/gemma-3-4b-it-GGUF"
creative_file = "gemma-3-4b-it-Q4_K_M.gguf"
creative_dest = target / creative_file
if creative_dest.is_file() and creative_dest.stat().st_size > 1024 * 1024:
    print(f"  [cached] {creative_dest}")
else:
    print(f"  [download] {creative_repo} -> {creative_file}")
    hf_hub_download(repo_id=creative_repo, filename=creative_file, local_dir=target)
PY

# 5. Build React TypeScript frontend via nvm
if [[ -s "/opt/nvm/nvm.sh" ]]; then
  # shellcheck disable=SC1091
  source /opt/nvm/nvm.sh
  if ! command -v node >/dev/null 2>&1; then
    nvm install 20
  fi
fi
echo "[facade] Building React frontend..."
cd "$STUDIO_DIR/frontend"
npm install --no-audit --no-fund
npm run build

# 6. Register supervisor services (auto --highvram for >=64GB & unified-memory GPUs)
if ! command -v supervisorctl >/dev/null 2>&1; then
  echo "[facade] Installing supervisor..."
  apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends supervisor
fi
mkdir -p /etc/supervisor/conf.d /workspace/logs
GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
GPU_COUNT="${GPU_COUNT:-1}"
if [[ ! "$GPU_COUNT" =~ ^[0-9]+$ ]] || [[ "$GPU_COUNT" -lt 1 ]]; then
  GPU_COUNT=1
fi
echo "[facade] Detected $GPU_COUNT GPU(s)"

COMFY_URLS=""
COMFY_PROGRAMS=""
CONF_OUT=""
for ((gi=0; gi<GPU_COUNT; gi++)); do
  PORT=$((8188 + gi))
  PROG_NAME="comfyui-h3"
  if [[ "$GPU_COUNT" -gt 1 ]]; then
    PROG_NAME="comfyui-h3-$gi"
  fi
  COMFY_PROGRAMS="${COMFY_PROGRAMS} ${PROG_NAME}"
  if [[ -z "$COMFY_URLS" ]]; then
    COMFY_URLS="http://127.0.0.1:$PORT"
  else
    COMFY_URLS="${COMFY_URLS},http://127.0.0.1:$PORT"
  fi
  CONF_OUT="${CONF_OUT}
[program:$PROG_NAME]
directory=$COMFY_DIR
command=$PY main.py --listen 127.0.0.1 --port $PORT ${H3_COMFY_VRAM_FLAG} --disable-auto-launch
autostart=true
autorestart=true
stdout_logfile=/workspace/logs/$PROG_NAME.log
stderr_logfile=/workspace/logs/$PROG_NAME.err.log
environment=PYTHONUNBUFFERED=\"1\",CUDA_VISIBLE_DEVICES=\"$gi\"
"
done

cat > /etc/supervisor/conf.d/h3-studio.conf <<EOF
$CONF_OUT
[program:h3-studio]
directory=$STUDIO_DIR/backend
command=/bin/bash -lc 'set -a; [[ -f /etc/environment ]] && source /etc/environment 2>/dev/null || true; [[ -f /opt/supervisor-scripts/utils/environment.sh ]] && source /opt/supervisor-scripts/utils/environment.sh 2>/dev/null || true; set +a; export H3_DATA_ROOT="$DATA_ROOT" H3_LORA_DIR="$LORA_DIR" H3_COMFY_DIR="$COMFY_DIR"; mkdir -p "$LORA_DIR" "$PROJECTS_DATA_DIR" "$OUTPUTS_DATA_DIR"; exec $PY -m uvicorn app:app --host 0.0.0.0 --port 7860'
autostart=true
autorestart=true
stdout_logfile=/workspace/logs/h3-studio.log
stderr_logfile=/workspace/logs/h3-studio.err.log
environment=PYTHONUNBUFFERED="1",H3_COMFY_DIR="$COMFY_DIR",H3_DATA_ROOT="$DATA_ROOT",H3_LORA_DIR="$LORA_DIR",H3_COMFY_URL="http://127.0.0.1:8188",H3_COMFY_URLS="$COMFY_URLS",H3_PROMPT_REWRITER_BACKEND="$H3_PROMPT_REWRITER_BACKEND",H3_PROMPT_REWRITER_IDLE_SEC="${H3_PROMPT_REWRITER_IDLE_SEC:-60}",H3_LLM_BASE_URL="http://127.0.0.1:8001/v1",H3_LLM_MODEL="h3-ref2va-rewriter",H3_CREATIVE_LLM_BASE_URL="http://127.0.0.1:8012/v1",H3_CREATIVE_LLM_MODEL="gemma-3-4b-creative",H3_CREATIVE_MODEL_DIR="$MODEL_DIR",H3_REWRITER_DIR="$REWRITER_DIR",H3_LLAMA_SERVER="$LLAMA_DIR/llama-server",H3_TEXT_ENCODER="$H3_TEXT_ENCODER"
EOF

REWRITER_AUTOSTART="false"
if [[ "$H3_PROMPT_REWRITER_BACKEND" == "llama" ]]; then
  REWRITER_AUTOSTART="true"
fi

cat > /etc/supervisor/conf.d/h3-prompt-rewriter.conf <<EOF
[program:h3-prompt-rewriter]
directory=$LLAMA_DIR
command=$LLAMA_DIR/llama-server --model $MODEL_DIR/MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf --mmproj $MODEL_DIR/mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf --host 127.0.0.1 --port 8001 --alias h3-ref2va-rewriter --ctx-size 32768 --parallel 1 --gpu-layers all --load-mode none --flash-attn on --batch-size 1024 --ubatch-size 256 --cache-type-k q8_0 --cache-type-v q8_0 --jinja
autostart=$REWRITER_AUTOSTART
autorestart=unexpected
startsecs=5
startretries=3
stopsignal=TERM
stopwaitsecs=30
stdout_logfile=/workspace/logs/h3-prompt-rewriter.log
stderr_logfile=/workspace/logs/h3-prompt-rewriter.err.log
environment=LD_LIBRARY_PATH="$LLAMA_DIR:/usr/local/cuda/lib64",CUDA_VISIBLE_DEVICES="0"
[program:h3-creative-expander]
directory=$LLAMA_DIR
command=$LLAMA_DIR/llama-server --model $MODEL_DIR/gemma-3-4b-it-Q4_K_M.gguf --host 127.0.0.1 --port 8012 --alias gemma-3-4b-creative --ctx-size 4096 --parallel 1 --gpu-layers all --flash-attn on
autostart=true
autorestart=unexpected
startsecs=5
startretries=3
stopsignal=TERM
stopwaitsecs=30
stdout_logfile=/workspace/logs/h3-creative-expander.log
stderr_logfile=/workspace/logs/h3-creative-expander.err.log
environment=LD_LIBRARY_PATH="$LLAMA_DIR:/usr/local/cuda/lib64",CUDA_VISIBLE_DEVICES="0"
EOF

if ! pgrep -x supervisord >/dev/null 2>&1 && ! supervisorctl pid >/dev/null 2>&1; then
  supervisord -c /etc/supervisor/supervisord.conf || true
  sleep 1
fi
supervisorctl reread
supervisorctl update
if [[ "$H3_PROMPT_REWRITER_BACKEND" == "llama" ]]; then
  # shellcheck disable=SC2086
  supervisorctl restart h3-prompt-rewriter h3-creative-expander${COMFY_PROGRAMS} h3-studio || supervisorctl start h3-prompt-rewriter h3-creative-expander${COMFY_PROGRAMS} h3-studio
else
  supervisorctl stop h3-prompt-rewriter >/dev/null 2>&1 || true
  # shellcheck disable=SC2086
  supervisorctl restart h3-creative-expander${COMFY_PROGRAMS} h3-studio || supervisorctl start h3-creative-expander${COMFY_PROGRAMS} h3-studio
fi

echo "[facade] Facade Studios is live on port 7860."
