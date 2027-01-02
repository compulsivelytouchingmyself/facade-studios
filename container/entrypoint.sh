#!/usr/bin/env bash
set -Eeuo pipefail

FACADE_WORKSPACE="${FACADE_WORKSPACE:-/workspace/facade}"
COMFY_DIR="${H3_COMFY_DIR:-/opt/ComfyUI}"
DATA_ROOT="${H3_DATA_ROOT:-/workspace/h3.user.data}"
LORA_DIR="${H3_LORA_DIR:-$DATA_ROOT/lora}"
PROJECTS_DATA_DIR="$DATA_ROOT/projects"
OUTPUTS_DATA_DIR="$DATA_ROOT/outputs"
MODEL_ROOT="$FACADE_WORKSPACE/models"
REWRITER_MODELS="$FACADE_WORKSPACE/rewriter-models"

mkdir -p "$FACADE_WORKSPACE" "$LORA_DIR" "$PROJECTS_DATA_DIR" "$OUTPUTS_DATA_DIR" "$MODEL_ROOT/loras" "$FACADE_WORKSPACE/logs"

# Early hand-built container releases did not carry the Dockerfile's ffmpeg
# layer. Audio uploads appear to finish in the browser, then fail when the
# backend invokes ffprobe. Repair those images in place before serving the UI.
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "[facade] FFmpeg tools are missing; installing the audio/video runtime."
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg
  rm -rf /var/lib/apt/lists/*
fi

# These are Python/extension source directories despite their names. Keep this
# guard close to PID 1 so a malformed image fails visibly instead of serving a
# healthy-looking React shell with H3 permanently offline.
required_comfy_sources=(
  "$COMFY_DIR/comfy/ldm/models/autoencoder.py"
  "$COMFY_DIR/comfy_api/input/__init__.py"
  "$COMFY_DIR/custom_nodes/comfyui-minimax-h3-audio-T8/h3_t8/moback_vendor/moback_core/models/transformer.py"
  "$COMFY_DIR/custom_nodes/rgthree-comfy/web/models/models_info_page.js"
)
for source_file in "${required_comfy_sources[@]}"; do
  if [[ ! -f "$source_file" ]]; then
    echo "[facade] FATAL: container image is missing ComfyUI source: $source_file" >&2
    exit 1
  fi
done

if [[ "${FACADE_SKIP_MODEL_DOWNLOAD:-0}" != "1" ]]; then
  echo "[facade] Hydrating model volume ($(uname -m)). Existing files are reused."
  python /opt/facade-studios/container/hydrate_models.py
  python /opt/facade-studios/backend/generation_modes.py "$MODEL_ROOT"
fi

if [[ ! -L "$COMFY_DIR/models" ]] || [[ "$(readlink -f "$COMFY_DIR/models")" != "$(readlink -f "$MODEL_ROOT")" ]]; then
  rm -rf "$COMFY_DIR/models"
  ln -s "$MODEL_ROOT" "$COMFY_DIR/models"
fi
mkdir -p "$COMFY_DIR/input" "$COMFY_DIR/temp" "$COMFY_DIR/models/loras"
if [[ -d "$MODEL_ROOT/loras/h3_studio" ]] && [[ ! -L "$MODEL_ROOT/loras/h3_studio" ]]; then
  cp -an "$MODEL_ROOT/loras/h3_studio/." "$LORA_DIR/" || true
  rm -rf "$MODEL_ROOT/loras/h3_studio"
fi
ln -sfn "$LORA_DIR" "$MODEL_ROOT/loras/h3_studio"
if [[ -d "$COMFY_DIR/output" ]] && [[ ! -L "$COMFY_DIR/output" ]]; then
  cp -an "$COMFY_DIR/output/." "$OUTPUTS_DATA_DIR/" || true
  rm -rf "$COMFY_DIR/output"
fi
ln -sfn "$OUTPUTS_DATA_DIR" "$COMFY_DIR/output"

cleanup() {
  trap - TERM INT EXIT
  local pids=()
  [[ -n "${LLAMA_PID:-}" ]] && pids+=("$LLAMA_PID")
  [[ -n "${CREATIVE_PID:-}" ]] && pids+=("$CREATIVE_PID")
  [[ -n "${COMFY_PID:-}" ]] && pids+=("$COMFY_PID")
  if ((${#pids[@]} > 0)); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup TERM INT EXIT

export LD_LIBRARY_PATH="/opt/h3-rewriter${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "${H3_PROMPT_REWRITER_BACKEND:-comfy}" == "llama" ]]; then
  /opt/h3-rewriter/llama-server \
    --model "$REWRITER_MODELS/MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf" \
    --mmproj "$REWRITER_MODELS/mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf" \
    --host 127.0.0.1 --port 8001 --alias h3-ref2va-rewriter \
    --ctx-size 32768 --parallel 1 --gpu-layers all --load-mode none \
    --flash-attn on --batch-size 1024 --ubatch-size 256 \
    --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
    >"$FACADE_WORKSPACE/logs/prompt-rewriter.log" 2>&1 &
  LLAMA_PID=$!
fi

export H3_CREATIVE_LLM_BASE_URL="${H3_CREATIVE_LLM_BASE_URL:-http://127.0.0.1:8012/v1}"
export H3_CREATIVE_LLM_MODEL="${H3_CREATIVE_LLM_MODEL:-gemma-3-4b-creative}"
export H3_CREATIVE_MODEL_DIR="${H3_CREATIVE_MODEL_DIR:-$REWRITER_MODELS}"
export H3_REWRITER_DIR="${H3_REWRITER_DIR:-/opt/h3-rewriter}"
export H3_LLAMA_SERVER="${H3_LLAMA_SERVER:-/opt/h3-rewriter/llama-server}"
export H3_PROMPT_REWRITER_IDLE_SEC="${H3_PROMPT_REWRITER_IDLE_SEC:-60}"
export H3_CREATIVE_PID_FILE="${H3_CREATIVE_PID_FILE:-$FACADE_WORKSPACE/creative-expander.pid}"
export H3_CREATIVE_MANAGED=1
/opt/h3-rewriter/llama-server \
  --model "$REWRITER_MODELS/gemma-3-4b-it-Q4_K_M.gguf" \
  --host 127.0.0.1 --port 8012 --alias gemma-3-4b-creative \
  --ctx-size 4096 --parallel 1 --gpu-layers all --flash-attn on \
  >"$FACADE_WORKSPACE/logs/creative-expander.log" 2>&1 &
CREATIVE_PID=$!
printf '%s' "$CREATIVE_PID" > "$H3_CREATIVE_PID_FILE"

if [[ -z "${H3_COMFY_VRAM_FLAG+x}" ]]; then
  gpu_mem_raw="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo '')"
  if [[ "$gpu_mem_raw" =~ ^[0-9]+$ ]] && [[ "$gpu_mem_raw" -lt 64000 ]]; then
    H3_COMFY_VRAM_FLAG=""
  else
    H3_COMFY_VRAM_FLAG="--highvram"
  fi
fi

# shellcheck disable=SC2086
python "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 ${H3_COMFY_VRAM_FLAG} --disable-auto-launch \
  >"$FACADE_WORKSPACE/logs/comfyui.log" 2>&1 &
COMFY_PID=$!

echo "[facade] Waiting for ComfyUI/H3 on 127.0.0.1:8188 ..."
comfy_ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$COMFY_PID" 2>/dev/null; then
    echo "[facade] FATAL: ComfyUI exited during startup." >&2
    tail -200 "$FACADE_WORKSPACE/logs/comfyui.log" >&2 || true
    exit 1
  fi
  if python - 2>/dev/null <<'PY'
import json
import urllib.request

required = {
    "MiniMaxH3SigmaShift",
    "MiniMaxH3ReferenceToVideo",
    "EmptyMiniMaxH3LatentAV",
    "MiniMaxH3AddGuide",
    "MiniMaxH3LatentUpscale2DT8",
}
with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as response:
    json.load(response)
for node in required:
    with urllib.request.urlopen(f"http://127.0.0.1:8188/object_info/{node}", timeout=2) as response:
        if node not in json.load(response):
            raise RuntimeError(f"H3 node was not registered: {node}")
PY
  then
    comfy_ready=1
    break
  fi
  sleep 1
done
if [[ "$comfy_ready" != "1" ]]; then
  echo "[facade] FATAL: ComfyUI/H3 did not become ready within 180 seconds." >&2
  tail -200 "$FACADE_WORKSPACE/logs/comfyui.log" >&2 || true
  exit 1
fi
echo "[facade] ComfyUI/H3 is ready."

cd /opt/facade-studios/backend
exec python -m uvicorn app:app --host 0.0.0.0 --port 7860
