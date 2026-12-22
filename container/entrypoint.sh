#!/usr/bin/env bash
set -Eeuo pipefail

FACADE_WORKSPACE="${FACADE_WORKSPACE:-/workspace/facade}"
COMFY_DIR="${H3_COMFY_DIR:-/opt/ComfyUI}"
DATA_ROOT="${H3_DATA_ROOT:-$FACADE_WORKSPACE/data}"
MODEL_ROOT="$FACADE_WORKSPACE/models"
REWRITER_MODELS="$FACADE_WORKSPACE/rewriter-models"

mkdir -p "$FACADE_WORKSPACE" "$DATA_ROOT" "$MODEL_ROOT/loras/h3_studio" "$FACADE_WORKSPACE/logs"

if [[ "${FACADE_SKIP_MODEL_DOWNLOAD:-0}" != "1" ]]; then
  echo "[facade] Hydrating GB10 model volume. Existing files are reused."
  python /opt/facade-studios/container/hydrate_models.py
fi

if [[ ! -L "$COMFY_DIR/models" ]] || [[ "$(readlink -f "$COMFY_DIR/models")" != "$(readlink -f "$MODEL_ROOT")" ]]; then
  rm -rf "$COMFY_DIR/models"
  ln -s "$MODEL_ROOT" "$COMFY_DIR/models"
fi
mkdir -p "$COMFY_DIR/input" "$COMFY_DIR/output" "$COMFY_DIR/temp"

cleanup() {
  trap - TERM INT EXIT
  kill "${LLAMA_PID:-}" "${COMFY_PID:-}" 2>/dev/null || true
  wait "${LLAMA_PID:-}" "${COMFY_PID:-}" 2>/dev/null || true
}
trap cleanup TERM INT EXIT

export LD_LIBRARY_PATH="/opt/h3-rewriter${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
/opt/h3-rewriter/llama-server \
  --model "$REWRITER_MODELS/MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-Q5_K_M.gguf" \
  --mmproj "$REWRITER_MODELS/mmproj-MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA-F16.gguf" \
  --host 127.0.0.1 --port 8001 --alias h3-ref2va-rewriter \
  --ctx-size 32768 --parallel 1 --gpu-layers all --load-mode none \
  --flash-attn on --batch-size 1024 --ubatch-size 256 \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  >"$FACADE_WORKSPACE/logs/prompt-rewriter.log" 2>&1 &
LLAMA_PID=$!

python "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 --highvram --disable-auto-launch \
  >"$FACADE_WORKSPACE/logs/comfyui.log" 2>&1 &
COMFY_PID=$!

cd /opt/facade-studios/backend
exec python -m uvicorn app:app --host 0.0.0.0 --port 7860
