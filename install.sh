#!/usr/bin/env bash
set -Eeuo pipefail

# One-command Linux cloud installer for Facade Studios (ARM64 GB10/DGX Spark & x86_64 H200/H100/B200/RTX).
# Usage on the cloud instance:
#   curl -fsSL https://raw.githubusercontent.com/compulsivelytouchingmyself/facade-studios/main/install.sh | bash

REPO_URL="${FACADE_REPO_URL:-https://github.com/compulsivelytouchingmyself/facade-studios.git}"
BRANCH="${FACADE_BRANCH:-main}"
STUDIO_DIR="${H3_STUDIO_DIR:-/workspace/h3-studio}"

if ! command -v git >/dev/null 2>&1; then
  echo "[facade] FATAL: git is required but not installed." >&2
  exit 1
fi

if [[ -d "$STUDIO_DIR/.git" ]]; then
  echo "[facade] Updating existing checkout in $STUDIO_DIR ($BRANCH)..."
  git -C "$STUDIO_DIR" fetch origin "$BRANCH"
  if [[ -n "$(git -C "$STUDIO_DIR" status --porcelain)" ]]; then
    echo "[facade] WARNING: Local changes detected in $STUDIO_DIR; skipping git pull and using existing files." >&2
  else
    git -C "$STUDIO_DIR" checkout "$BRANCH"
    git -C "$STUDIO_DIR" pull --ff-only origin "$BRANCH"
  fi
elif [[ -e "$STUDIO_DIR" ]]; then
  echo "[facade] Existing directory at $STUDIO_DIR is not a git repo; reusing files."
else
  echo "[facade] Cloning Facade Studios ($BRANCH) into $STUDIO_DIR..."
  mkdir -p "$(dirname "$STUDIO_DIR")"
  git clone --branch "$BRANCH" "$REPO_URL" "$STUDIO_DIR"
fi

SETUP_SCRIPT="$STUDIO_DIR/deploy/remote_setup_gb10.sh"
if [[ ! -f "$SETUP_SCRIPT" ]]; then
  echo "[facade] FATAL: setup script not found at $SETUP_SCRIPT" >&2
  exit 1
fi

sed -i 's/\r$//' "$SETUP_SCRIPT"
chmod +x "$SETUP_SCRIPT"
H3_STUDIO_DIR="$STUDIO_DIR" bash "$SETUP_SCRIPT"

echo ""
echo "[facade] Installation complete."
echo "[facade] Service status: supervisorctl status h3-prompt-rewriter comfyui-h3 h3-studio"
echo "[facade] Health check:   curl -fsS http://127.0.0.1:7860/api/health"
echo "[facade] From your local machine, open a private SSH tunnel and browse to http://127.0.0.1:7860:"
echo "         ssh -N -L 7860:127.0.0.1:7860 -p <PORT> root@<HOST>"
