#!/usr/bin/env bash
# install_env.sh — One-shot setup for Pose-Conditional DreamBooth V1
#
# What this does:
#   1.  Install uv (if not already present)
#   2.  Create a uv virtual environment (.venv/, Python 3.10)
#   3.  Install all Python dependencies from pyproject.toml via uv sync
#   4.  Resolve the Unitree G1 LoRA weights (runs/unitree-lora-v7/)
#         — pulls from GitHub LFS if this is a fresh git clone
#         — or copies from a local source you specify with LORA_SRC
#   5.  Download SDXL 1.0 base model  → models/stable-diffusion-xl-base-1.0/
#   6.  Pre-cache runtime HuggingFace weights (ControlNet, IP-Adapter Plus,
#       DWPose, Depth-Anything V2) into .hf_cache/ so first-run is instant
#
# Identity reference images (data/unitree_v6/) are NOT downloaded automatically
# because they are private photos. See the README inside that folder.
#
# Usage:
#   bash install_env.sh                         # full install
#   bash install_env.sh --no-data               # env + LoRA only; skip HF downloads
#   LORA_SRC=/path/to/weights.safetensors \
#     bash install_env.sh                       # copy LoRA from a local path

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

SKIP_DATA=false
for arg in "$@"; do
    [ "$arg" = "--no-data" ] && SKIP_DATA=true
done

# ── colours ──────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[info]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[warn]${NC}  $*"; }
error() { echo -e "${RED}[error]${NC} $*"; exit 1; }

echo ""
echo "=========================================================="
echo "  Pose-Conditional DreamBooth V1 — environment setup"
echo "=========================================================="

# ── Step 1: uv ───────────────────────────────────────────────────────────────
echo ""
info "Step 1: uv"

if ! command -v uv &>/dev/null; then
    info "uv not found — installing via the official installer ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Reload PATH so the newly installed uv is found in this shell
    export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
fi
info "uv $(uv --version)"

# ── Step 2: virtual environment ──────────────────────────────────────────────
echo ""
info "Step 2: Creating .venv (Python 3.10)"

uv venv --python 3.10 .venv
PYTHON="${REPO_DIR}/.venv/bin/python"
PIP_RUN="uv pip"

info "Python: $("${PYTHON}" --version)"

# ── Step 3: install Python dependencies ──────────────────────────────────────
echo ""
info "Step 3: Installing Python dependencies from pyproject.toml"

# uv sync respects [tool.uv.sources] in pyproject.toml, which routes
# torch/torchvision to the CUDA 12.4 wheel index automatically and installs
# the fully-pinned, GPU-verified dependency set.
uv sync

# NOTE: xformers is intentionally NOT installed. It is optional (diffusers uses
# torch SDPA by default), and installing it unpinned drags in a newer torch that
# breaks the pinned cu124 build (-> cuDNN errors). Add a torch-2.6-compatible
# build explicitly if you want it: `uv pip install "xformers==0.0.29.post2"`.

info "All packages installed."

# ── Step 4: LoRA weights ─────────────────────────────────────────────────────
echo ""
info "Step 4: Unitree G1 LoRA weights (runs/unitree-lora-v7/)"

LORA_FILE="${REPO_DIR}/runs/unitree-lora-v7/pytorch_lora_weights.safetensors"
LORA_IS_REAL=false

# Check if the file exists and is a real safetensors (not a Git LFS pointer).
# A Git-LFS pointer is a tiny text file beginning with
# "version https://git-lfs.github.com/spec/v1"; real weights are a >1 MB binary.
if [ -f "${LORA_FILE}" ]; then
    if head -c 100 "${LORA_FILE}" | grep -qi "git-lfs"; then
        warn "LoRA file is a Git LFS pointer (weights not downloaded yet)."
    else
        info "LoRA weights already present and valid."
        LORA_IS_REAL=true
    fi
fi

if [ "${LORA_IS_REAL}" = false ]; then
    # Option A: caller provided LORA_SRC env var
    if [ -n "${LORA_SRC:-}" ] && [ -f "${LORA_SRC}" ]; then
        info "Copying LoRA weights from ${LORA_SRC} ..."
        cp "${LORA_SRC}" "${LORA_FILE}"
        info "Done."
        LORA_IS_REAL=true

    # Option B: try git lfs pull (works if git-lfs is installed and origin is reachable)
    elif command -v git-lfs &>/dev/null || git lfs version &>/dev/null 2>&1; then
        info "Pulling LoRA weights via git lfs ..."
        git lfs install --local 2>/dev/null || true
        git lfs pull --include "runs/unitree-lora-v7/pytorch_lora_weights.safetensors" \
            && LORA_IS_REAL=true \
            || warn "git lfs pull failed — see manual steps below."

    else
        warn "git-lfs is not installed and no LORA_SRC provided."
    fi

    if [ "${LORA_IS_REAL}" = false ]; then
        echo ""
        echo "  ┌─────────────────────────────────────────────────────────────┐"
        echo "  │  Manual step required: obtain the LoRA weights              │"
        echo "  │                                                              │"
        echo "  │  Option 1 — install git-lfs and re-run this script:         │"
        echo "  │    brew install git-lfs    # macOS                          │"
        echo "  │    sudo apt install git-lfs  # Ubuntu                       │"
        echo "  │                                                              │"
        echo "  │  Option 2 — copy the file manually:                         │"
        echo "  │    LORA_SRC=/path/to/pytorch_lora_weights.safetensors \\     │"
        echo "  │      bash install_env.sh                                     │"
        echo "  │                                                              │"
        echo "  │  Target path:                                                │"
        echo "  │    runs/unitree-lora-v7/pytorch_lora_weights.safetensors    │"
        echo "  └─────────────────────────────────────────────────────────────┘"
    fi
fi

if [ "${SKIP_DATA}" = true ]; then
    echo ""
    info "Skipping HF model downloads (--no-data)."
else

# ── Step 5: SDXL base model ──────────────────────────────────────────────────
echo ""
info "Step 5: Downloading SDXL 1.0 base model"

HF_HOME="${REPO_DIR}/.hf_cache"
export HF_HOME

mkdir -p models

if [ -d "models/stable-diffusion-xl-base-1.0/unet" ]; then
    info "SDXL base already present — skipping."
else
    "${PYTHON}" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
print("  Downloading stabilityai/stable-diffusion-xl-base-1.0 (~7 GB) ...")
snapshot_download(
    repo_id="stabilityai/stable-diffusion-xl-base-1.0",
    local_dir="models/stable-diffusion-xl-base-1.0",
    # fp16 safetensors components only (~7 GB). The pipeline loads with
    # variant="fp16", use_safetensors=True — so the fp32 weights, the .bin
    # duplicates, and the single-file checkpoints (~40 GB total) are skipped.
    allow_patterns=["*.json", "*.txt", "*.fp16.safetensors"],
)
print("  Done.")
PYEOF
fi

# ── Step 6: pre-cache runtime weights ────────────────────────────────────────
echo ""
info "Step 6: Pre-caching runtime HuggingFace weights"
info "  (ControlNet OpenPose, IP-Adapter Plus ViT-H, DWPose, Depth-Anything V2)"

"${PYTHON}" - <<'PYEOF'
from huggingface_hub import snapshot_download

models = [
    ("thibaud/controlnet-openpose-sdxl-1.0", None,               "OpenPose ControlNet (SDXL)"),
    ("diffusers/controlnet-depth-sdxl-1.0",  None,               "Depth ControlNet (SDXL)"),
    ("h94/IP-Adapter",                        ["sdxl_models/*",   # IP-Adapter Plus weights
                                               "models/image_encoder/*"],  # ViT-H encoder
                                                                 "IP-Adapter Plus (ViT-H)"),
    ("yzd-v/DWPose",                          None,               "DWPose detector"),
    ("lllyasviel/Annotators",                 None,               "OpenPose annotators"),
    ("depth-anything/Depth-Anything-V2-Small-hf", None,          "Depth-Anything V2"),
]

for repo_id, patterns, label in models:
    print(f"  Caching {label} ...", flush=True)
    kw = {}
    if patterns:
        kw["allow_patterns"] = patterns
    snapshot_download(repo_id, **kw)
    print(f"  ✓ {label}", flush=True)

print("\n  All runtime weights cached.")
PYEOF

fi  # end --no-data block

# ── Step 7: reclaim disk (remove files the pipeline never loads) ──────────────
echo ""
info "Step 7: Cleaning up unused files (fp32/.bin/.onnx variants, partial downloads)"
if [ -f "${REPO_DIR}/cleanup.sh" ]; then
    bash "${REPO_DIR}/cleanup.sh" || warn "cleanup.sh reported an issue (non-fatal)."
else
    warn "cleanup.sh not found — skipping cleanup."
fi

# ── Done ─────────────────────────────────────────────────────────────────────
echo ""
echo "=========================================================="
echo "  Setup complete!"
echo ""
echo "  Activate the environment before running scripts:"
echo "    source .venv/bin/activate"
echo ""
echo "  Directory layout:"
echo "    .venv/                          ← Python 3.10 virtual env"
echo "    models/stable-diffusion-xl-*/  ← SDXL base (downloaded)"
echo "    runs/unitree-lora-v7/          ← G1 LoRA weights (copy/pull manually)"
echo "    data/unitree_v6/               ← G1 identity refs  (add manually)"
echo "    .hf_cache/                     ← HF model cache (ControlNet, IP-Adapter, …)"
echo "    poses/                         ← Pre-built pose maps for the notebook"
echo "    config.yaml                    ← All experiment parameters"
echo ""
echo "  Quick start:"
echo "    source .venv/bin/activate"
echo "    python run_exp_unitree.py"
echo "    python run_exp_unitree_depth.py --pose-ref <path-to-robot-photo.jpg>"
echo "=========================================================="
