set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

SKIP_DATA=false
for arg in "$@"; do
    [ "$arg" = "--no-data" ] && SKIP_DATA=true
done

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[info]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[warn]${NC}  $*"; }
error() { echo -e "${RED}[error]${NC} $*"; exit 1; }

echo ""
echo "=========================================================="
echo "  Pose-Conditional DreamBooth V1 — environment setup"
echo "=========================================================="


echo ""
info "Step 0: Storage layout"

if [ -z "${DATA_ROOT:-}" ]; then
    if [ -d /workspace ] && [ -w /workspace ]; then
        DATA_ROOT="/workspace/pcdb-data"
    else
        DATA_ROOT="${REPO_DIR}"
        warn "/workspace not found — storing weights in the repo (container disk)."
        warn "If that disk is small, re-run with DATA_ROOT=/path/to/big/disk."
    fi
fi

link_to_data() {
    local sub="$1"
    local link="${REPO_DIR}/${sub}"
    local target="${DATA_ROOT}/${sub}"

    if [ "${DATA_ROOT}" = "${REPO_DIR}" ]; then
        mkdir -p "${link}"
        return
    fi

    mkdir -p "${target}"
    if [ -e "${link}" ] && [ ! -L "${link}" ]; then
        info "  Migrating existing ${sub}/ → ${target}/"
        cp -an "${link}/." "${target}/" 2>/dev/null || true
        rm -rf "${link}"
    fi
    if [ ! -L "${link}" ]; then
        ln -s "${target}" "${link}"
    fi
    info "  ${sub}/ → ${target}/"
}

info "Weight storage root: ${DATA_ROOT}"
link_to_data "models"
link_to_data ".hf_cache"


export HF_HOME="${REPO_DIR}/.hf_cache"
export HF_HUB_DISABLE_XET=1

# Step 1: Install UV 
echo ""
info "Step 1: uv"

if ! command -v uv &>/dev/null; then
    info "uv not found — installing via the official installer ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Reload PATH so the newly installed uv is found in this shell
    export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
fi
info "uv $(uv --version)"

# Step 2: Creating UV environment
echo ""
info "Step 2: Creating .venv (Python 3.10)"

if [ -d .venv ]; then
    info "Reusing existing .venv"
else
    uv venv --python 3.10 .venv
fi
PYTHON="${REPO_DIR}/.venv/bin/python"
PIP_RUN="uv pip"

info "Python: $("${PYTHON}" --version)"

#  Step 3: install Python dependencies 
echo ""
info "Step 3: Installing Python dependencies from pyproject.toml"
uv sync

info "All packages installed."

#  Step 4: Download the LoRA weights 
echo ""
info "Step 4: Unitree G1 LoRA weights (runs/unitree-lora-v7/)"

LORA_FILE="${REPO_DIR}/runs/unitree-lora-v7/pytorch_lora_weights.safetensors"
LORA_IS_REAL=false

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

    elif command -v git-lfs &>/dev/null || git lfs version &>/dev/null 2>&1; then
        info "Pulling LoRA weights via git lfs ..."
        git lfs install --local 2>/dev/null || true
        git lfs pull --include "runs/unitree-lora-v7/pytorch_lora_weights.safetensors" \
            && LORA_IS_REAL=true \
            || warn "git lfs pull failed — see manual steps below."

    else
        warn "git-lfs is not installed and no LORA_SRC provided."
    fi

fi

if [ "${SKIP_DATA}" = true ]; then
    echo ""
    info "Skipping HF model downloads (--no-data)."
else

# Step 5: SDXL base model 
echo ""
info "Step 5: Downloading SDXL 1.0 base model"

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

echo ""
info "Step 6: Pre-caching runtime HuggingFace weights"
info "  (ControlNet OpenPose, IP-Adapter Plus ViT-H, DWPose, Depth-Anything V2)"

"${PYTHON}" - <<'PYEOF'
from huggingface_hub import snapshot_download

# Download only the files each pipeline actually loads via from_pretrained —
# these repos ship multiple redundant weight variants (fp32+fp16, .bin+.safetensors,
# single-file checkpoints, extra adapters) that would otherwise ~triple the size.
#
#   • OpenPose ControlNet: its DIFFUSERS weights exist ONLY as
#     diffusion_pytorch_model.bin — the *.safetensors here are single-file
#     checkpoints that ControlNetModel.from_pretrained cannot load. Keep the .bin.
#   • Depth ControlNet: from_pretrained(use_safetensors=True) loads the fp32
#     diffusion_pytorch_model.safetensors; the fp16 + .bin copies are unused.
#   • IP-Adapter Plus: only ip-adapter-plus_sdxl_vit-h + the ViT-H encoder
#     (models/image_encoder) are loaded; the ViT-bigG encoder and the other
#     adapter variants are never touched (see _IP_ADAPTER_* in the pipeline).
#
# (repo_id, snapshot_download kwargs, label)
models = [
    ("thibaud/controlnet-openpose-sdxl-1.0",
        {"allow_patterns": ["config.json", "diffusion_pytorch_model.bin"]},
        "OpenPose ControlNet (SDXL)"),
    ("diffusers/controlnet-depth-sdxl-1.0",
        {"allow_patterns": ["config.json", "diffusion_pytorch_model.safetensors"]},
        "Depth ControlNet (SDXL)"),
    ("h94/IP-Adapter",
        {"allow_patterns": ["sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
                            "models/image_encoder/*"]},
        "IP-Adapter Plus (ViT-H)"),
    # DWPose + Annotators are only used by the image→skeleton path
    # (PoseExtractor._try_neural_pose); the run_exp_* scripts never call it, but
    # keep them for the notebook / interactive use. `cleanup.sh --aggressive`
    # removes them if you only run the two production scripts.
    ("yzd-v/DWPose",                          {}, "DWPose detector"),
    ("lllyasviel/Annotators",                 {}, "OpenPose annotators"),
    ("depth-anything/Depth-Anything-V2-Small-hf", {}, "Depth-Anything V2"),
]

for repo_id, kw, label in models:
    print(f"  Caching {label} ...", flush=True)
    snapshot_download(repo_id, **kw)
    print(f"  ✓ {label}", flush=True)

print("\n  All runtime weights cached.")
PYEOF

fi  # end --no-data block

#  Step 7: reclaim disk (remove files the pipeline never loads) 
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
echo "    .venv/                          ← Python 3.10 virtual env (container disk)"
echo "    models/  → ${DATA_ROOT}/models   (SDXL base, on the pod volume)"
echo "    .hf_cache/ → ${DATA_ROOT}/.hf_cache (HF cache: ControlNet, IP-Adapter, …)"
echo "    runs/unitree-lora-v7/          ← G1 LoRA weights (copy/pull manually)"
echo "    data/unitree_v6/               ← G1 identity refs  (add manually)"
echo "    poses/                         ← Pre-built pose maps for the notebook"
echo "    config.yaml                    ← All experiment parameters"
echo ""
echo "  Quick start:"
echo "    source .venv/bin/activate"
echo "    python run_exp_unitree.py"
echo "    python run_exp_unitree_depth.py --pose-ref <path-to-robot-photo.jpg>"
echo "=========================================================="
