# cleanup.sh — Reclaim disk by deleting files the inference pipeline never loads. 
# Run this after install_env.sh to remove redundant/unused weights: bash cleanup.sh or add --aggressive to drop DWPose + Annotators

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

DRY_RUN=false
AGGRESSIVE=false
for arg in "$@"; do
    case "$arg" in
        --dry-run)    DRY_RUN=true ;;
        --aggressive) AGGRESSIVE=true ;;
    esac
done

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
SDXL="models/stable-diffusion-xl-base-1.0"
HUB=".hf_cache/hub"
HF_FREED=0 

human() { numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "${1} B"; }


_rm_blob_and_link() {
    local link="$1"
    [ -e "$link" ] || [ -L "$link" ] || return 0
    local blob sz=0
    blob="$(readlink -f "$link" 2>/dev/null || true)"
    [ -n "$blob" ] && [ -f "$blob" ] && sz=$(du -sb "$blob" 2>/dev/null | cut -f1)
    if $DRY_RUN; then
        echo -e "${YELLOW}would remove${NC}  $(human "${sz:-0}")\t${link}"
    else
        echo -e "${GREEN}removing${NC}     $(human "${sz:-0}")\t${link}"
        rm -f "$link"
        [ -n "$blob" ] && rm -f "$blob"
    fi
    HF_FREED=$((HF_FREED + ${sz:-0}))
}

# Removes matching files/dirs from every snapshot of a cached repo, freeing blobs.
hf_prune() {
    local repo="$1"; shift
    [ -d "${HUB}/${repo}" ] || return 0
    local pat path l
    for pat in "$@"; do
        for path in "${HUB}/${repo}"/snapshots/*/${pat}; do
            [ -e "$path" ] || continue
            if [ -d "$path" ] && [ ! -L "$path" ]; then
                # real subdirectory of symlinks → free each blob, then drop dir
                while IFS= read -r l; do _rm_blob_and_link "$l"; done \
                    < <(find "$path" -type l 2>/dev/null)
                $DRY_RUN || rm -rf "$path"
            else
                _rm_blob_and_link "$path"
            fi
        done
    done
}

hf_drop_repo() {
    local repo="$1" d="${HUB}/${1}" sz=0
    [ -d "$d" ] || return 0
    sz=$(du -sb "$d" 2>/dev/null | cut -f1)
    if $DRY_RUN; then
        echo -e "${YELLOW}would remove${NC}  $(du -sh "$d" 2>/dev/null | cut -f1)\t${d}"
    else
        echo -e "${GREEN}removing${NC}     $(du -sh "$d" 2>/dev/null | cut -f1)\t${d}"
        rm -rf "$d"
    fi
    HF_FREED=$((HF_FREED + ${sz:-0}))
}

echo ""
echo "=========================================================="
echo "  cleanup.sh — removing unused files"
$DRY_RUN && echo "  (DRY RUN — nothing will be deleted)"
echo "=========================================================="

usage_before=$(du -sb . 2>/dev/null | cut -f1)

declare -a TARGETS=()

if [ -d "${SDXL}" ]; then
    while IFS= read -r f; do TARGETS+=("$f"); done < <(
        find "${SDXL}" -type f \( \
            -name "*.bin" -o \
            -name "*.onnx" -o -name "*.onnx_data" -o \
            -name "*.pt" -o -name "*.ckpt" -o \
            -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" -o \
            \( -name "*.safetensors" ! -name "*.fp16.safetensors" \) \
        \) 2>/dev/null
    )
    [ -d "${SDXL}/.cache" ] && TARGETS+=("${SDXL}/.cache")
fi

# 2. Partial / interrupted downloads anywhere in the tree (incl. .hf_cache),
#    excluding the virtualenv and git internals.
while IFS= read -r f; do TARGETS+=("$f"); done < <(
    find . -name "*.incomplete" -not -path "./.venv/*" -not -path "./.git/*" 2>/dev/null)

# 3. Training checkpoints (not needed for inference).
while IFS= read -r d; do TARGETS+=("$d"); done < <(find runs -type d -name "checkpoint-*" 2>/dev/null || true)

# 4. Python caches in OUR source only (never touch .venv / .git).
while IFS= read -r d; do TARGETS+=("$d"); done < <(
    find . -type d -name "__pycache__" -not -path "./.venv/*" -not -path "./.git/*" 2>/dev/null || true)

# ── Report + delete (redundant variants / cruft collected above) ─────────────
freed=0
for t in "${TARGETS[@]}"; do
    [ -e "$t" ] || continue
    sz=$(du -sb "$t" 2>/dev/null | cut -f1 || echo 0)
    freed=$((freed + sz))
    hsz=$(du -sh "$t" 2>/dev/null | cut -f1)
    if $DRY_RUN; then
        echo -e "${YELLOW}would remove${NC}  ${hsz}\t$t"
    else
        echo -e "${GREEN}removing${NC}     ${hsz}\t$t"
        rm -rf "$t"
    fi
done

# ── HuggingFace cache: drop weight variants the run_exp_* scripts never load ──
if [ -d "${HUB}" ]; then
    echo ""
    echo "HuggingFace cache — removing variants the pipeline never loads:"

    hf_prune "models--thibaud--controlnet-openpose-sdxl-1.0" \
        "OpenPoseXL2.safetensors" "control-lora-*.safetensors" "*.png"

    hf_prune "models--diffusers--controlnet-depth-sdxl-1.0" \
        "diffusion_pytorch_model.fp16.safetensors" "*.png"

    hf_prune "models--h94--IP-Adapter" \
        "sdxl_models/image_encoder" \
        "sdxl_models/ip-adapter_sdxl.safetensors" \
        "sdxl_models/ip-adapter_sdxl_vit-h.safetensors" \
        "sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors"
fi


if $AGGRESSIVE && [ -d "${HUB}" ]; then
    echo ""
    echo "Aggressive — removing image→skeleton detectors (DWPose, Annotators):"
    hf_drop_repo "models--yzd-v--DWPose"
    hf_drop_repo "models--lllyasviel--Annotators"
elif [ -d "${HUB}/models--yzd-v--DWPose" ] || [ -d "${HUB}/models--lllyasviel--Annotators" ]; then
    echo ""
    echo "  (DWPose + Annotators kept — pass --aggressive to remove them if you"
    echo "   only run run_exp_unitree.py / run_exp_unitree_depth.py)"
fi

total_freed=$((freed + HF_FREED))
echo "----------------------------------------------------------"
if $DRY_RUN; then
    echo -e "Would reclaim: ${YELLOW}$(human "$total_freed")${NC}"
    echo "Re-run without --dry-run to delete."
else
    if [ "${total_freed}" -eq 0 ]; then
        echo -e "${GREEN}Nothing to clean — already lean.${NC}"
    else
        echo -e "Reclaimed: ${GREEN}$(human "$total_freed")${NC}"
    fi
    echo "Weights on disk: $(du -sh -L "${HUB}" 2>/dev/null | cut -f1 || echo n/a) cache + $(du -sh -L models 2>/dev/null | cut -f1 || echo n/a) models"
fi
echo "=========================================================="
