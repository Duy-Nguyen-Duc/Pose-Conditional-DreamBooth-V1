#!/usr/bin/env bash
# cleanup.sh — Reclaim disk by deleting files the inference pipeline never loads.
#
# Run this AFTER install_env.sh. It is safe by default: it only removes
# redundant weight variants and download cruft, never the files actually used
# at inference time.
#
# What the pipeline actually needs (and is KEPT):
#   • models/stable-diffusion-xl-base-1.0/  → fp16 safetensors + configs/tokenizers
#       (loaded with variant="fp16", use_safetensors=True)
#   • runs/unitree-lora-v7/pytorch_lora_weights.safetensors  → the LoRA
#   • .hf_cache/  → ControlNet + IP-Adapter + DWPose/DepthAnything snapshots
#
# What is REMOVED (never loaded by from_pretrained(variant="fp16", use_safetensors=True)):
#   • SDXL fp32 components, *.bin duplicates, *.onnx / *.onnx_data exports,
#     single-file checkpoints (sd_xl_base_1.0*.safetensors, offset LoRA), demo *.png
#   • HuggingFace download temp dirs (.cache/) and any *.incomplete partial files
#   • training checkpoints (runs/**/checkpoint-*/)
#   • Python caches (__pycache__/, *.pyc)
#
# Usage:
#   bash cleanup.sh             # delete unused files, report space reclaimed
#   bash cleanup.sh --dry-run   # preview what would be deleted (delete nothing)
#
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

DRY_RUN=false
for arg in "$@"; do [ "$arg" = "--dry-run" ] && DRY_RUN=true; done

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
SDXL="models/stable-diffusion-xl-base-1.0"

echo ""
echo "=========================================================="
echo "  cleanup.sh — removing unused files"
$DRY_RUN && echo "  (DRY RUN — nothing will be deleted)"
echo "=========================================================="

usage_before=$(du -sb . 2>/dev/null | cut -f1)

# ── Collect deletion targets (files and dirs) ────────────────────────────────
declare -a TARGETS=()

# 1. SDXL: keep only *.fp16.safetensors (+ configs/tokenizers/scheduler).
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

if [ ${#TARGETS[@]} -eq 0 ]; then
    echo -e "${GREEN}Nothing to clean — already lean.${NC}"
    exit 0
fi

# ── Report + delete ──────────────────────────────────────────────────────────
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

human() { numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "${1} B"; }
echo "----------------------------------------------------------"
if $DRY_RUN; then
    echo -e "Would reclaim: ${YELLOW}$(human "$freed")${NC}  (${#TARGETS[@]} items)"
    echo "Re-run without --dry-run to delete."
else
    echo -e "Reclaimed: ${GREEN}$(human "$freed")${NC}  (${#TARGETS[@]} items)"
    echo "Repo size: $(du -sh . 2>/dev/null | cut -f1)"
fi
echo "=========================================================="
