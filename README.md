# Pose-Conditional DreamBooth — Unitree G1

Generate the **Unitree G1 humanoid robot** in arbitrary poses by combining a
DreamBooth **LoRA** (subject identity) with **ControlNet** (body pose) on SDXL,
plus an **IP-Adapter** identity anchor. Pose can be driven by an OpenPose
skeleton or — for robot reference photos where skeleton detectors fail — by a
**Depth** map (DepthAnything V2 → Depth ControlNet).

---

## Reproducing our environment

The dependency set below is **fully pinned and GPU-verified** (validated
end-to-end on an NVIDIA RTX A6000). Reproduction is one command.

### Prerequisites
| Requirement | Detail |
|---|---|
| **GPU** | NVIDIA, **≥ 16 GB VRAM** recommended (SDXL + ControlNet + IP-Adapter ≈ 10–14 GB at 1024²). |
| **Driver / CUDA** | Driver must support **CUDA ≥ 12.4** (`nvidia-smi` shows "CUDA Version: 12.4"+). We pin the **cu124** PyTorch build. |
| **Compute capability** | **Ampere or newer** (A100/A6000/RTX 30·40, L4, …) for native **bf16**. On older cards (T4/V100) see *Non-Ampere GPUs* below. |
| **OS / tooling** | Linux, `git`, **`git-lfs`** (for the LoRA weights), `curl`. |

### One-shot install (recommended)
```bash
git clone <this-repo> && cd Pose-Conditional-DreamBooth-V1
bash install_env.sh
source .venv/bin/activate
```
`install_env.sh` will: install **uv** → create `.venv` (Python 3.10) →
`uv sync` the pinned deps → `git lfs pull` the LoRA → download SDXL +
runtime weights (ControlNet, IP-Adapter Plus ViT-H, DWPose, DepthAnything V2)
into `.hf_cache/`.

> Env-only (skip the multi-GB model downloads): `bash install_env.sh --no-data`

`install_env.sh` finishes by running **`cleanup.sh`** automatically (Step 7).

### Reference images (`download_ref_images.sh`)
Downloads the experiment reference images into two folders under `data/`:
```bash
bash download_ref_images.sh
```
| Folder | Contents |
|---|---|
| `data/unitree_g1_ref_images/` | 14 Unitree G1 photos — identity references for the IP-Adapter |
| `data/helix_02_ref_poses_images/` | 2 robot pose references used as depth sources in the DepthAnything experiments (`cleaning_pose_youtube`, `figure03_pose`) |

Safe to re-run (existing files are skipped); extensions are auto-detected from
content. Some links are Google CDN thumbnails that may expire over time — replace
any dead URL in the script's `UNITREE_G1` / `HELIX_POSES` arrays.

### Reclaiming disk (`cleanup.sh`)
HuggingFace pulls redundant weight variants the pipeline never loads (SDXL fp32
components, `.bin` duplicates, ONNX exports, single-file checkpoints) plus any
interrupted-download `.incomplete` files. `cleanup.sh` removes them safely —
the pipeline loads SDXL with `variant="fp16", use_safetensors=True`, so only the
**fp16 safetensors** (~7 GB) are needed, not the full ~46 GB snapshot.
```bash
bash cleanup.sh --dry-run   # preview what would be deleted
bash cleanup.sh             # delete unused files, report space reclaimed
```
It keeps the fp16 SDXL weights, the LoRA, and the runtime model cache; it removes
fp32/`.bin`/`.onnx`/checkpoint files, `*.incomplete` partials, training
checkpoints (`runs/**/checkpoint-*`), and our `__pycache__`.

> **Disk:** budget ~**40–50 GB free** for this project (`.venv` ~9 GB, SDXL fp16
> ~7 GB, runtime weights ~15 GB). On a quota-limited volume, run `cleanup.sh`
> after install to stay lean.

### Manual install (equivalent)
```bash
# 1. uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. venv + pinned deps (uv reads pyproject.toml: cu124 torch + exact pins)
uv venv --python 3.10 .venv
source .venv/bin/activate
uv sync                       # installs the locked, pinned set

# 3. LoRA weights (Git-LFS) and model weights
git lfs install && git lfs pull --include "runs/unitree-lora-v7/pytorch_lora_weights.safetensors"
#   SDXL + runtime weights are fetched on first run, or pre-cache them:
#   bash install_env.sh        # (steps 5–6 only, if deps already installed)
```

> ⚠️ Do **not** `pip install` from the raw `pyproject` with the default index —
> torch must come from the **cu124** wheel index. `uv sync` handles this via
> `[tool.uv.sources]`. With plain pip use:
> `pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`
> then `pip install` the rest.

### Pinned versions (verified working)
| Package | Version | | Package | Version |
|---|---|---|---|---|
| python | 3.10 | | controlnet-aux | 0.0.10 |
| **torch** | **2.6.0+cu124** | | safetensors | 0.8.0rc0 |
| torchvision | 0.21.0+cu124 | | huggingface-hub | 0.36.2 |
| **diffusers** | **git @ `037efdae`** (0.39.0.dev0) | | hf-transfer | 0.1.9 |
| **transformers** | **4.57.6** (must be `<5`) | | numpy | 2.2.6 |
| tokenizers | 0.22.2 | | opencv-python | 4.13.0.92 |
| accelerate | 1.13.0 | | pillow | 12.2.0 |
| peft | 0.19.1 | | bitsandbytes | 0.49.2 |

**Two load-bearing pins** (do not loosen):
- **torch from cu124** — torch 2.6.0 doesn't exist on the cu121 index; the
  default PyPI build is too new for many drivers.
- **transformers < 5** — transformers 5.x flattened the CLIP module tree, which
  breaks `load_lora_weights` for the v7 LoRA (`IndexError` in rank-matching).

### Verify the install
```bash
source .venv/bin/activate
python -c "import torch, diffusers, transformers; \
print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); \
print('diffusers', diffusers.__version__, '| transformers', transformers.__version__)"
# expect: torch 2.6.0+cu124 cuda True | diffusers 0.39.0.dev0 | transformers 4.57.6
```

### Non-Ampere GPUs (T4 / V100 / RTX 20xx)
These lack native bf16. Run the scripts with fp16 instead — set
`DTYPE=float16` (the scripts read it) or edit the `torch_dtype` in
`pose_conditioned_dreambooth.py`. Expect higher VRAM use and slower steps.

---

## Quick start
```bash
source .venv/bin/activate
python run_exp_unitree.py                                   # OpenPose-driven poses
python run_exp_unitree_depth.py --pose-ref path/to/robot.jpg  # Depth-driven (DepthAnything)
# or open demo_explore.ipynb (kernel: .venv)
```

## Layout
```
.venv/                         Python 3.10 virtual env (pinned deps)
pyproject.toml                 pinned dependency spec (source of truth)
install_env.sh                 one-shot installer
models/stable-diffusion-xl-*/  SDXL base (downloaded)
runs/unitree-lora-v7/          G1 LoRA weights (Git-LFS)
data/unitree_g1_ref_images/    14 Unitree G1 identity refs   (bash download_ref_images.sh)
data/helix_02_ref_poses_images/ 2 robot pose refs for Depth   (bash download_ref_images.sh)
.hf_cache/                     HF model cache (ControlNet, IP-Adapter, DepthAnything)
poses/                         pre-built pose maps
config.yaml                    experiment parameters
```

## Notes
- **Identity references** (`data/unitree_v6/`) are private photos and are *not*
  downloaded automatically — add your own G1 reference images there for the
  IP-Adapter identity anchor. Without them, generation falls back to LoRA-only identity.
- First run downloads ~10 GB of model weights into `.hf_cache/` (cached after).
