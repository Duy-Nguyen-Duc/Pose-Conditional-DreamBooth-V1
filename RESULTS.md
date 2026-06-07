# Results: Domain Adapters → AgiBot-World Domain Adaptation

End-to-end results for reducing domain shift in pose-conditional robot-image generation,
from the original Unitree adapter ablations through training on the
[AgiBot-World](https://github.com/OpenDriveLab/AgiBot-World) dataset and a tuned
cross-embodiment, pose-following generator. Companion to [`ADAPTERS.md`](ADAPTERS.md)
(adapter design) and [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) (the plan this executes).

**Goal.** Generate a specific robot embodiment performing an action that follows another
robot's/person's pose, in the most realistic scene possible.

**Stack.** SDXL + depth-ControlNet + LoRA + IP-Adapter, with three frozen-backbone PEFT
adapters (`virda`, `dapl`, `resadapt`) and, for AgiBot, a fine-tuned `resadapt`.

**Metrics.** CLIP-I and DINO (DINOv2) cosine similarity (subject/scene fidelity, DreamBooth
convention); pose-following = correlation of the re-extracted depth of a generation to its
conditioning depth. Higher = better on all.

---

## 1. Unitree adapter ablations (baseline study)

Four configurations on the original Unitree G1 LoRA stack, identical training data /
hyperparameters (800 steps, lr 1e-4, seed 0) and identical inference seeds:

| experiment | adapter | mechanism |
| --- | --- | --- |
| textual prompt only | `dapl` | learnable domain-context text tokens |
| visual prompt only | `virda` | CNN bias on the conditioning image |
| textual + visual | `dapl`+`virda` | both composed |
| no prompt, zero-conv only | `resadapt` | zero-init 1×1 conv on ControlNet skip-connection residuals |
| original config | none | inference only |

### Fidelity to the real Unitree refs (Δ vs. baseline)

**v1 — default inference scales (LoRA 0.90 / IP 0.72):** all adapters within seed noise
(|Δ| ≤ 0.02 on CLIP-I/DINO). No reliable improvement.

**v2 — more training (2000 steps + augmentation), lowered scales (LoRA 0.60 / IP 0.45):**

| config | CLIP-I Δ | DINO Δ |
| --- | --- | --- |
| textual (dapl) | +0.0018 | +0.0002 |
| visual (virda) | −0.0009 | −0.0054 |
| textual+visual | +0.0033 | +0.0045 |
| **resadapt** | −0.0044 | **+0.0273** (pose 1: **+0.0558**) |

**Takeaway.** Prompt/visual-space adapters are near-null. Only `resadapt` (the
ControlNet→UNet residual path) moves fidelity, and only once the LoRA/IP identity-lock is
loosened. **The actionable domain shift lives in the ControlNet structural prior + UNet
appearance prior** — which a tiny adapter on 14 photos can't overwrite. → motivates training
on real target data.

Artifacts: `outputs/adapter_comparison*/`, `fidelity_metric.py`.

---

## 2. The AgiBot-World dataset

Verified directly from the data (sample episode + `convert_to_lerobot.py` schema):

| property | value |
| --- | --- |
| scale | ~1,003,672 trajectories (~8.3 TB on the OpenDataLab mirror) |
| embodiments | AgiBot G1 humanoid, mobile dual-arm, Aloha, dual Franka |
| cameras | 8 — head `head_color.mp4` (640×480, AV1, 30 fps) + 2 wrist + fisheyes |
| depth | per-frame `head_depth_<idx>.png`, **uint16 metric mm**, index-aligned to head_color |
| proprioception | `proprio_stats.h5` — 14-DoF joints + dual end-effector pose/orientation @30 Hz |
| labels | task name, scene text, per-frame skills (Pick/Pour/Hold/…) |
| calibration | per-episode camera intrinsics/extrinsics (`parameters.tar`) |

### ⚠️ Key finding: the cameras are egocentric

Every camera is mounted on the robot **looking outward at the workspace**. Inspecting the
curated frames (`/workspace/agibot-data/_dataset_montage.png`): each frame shows the
**manipulation scene** (sink, counter, table, objects) with only the robot's **black
grippers/forearms** entering frame. The **torso, head/face, legs, and white-panel body are
never visible**.

**Consequence:** the dataset is excellent for *scene + manipulation + real depth + gripper*
realism, but contains **no signal of the robot's full-body identity**. No training on these
frames can teach the G1's appearance — identity must come from external third-person images.

### 2.1 The specific slice we curated and used

From the AgiBot-World `sample_dataset.tar`, we selectively extracted **3 episodes (one per
task)** of the AgiBot G1 embodiment and curated them into **301 training tuples**
(`/workspace/agibot-data/`). Visualized in `/workspace/agibot-data/_dataset_montage.png`
(rows = the three tasks below).

| task id / episode | task name | scene (from `init_scene_text`) | curated frames |
| --- | --- | --- | --- |
| 392 / 648767 | **Washing bottles** | robot faces a sink; bottle of colored liquid + cup brush on the countertop | 120 |
| 357 / 648751 | **Washing dishes with a dishwasher** | sink / dishwasher kitchen workspace | 120 |
| 362 / 649657 | **Folding shorts** | folding a garment on a surface | 61 |

Each tuple is **`(RGB frame, real depth, caption)`**:

- **RGB** — the `head_color` view (640×480, sampled at ~2 fps, top-60% sharpest kept). Visually:
  an overhead/forward view of the workspace with the robot's **two black grippers/forearms**
  reaching in — no robot body (see §2 finding).
- **Depth** — the matching per-frame `head_depth` PNG (uint16 metric mm), normalized to a
  3-channel 8-bit ControlNet depth map (robust 2–98% percentile, **near = bright**, invalid =
  black). This is *real* sensor depth, not a Depth-Anything approximation.
- **Caption** — auto-built from the task scene text + the per-frame skill label, e.g.:
  > `ohwx robot, a robot pick washing bottles, a robot faces the sink, with a bottle of`
  > `colored liquid on the countertop and a cup brush standing in a storage box on the`
  > `countertop, photorealistic, sharp focus`

These 301 tuples are the entire target-domain training set for Phase 2; the raw videos and the
6.6 GB tar were pruned after extraction (curated footprint ~44 MB).

### 2.2 External references used (identity + pose)

Because the dataset has no full-body robot views, the demo/eval pulled two kinds of images
from the open web (Wikimedia Commons), stored in `/workspace/agibot-data/refs/`:

- **Robot identity (IP-Adapter ref):** one third-person **AgiBot X2** press photo
  (the closest available AgiBot humanoid; the dataset robot is the **G1**), cropped to the body.
- **Action poses (depth conditioning):** three single-person action photos — *watering plants*,
  *sweeping with a broom*, *carrying a cardboard box* — used to test pose-following.

---

## 3. Phases 0–1: access + data pipeline

- **Access:** OpenXLab (gated, CC BY-NC-SA 4.0). Downloaded `sample_dataset.tar` (6.6 GB) +
  `parameters.tar` (calibration); selectively extracted episodes, pruned raw video.
- **Storage reality:** `/workspace` is **~48 GB quota** (not the cluster's 278 TiB). Freed
  16 GB by removing openpose-path models unused by the depth pipeline (Annotators / DWPose /
  OpenPose-ControlNet). Steady-state curated footprint ~44 MB.
- **Pipeline** (`agibot_extract.py`): head_color → frames, exact frame-index pairing with the
  uint16 depth → 3-channel ControlNet-convention depth (near=bright), captions from
  task/skill labels, sharpness curation. **301 curated `(RGB, real-depth, caption)` tuples**
  across 3 tasks (washing bottles / washing dishes / folding shorts).

---

## 4. Phase 2: fine-tune `resadapt` on AgiBot real data

`train_adapter.py` extended with a manifest mode (real depth + per-image captions, LoRA
unloaded since AgiBot ≠ Unitree). Trained `resadapt` (6.5M params) 3000 steps + augmentation
→ `weights/agibot_resadapt.pt`.

**Domain-shift reduction — generations vs. real AgiBot frames (identical seeds, same depth):**

| | CLIP-I | DINO |
| --- | --- | --- |
| baseline (no adapt) | 0.6229 | 0.3795 |
| **AgiBot resadapt** | **0.7409** | **0.5981** |
| **Δ** | **+0.118** | **+0.219** |

An order of magnitude larger than the Unitree adapter Δ — because here the adapter trained on
*real target data* with no identity-LoRA competing. Confirms the Phase-1 thesis: adapting the
conditioning path on real pairs substantially reduces *scene-domain* shift. Grid:
`outputs/agibot_demo/`.

---

## 5. IP-Adapter identity injection (toward the goal)

Re-enabled the IP-Adapter with the **dataset's robot** (an AgiBot humanoid photo) as identity
reference, generating on a **new online action pose** (watering plants, from Wikimedia
Commons) — i.e. the full goal: robot + new action + scene.

**Similarity of generations to the robot reference (IP 0.7):**

| | CLIP-I | DINO |
| --- | --- | --- |
| resadapt (no IP) | 0.6436 | 0.2407 |
| **resadapt + IP-Adapter** | **0.7336** | **0.4803** |
| **Δ** | **+0.090** | **+0.240** |

IP-Adapter **doubled** identity similarity to the robot. Grid: `outputs/agibot_ipadapter/`.

---

## 6. Phases 3–4: tuned final system + evaluation

`agibot_phase34.py` — one pipeline, swept IP-scale × CN-scale over **3 new online action
poses** (watering / sweeping / carrying a box; depth-conditioned), then scored identity
(vs robot ref), realism (vs AgiBot frames), and pose-following.

### Tuning sweep (mean over 3 actions × 2 seeds)

| IP | CN | identity (DINO) | realism (DINO) | pose-follow |
| --- | --- | --- | --- | --- |
| 0.6 | 0.5 | 0.571 | 0.033 | 0.832 |
| 0.6 | 0.7 | 0.488 | 0.041 | **0.927** |
| **0.9** | **0.5** | **0.688** | 0.033 | 0.790 |
| 0.9 | 0.7 | 0.561 | 0.035 | 0.882 |

- **Identity ↑ with IP-scale** (0.49→0.69); **pose-following ↑ with CN-scale** (0.79→0.93) — a
  direct trade-off. Best identity↔pose balance: **IP 0.9 / CN 0.5**.

### Final per-action (IP 0.9 / CN 0.5, mean over seeds)

| action | identity | realism | pose-follow |
| --- | --- | --- | --- |
| watering | 0.690 | 0.063 | 0.732 |
| sweeping | 0.799 | 0.015 | 0.803 |
| carrying box | 0.574 | 0.020 | 0.803 |

Grid: `outputs/agibot_phase34/phase34_final_grid.png` (robot doing each new action).

### Interpretation (and the identity limitation)

1. **Identity is entirely IP-Adapter-driven** — it scales with IP-scale and is uninfluenced by
   the AgiBot fine-tune. This *quantitatively confirms* the egocentric-dataset finding (§2):
   identity can only come from the external reference.
2. **Output is a generic white humanoid, not the specific G1** — the reference is a single,
   off-model AgiBot **X2** press photo. That ceiling is set by the reference, not the method.
3. **Pose-following works** (0.73–0.83): the robot genuinely follows each online pose.
4. **The realism-vs-AgiBot metric is near-zero and not meaningful here** — it compares
   third-person robot-in-scene images against *ego-view sink frames* (a reference mismatch).
   A proper realism score for these would be FID against third-person scenes. Flagged, not
   over-claimed.

---

## 7. Bottom line

- **What works:** the pipeline performs the full goal — a robot following an arbitrary online
  action pose in a coherent scene. The AgiBot fine-tune **measurably reduced scene-domain
  shift** (+0.22 DINO); the IP-Adapter **measurably injects robot identity** (+0.24 DINO).
- **The hard limit:** *faithful, specific G1 identity* is not achievable from this dataset —
  egocentric cameras never show the robot's body. This is a property of the data, not the
  method.
- **The fix (next step):** supply ~10 third-person **AgiBot G1** photos → train a **G1 subject
  LoRA** and/or a multi-image IP-Adapter bank, composed on top of `weights/agibot_resadapt.pt`.
  Everything else is in place.

---

## 8. Artifacts

| path | what |
| --- | --- |
| `weights/agibot_resadapt.pt` | `resadapt` fine-tuned on AgiBot real (RGB, depth) pairs |
| `agibot_extract.py` | AgiBot episode → curated (image, real-depth, caption) tuples |
| `agibot_gen.py` | IP-Adapter-on generation (baseline vs adapted) |
| `agibot_phase34.py` | IP×CN sweep + identity/realism/pose-following eval + final grid |
| `train_adapter.py` | adapter trainer (now with `--manifest`, `--no-lora`, `--augment`) |
| `run_adapter_comparison.py`, `fidelity_metric.py` | Unitree ablation grids + CLIP/DINO metric |
| `/workspace/agibot-data/{frames,depth,cache}` | 301 curated tuples + manifests |
| `/workspace/agibot-data/refs/` | online robot identity ref + 3 action pose images |
| `outputs/adapter_comparison*`, `outputs/agibot_*` | all comparison/demo grids |

**Data sources:** [AgiBot-World](https://github.com/OpenDriveLab/AgiBot-World) (OpenXLab);
action/robot references from Wikimedia Commons.
