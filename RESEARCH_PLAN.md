# Reducing Domain Shift for Robot-Embodiment Image Generation

**Goal.** Generate a photorealistic image of a *specific* robot embodiment (e.g. a robot
from [AgiBot-World](https://github.com/OpenDriveLab/AgiBot-World)) **performing an action
that follows another robot's pose**, in **the most realistic scene possible**.

This document (1) plans how to leverage a large real-robot dataset with the **current
stack** (SDXL + depth-ControlNet + IP-Adapter + LoRA + the `resadapt` adapter), and
(2) researches and ranks **methods to reduce the domain discrepancy** beyond what the
current frozen-backbone adapters can achieve. It ends with a **phased execution TODO**.

---

## 0. TL;DR

- Our adapter experiments (see [`ADAPTERS.md`](ADAPTERS.md) and the v1/v2 fidelity runs)
  showed that **tiny frozen-backbone prompt/visual adapters (`dapl`, `virda`) barely move
  fidelity**, and only `resadapt` (modulating ControlNet's skip-connection residuals) gave
  a measurable, *visible* gain — and only after we **loosened the LoRA/IP identity lock**
  (DINO **+0.027** combined, **+0.056** on pose 1 at LoRA 0.60 / IP 0.45).
- **Diagnosis:** the residual domain shift lives in two frozen priors — ControlNet's
  **human-geometry structural prior** and the UNet's **appearance prior** — that 14 photos
  and a ~6.5M-param adapter cannot overwrite.
- **The lever:** AgiBot-World supplies what we lacked — **thousands–millions of real frames
  of the target embodiment**, with **aligned RGB-D depth (free ControlNet conditioning)**
  and **proprioceptive joint/end-effector poses (a real robot skeleton, not a human one)**.
  This flips us from "freeze everything, tiny adapter" to "**adapt the heavy priors with
  real target data**."
- **Plan:** Part 1 trains the *current* pipeline on curated AgiBot frames (subject LoRA +
  IP-Adapter bank + ControlNet fine-tuned on *real* depth + scaled `resadapt`). Part 2
  layers in stronger discrepancy-reduction methods (robot-specific pose conditioning from
  proprioception, cross-embodiment pose retargeting, and a distribution-alignment / realism
  objective that directly optimizes the DINO/FID metrics we care about).

---

## 1. What the adapter experiments told us (motivation)

| Finding | Evidence | Implication for this plan |
|---|---|---|
| Prompt-space (`dapl`) and input-space (`virda`) adapters are near-null on fidelity | CLIP-I/DINO Δ within seed noise across both poses, v1 & v2 | Don't invest in text/visual-prompt adapters; they don't address the structural prior |
| `resadapt` (ControlNet residual modulation) is the only adapter that helps | DINO **+0.027** combined, **+0.056** pose 1, and visibly different at lowered scales | The **ControlNet→UNet conditioning path is the right place to intervene** — scale it up with real data |
| Help only appears when LoRA/IP scales are lowered | v1 (0.90/0.72) ≈ null; v2 (0.60/0.45) shows the gain | The frozen identity lock *masks* adaptation; with real data we should **adapt** identity, not just dial it down |
| Absolute fidelity dropped when we lowered scales | baseline DINO 0.66 → 0.62 | Lowering scales is a crutch; the real fix is **fine-tuning the priors on target data** |

**Conclusion:** the experiments were a *mechanism* verification on a tiny dataset. To
actually reduce domain shift we need (a) **more real target data** and (b) **to adapt the
components that hold the wrong prior** — exactly what AgiBot-World enables.

---

## 2. The dataset: AgiBot-World — why it is the right lever

From the [project page](https://agibot-world.com/), the
[Colosseo paper](https://arxiv.org/html/2503.06669v2), and the
[HuggingFace cards](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta):

| Property | Value | How we use it |
|---|---|---|
| Scale | ~1,003,672 trajectories (Beta ~43.8 TB); ~92,214 (Alpha ~8.5 TB) | Abundant real frames → fine-tune heavy priors, not just a tiny adapter |
| Embodiments | 100 robots: **AgiBot G1 humanoid**, mobile dual-arm, AgileX Cobot Magic (Aloha), dual Franka | Pick **one target embodiment**; filter to it |
| Cameras | **8**: front **RGB-D** + 3 fisheye, per-end-effector RGB-D/fisheye, 2 rear fisheye | Front RGB-D gives **aligned (RGB, depth) pairs for free** |
| Depth | Saved as **PNG**, per camera | Direct ControlNet conditioning — no Depth-Anything approximation |
| Proprioception | Joint + end-effector positions @ **30 Hz** (`proprio_stats.h5`) | **Real robot pose** → robot-specific skeleton/pose maps (replaces human OpenPose) |
| Language / tasks | Task Catalog with end-effector types + action-text descriptions | Free **text prompts** aligned to each clip |
| Format | **LeRobot v2.0 / v2.1** | Standard loaders; frame/episode indexing |

### ⚠️ The one hard constraint: ego-centric cameras

AgiBot's cameras are **mostly ego-centric** (head + wrist), so the **robot's own body is
rarely fully visible** in-frame. This splits the dataset's value:

- **Rich in:** real **scenes, lighting, objects, tables, manipulation context**, and the
  robot's **own hands / arms / end-effectors** (visible in wrist + head cams) — i.e. exactly
  the "**most realistic scene**" half of the goal, plus close-up embodiment detail.
- **Sparse in:** **third-person full-robot** shots needed for whole-body identity.

**Mitigations** (decide in Phase 1 after inspecting the data):
1. Use **any rear/exterior fisheye** views or multi-robot-collaboration clips where a *second*
   robot is visible third-person.
2. Supplement full-body identity with a small **third-person reference bank** (product/web
   shots of the same embodiment) for the IP-Adapter / subject LoRA, while using AgiBot for
   **scene realism + hand/arm fidelity + real depth + real pose**.
3. Re-scope toward the dataset's strength: **upper-body / manipulation-centric** framings
   (which is what our wipe/table prompts already are), where ego-visible arms dominate.

---

## 3. Data pipeline: AgiBot-World → training tuples

Target tuple per sample: **`(image, depth, robot_pose_map, text, identity_refs)`**.

1. **Access & subset** — download the Alpha subset first (~8.5 TB; or a task-filtered slice
   via HuggingFace `datasets`/`huggingface_hub`); restrict to **one embodiment** and a few
   task types whose framing shows the robot's arms/objects clearly.
2. **Frame extraction** — decode the front (and wrist) camera videos to frames; sample at
   ~1–2 fps to decorrelate; **curate** by sharpness (variance-of-Laplacian), exposure, and
   robot/hand visibility (a quick detector or proprio-gated heuristic).
3. **Depth** — read the **aligned depth PNGs** for the chosen camera; normalize to the
   ControlNet depth convention (this repo's `PoseExtractor.depth_from_image` output range).
   *This is the key upgrade over the current pipeline, which approximates depth with
   Depth-Anything.*
4. **Robot pose maps** — from `proprio_stats.h5` joint/EE positions + the embodiment **URDF**
   + camera extrinsics/intrinsics, **project the robot kinematic tree into image space** to
   render a **robot-specific skeleton/pose map**. This is the principled replacement for the
   human OpenPose skeleton that injects the wrong prior.
5. **Text** — use the Task Catalog action descriptions as prompts (+ a rare subject token for
   the LoRA, e.g. `ohwx robot`).
6. **Identity bank** — crop the best robot-visible frames (+ optional third-person web refs)
   into an IP-Adapter reference set; precompute and cache embeddings.
7. **Cache** — mirror this repo's `weights/cond_cache/` pattern: store extracted
   depth/pose/text/embeddings to disk so all training runs share identical, reproducible
   conditioning.

---

## 4. Part 1 — Train the CURRENT method (ControlNet + IP-Adapter + SDXL + LoRA)

Reuse this repo's stack and harness; swap the 14-photo regime for curated AgiBot data.
Train each component **with real target data**, from cheapest to heaviest:

| Step | Component | What we do | Repo touchpoint |
|---|---|---|---|
| 1.1 | **Subject LoRA** | DreamBooth-train a rank 32–64 LoRA on curated target frames with a rare token + **prior-preservation** (generic "robot" class images) to avoid language drift/overfit | replaces `weights/unitree-lora.safetensors`; same loader |
| 1.2 | **IP-Adapter bank** | Use a curated **reference bank** (not 5 images); **mean** subject embedding (DreamTuner-style) for stable identity | `PoseDreamBoothPipeline` IP-Adapter path |
| 1.3 | **ControlNet on real depth** | **Fine-tune the depth-ControlNet encoder copy** on real **(frame, aligned-depth)** pairs from RGB-D — directly overwrites the human-geometry prior | new train script; structural fix |
| 1.4 | **`resadapt` at scale** | Retrain `resadapt` (or a bottleneck variant) on **thousands** of real pairs instead of 14; it now has real signal to learn | `train_adapter.py --adapter resadapt --augment` + AgiBot loader |
| 1.5 | **Integrate + evaluate** | Same inference pipeline; run the **CLIP-I/DINO/FID** harness (`fidelity_metric.py`) vs held-out real AgiBot frames | `run_adapter_comparison.py`, `fidelity_metric.py` |

**Why this already reduces domain shift:** steps 1.1–1.3 adapt the *appearance* and the
*structural* priors with real target data — the two sources the experiments identified —
rather than nudging them with a frozen adapter. Step 1.3 (real-depth ControlNet tuning)
is the highest-leverage single change.

**Decision to make early:** **LoRA vs. partial UNet fine-tune.** With ~10⁴–10⁵ curated
frames, a light **DreamBooth-LoRA** is the safe default; only escalate to partial UNet
fine-tuning if identity/scene realism plateaus (Part 2, Tier C).

---

## 5. Part 2 — Research: methods to reduce the domain discrepancy (ranked)

Tiered by **expected payoff ÷ effort**. Tiers A–B are the backbone; C–D are escalations
if fidelity/realism plateaus; E composes them into the final system.

### Tier A — Data-centric (highest leverage, do first)
- **A1. Real-depth ControlNet fine-tuning.** Train on RGB-D pairs so structure matches the
  target, not humans. Closest prior art: few-shot ControlNet encoder tuning that preserves SD
  generation while adapting layout ([DreamTuner](https://arxiv.org/pdf/2312.13691),
  [LearnOpenCV ControlNet](https://learnopencv.com/controlnet/)).
- **A2. Proprioception → robot-specific pose conditioning.** Render the target's own kinematic
  skeleton from joint/EE states + URDF + calibration. Removes the human-skeleton prior at the
  source instead of correcting it downstream.
- **A3. Large-scale DreamBooth/LoRA** on curated frames for appearance + scene statistics.

### Tier B — Conditioning-space adaptation (our `resadapt` family, scaled)
- **B1. `resadapt`-XL / bottleneck.** Same zero-conv-on-residuals idea, trained on real pairs;
  try a parameter-cheap bottleneck (≈10⁵ params) and a larger variant; compare.
- **B2. Train/fine-tune a ControlNet for the embodiment** end-to-end (heavier than B1, stronger
  than A1's encoder-only tuning).
- **B3. Cross-embodiment pose retargeting.** Map a *source* robot's pose → *target* robot's
  feasible pose before conditioning. Depth-driven, object-agnostic pose-preserving generation
  is demonstrated by [Skip-and-Play](https://arxiv.org/pdf/2409.02653); we add a learned
  retarget using target proprio statistics.

### Tier C — Identity / appearance fidelity
- **C1. Subject encoder** (coarse→fine identity) with a frozen depth ControlNet
  ([DreamTuner](https://arxiv.org/pdf/2312.13691),
  [BLIP-Diffusion](https://arxiv.org/pdf/2305.14720)) — stronger and more data-efficient than
  IP-Adapter alone.
- **C2. Orthogonal Finetuning (OFT)** for stable identity injection that preserves SD quality
  ([OFT](https://wyliu.com/papers/OFT_v3.pdf)) — hedge against DreamBooth degrading the model.
- **C3. Partial UNet fine-tune** (decoder/cross-attn only) if LoRA plateaus.

### Tier D — Distribution-alignment objectives (optimize the metric directly)
- **D1. Feature-distribution alignment.** Add an **MMD / adversarial** loss between generated
  and real target frames in **DINO/CLIP feature space** — directly pushes the very metric our
  harness reports, beyond pixel reconstruction.
- **D2. Realism discriminator (GAN-style).** A patch discriminator on real-vs-generated frames
  to sharpen the "**most realistic scene**" objective. Related synthetic→real DA:
  [Style Transfer DA](https://arxiv.org/html/2505.16360v1),
  [HumanLDM domain adaptation](https://ivpg.github.io/humanLDM/).

### Tier E — Final-goal system (compose the above)
**Cross-embodiment, pose-following, realistic-scene generator:**
1. **Pose source** — extract pose from *another robot's* image (depth and/or skeleton).
2. **Retarget** (B3) — map to the target embodiment's feasible pose.
3. **Structure** — target-adapted ControlNet (A1/B2) consumes the retargeted depth/pose.
4. **Identity** — subject LoRA (A3) + IP-Adapter bank (1.2) and/or subject encoder (C1).
5. **Scene realism** — UNet adapted on AgiBot frames (A3/C3) + optional realism loss (D2).
6. **Generate** with this repo's inference path.

---

## 6. Evaluation protocol

Reuse and extend `fidelity_metric.py`:

- **Subject fidelity** — CLIP-I + **DINO** cosine to a held-out target-robot reference set
  (our existing harness; DINO weighted highest for identity).
- **Scene realism** — **FID / KID** of generated images vs held-out **real AgiBot frames**
  (the dataset is the ground-truth realism distribution).
- **Pose-following accuracy** — re-extract pose/depth from the generated image and compare to
  the conditioning (IoU / keypoint error) — does the target actually follow the source pose?
- **Robot-cropped scoring** — run fidelity on a detector crop to remove background bias
  (flagged as a limitation in the current metric).
- **Ablations** — baseline → +real-depth ControlNet → +subject LoRA → +`resadapt`-XL →
  +retarget → +realism loss, each measured, so we attribute the gain.
- **Human eval** — small A/B on identity + realism + pose-faithfulness for the final system.

---

## 7. Risks & mitigations

| Risk | Mitigation |
|---|---|
| **Ego-view → few full-robot shots** (§2) | Third-person reference bank for identity; use AgiBot for scene/depth/pose/hands; re-scope to upper-body framings |
| Dataset scale (TBs) | Start with Alpha / task-filtered slice; stream via HuggingFace; cache only curated tuples |
| URDF + camera calibration needed for pose maps (A2) | If calibration is unavailable, fall back to **real RGB-D depth** conditioning (A1) which needs no projection |
| DreamBooth degrades SD quality / language drift | Prior-preservation; OFT (C2); LoRA before full fine-tune |
| Reconstruction loss ≠ perceptual quality (seen in our runs) | Add distribution-alignment / realism loss (D1/D2); evaluate with FID + DINO, not loss |
| Compute (full ControlNet / UNet tuning) | Tiered plan: exhaust A/B (cheap) before C/D; bf16 + grad checkpointing as in `train_adapter.py` |

---

## 8. Execution TODO

### Phase 0 — Access & exploration
- [ ] Get AgiBot-World access; download **Alpha** (or a task-filtered slice); confirm license/usage.
- [ ] Inspect one embodiment: camera coverage, **how often the full robot is visible**, depth quality, `proprio_stats.h5` schema, Task Catalog text. **Decide identity-source strategy** (§2 mitigations).

### Phase 1 — Data pipeline (§3)
- [ ] Frame extraction + curation (sharpness / visibility filters); pick target embodiment + task subset.
- [ ] Load and normalize **real depth PNGs** to the ControlNet convention.
- [ ] Build **robot pose maps** from proprio + URDF + calibration (or mark A2 deferred if calibration missing).
- [ ] Assemble **text prompts** (Task Catalog) and the **identity reference bank**.
- [ ] Cache all tuples (mirror `weights/cond_cache/` pattern) for reproducible, shared conditioning.

### Phase 2 — Part 1: current method on the dataset (§4)
- [ ] 1.1 DreamBooth **subject LoRA** (+ prior preservation) on curated frames.
- [ ] 1.2 **IP-Adapter bank** with mean subject embedding.
- [ ] 1.3 **Fine-tune depth-ControlNet** on real (frame, depth) pairs. *(highest-leverage single change)*
- [ ] 1.4 Retrain **`resadapt`** on thousands of real pairs (`--augment`).
- [ ] 1.5 Integrate + run **CLIP-I/DINO/FID** harness vs held-out real frames; ablate each component.

### Phase 3 — Part 2 escalations (§5), gated on Phase-2 metrics
- [ ] A2 proprioception → robot-specific pose conditioning (if not done in Phase 1).
- [ ] B1 `resadapt`-XL / bottleneck variants; B2 full ControlNet fine-tune; compare.
- [ ] B3 **cross-embodiment pose retargeting** (source robot → target feasible pose).
- [ ] C1 subject encoder and/or C2 Orthogonal Finetuning if identity plateaus.
- [ ] D1 feature-distribution alignment (DINO/CLIP-space) and/or D2 realism discriminator.

### Phase 4 — Final system (§5 Tier E) + evaluation (§6)
- [ ] Assemble cross-embodiment, pose-following, realistic-scene generator.
- [ ] Full ablation table + pose-following accuracy + robot-cropped scoring + human A/B.
- [ ] Write up: which interventions reduced domain shift, by how much, at what cost.

---

## References

- Dataset: [AgiBot-World (GitHub)](https://github.com/OpenDriveLab/AgiBot-World) ·
  [project](https://agibot-world.com/) ·
  [Colosseo paper](https://arxiv.org/html/2503.06669v2) ·
  [HF Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) ·
  [HF Alpha](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Alpha)
- Subject-driven / identity: [DreamTuner](https://arxiv.org/pdf/2312.13691) ·
  [BLIP-Diffusion](https://arxiv.org/pdf/2305.14720) ·
  [Orthogonal Finetuning](https://wyliu.com/papers/OFT_v3.pdf)
- Pose / structure: [Skip-and-Play (depth-driven pose-preserved generation)](https://arxiv.org/pdf/2409.02653) ·
  [ControlNet overview](https://learnopencv.com/controlnet/)
- Domain adaptation: [Style Transfer DA (synthetic→real)](https://arxiv.org/html/2505.16360v1) ·
  [HumanLDM: shape/pose via domain adaptation](https://ivpg.github.io/humanLDM/) ·
  [ControlNet-based DA for synthetic images](https://www.sciencedirect.com/science/article/pii/S0926580525006028)
- This project: [`ADAPTERS.md`](ADAPTERS.md) · [`fidelity_metric.py`](fidelity_metric.py) ·
  [`adapters.py`](adapters.py) · [`train_adapter.py`](train_adapter.py)
