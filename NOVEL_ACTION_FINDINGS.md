# Novel-Action Generation for AgiBot — Approaches & Findings

Companion to [`RESULTS.md`](RESULTS.md) (the original Unitree/AgiBot domain-adaptation
results) and [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md). This document records the work done to
push the pipeline toward **generating the AgiBot robot performing novel actions** — first the
third-person identity track, then the egocentric (head-camera) track, and finally a measured
diagnosis program (a held-out benchmark + locked metrics) that localizes *why* novel actions
fail and *where* the real bottleneck is.

**Goal.** Generate the AgiBot embodiment doing an action that is **not in the training data**
(e.g. picking up an *onion* — an unseen object — at the sink), with faithful robot identity.

**Stack.** SDXL + depth-ControlNet + (DreamBooth LoRA) + IP-Adapter + the AgiBot-fine-tuned
`resadapt` adapter. Metric models: CLIP-L, DINOv2, Depth-Anything-V2.

---

## Experiment timeline (older → newer)

A one-line index of everything tried, in order. Detailed sections follow.

1. **Data download + extraction** — AgiBot-World sample (OpenXLab), `agibot_extract.py` → 444
   `(RGB, real-depth, caption)` tuples, 3 tasks (§0).
2. **Third-person G1 DreamBooth LoRA** + text-only generation in OOD scenes — works, with an
   identity↔scene trade-off (§1a).
3. **Egocentric LoRA + IP-Adapter + depth-ControlNet "onion" generation** + IP-weight sweep —
   grippers look plausible but the onion rarely appears (§2).
4. **Diagnosis program**: held-out 3-tier benchmark + locked metric suite (§3).
5. **Phase 0** — two baselines: identity injection works but action is flat and the scene leaks (§3).
6. **Phase 1 swap test** — IP-Adapter disentangles, the scene-trained LoRA entangles (§3).
7. **Phase 3** — masked/bg-aug LoRA (halves entanglement) + scene-negative-prompt (kills identity) (§3).
8. **Phase 4** — data scaling 1→3→8 tasks: action & leakage FLAT — more data is not the lever (§3).
9. **Phase 5** — still-vs-video framing: the win is dropping ControlNet, not temporal (§3).
10. **Decisive finding** — the bottleneck is the structural conditioning (depth-ControlNet) (§4).
11. **Phase 2** — onion-composite conditioning: mechanism works, fidelity gated by the prior gap (§5).
12. **Finding #1 (structural)** — why exocentric > egocentric: prior gap + separability gap (below).
13. **EPIC-KITCHENS prior-transfer test** — Stage-1 egocentric prior + Stage-2 curriculum (§7).
14. **Gripper-identity diagnosis** — why LoRA+IP can't reproduce the gripper: global vs local (§8).
15. **Extraction-pipeline / proprioception analysis** — the pipeline is pose-blind; the egocentric
    camera caps usable gripper coverage (§9).
16. **Inpaint-preserve pipeline (the literature's recipe)** — preserve the REAL gripper, inpaint only
    the novel object → the first photoreal, faithful gripper + onion (§10). ⭐
17. **Wrist-camera gripper LoRA** — discovered the dataset's wrist cameras give canonical close-up
    gripper views; a LoRA on them makes the gripper **text-generatable** for the first time (§11). ⭐
18. **Generate-then-inpaint synthesis** — gripper-LoRA scene → inpaint onion at the jaws → "gripper
    holding an onion." (text-only + IP-Adapter could NOT compose "holding"; IP suppressed the onion.) (§12)
19. **Mechanism synthesis** — *why* the humanoid adapts/poses but the egocentric gripper resists even
    with true depth: ControlNet controls structure, the prior paints appearance; the gripper's
    appearance prior is tiny, and depth carries no appearance. The fix is appearance data, not depth (§13).

---

## Figure index (image for each finding)

Paths are relative to repo root. ⭐ = the three working results.

| section | demonstrating image(s) | what it shows |
| --- | --- | --- |
| §1a third-person | `outputs/text_only_loraonly/grid_text_only.png` | G1 in OOD scenes; identity↔scene trade-off |
| §2 onion + IP sweep | `outputs/egocentric/grid_onion_egocentric.png` · `outputs/egocentric_ip_sweep_grid.png` | egocentric onion gen; IP-weight sweep for the arm look |
| Phase 0 baselines | `outputs/bench/baseB/t1_Pick_onion_0.png` · `outputs/bench/baseA/t1_Pick_onion_0.png` | full pipeline (no onion, leaked sink) vs prompt-only |
| Phase 1 swap test | `outputs/bench/swap/_swap_compare.png` | identity collapse: LoRA entangles, IP survives |
| Phase 3 masked LoRA | `outputs/bench/eval_masked/t1_Pick_onion_0.png` | follows depth but still a sink, no onion |
| Phase 5 video | `outputs/bench/phase5_video/onion_pickup_montage.png` | AnimateDiff clip; win was dropping ControlNet, not video |
| §5 Phase-2 onion-composite | `outputs/bench/phase2_onion/grid_phase2_v2.png` · `outputs/bench/phase2_onion/onion_v2_cn0.7_s11.png` | composite depth → onion appears but warped/unreal |
| §7 EPIC Stage-1 | `outputs/bench/stage1_render/base_vs_stage1.png` | base cartoonish → +Stage-1 photoreal egocentric kitchen |
| §7 Stage-2 curriculum | `outputs/bench/stage2_compare/scratch_vs_curriculum.png` | scratch ≈ curriculum (EPIC redundant) |
| §8 gripper-identity | `outputs/egocentric_ip1.2/grid_onion_egocentric.png` | high-IP "eye-like" gripper artifacts (global injection fails) |
| §9 wrist vs head view | `outputs/_wristcam_survey.png` | wrist cameras show the gripper large/canonical |
| §10 inpaint-preserve ⭐ | `outputs/bench/inpaint_preserve/grid_inpaint.png` · `outputs/bench/inpaint_preserve/_onion_zoom.png` | REAL gripper + generated onion |
| §11 gripper LoRA ⭐ | fail: `outputs/bench/gripper_textonly/grid_textonly.png` · win: `outputs/bench/gripper_lora_test/_row_ohwx.png` | base=sci-fi hands → wrist-LoRA=real AgiBot gripper from text |
| §12 generate-then-inpaint ⭐ | `outputs/bench/gripper_then_inpaint/grid_gripper_then_inpaint.png` · `outputs/bench/gripper_then_inpaint/onion_s42.png` | gripper *holding* an onion |
| §12 gripper + IP (negative) | `outputs/bench/gripper_onion_ip/grid_gripper_onion_ip.png` | IP-Adapter suppresses the onion |

---

## Finding #1 (foundational) — why exocentric preserves identity, egocentric doesn't

A *measured* structural diagnosis (`bench/structural_diag.py`, `bench/prior_coverage.py`), not a
narrative. **Refuted hypothesis:** subject-frame-fraction and cross-scene background-diversity are
nearly identical (0.33 vs 0.34; 0.287 vs 0.272) — "bigger subject / more varied backgrounds" is
*not* the difference. **Two asymmetries that ARE real:**

| measurement | exocentric | egocentric | factor |
| --- | --- | --- | --- |
| base-UNet denoising ε-MSE (prior coverage; higher = more OOD) | 0.093 ±0.040 | **0.140 ±0.011** | **1.5× harder, uniformly** |
| background diversity *within one scene* | 0.287 | **0.093** | **3× less diverse** |

- **(A) Prior gap.** The egocentric POV is ~1.5× more out-of-distribution for the frozen SDXL prior
  (and uniformly so), because SDXL saw ~zero egocentric-manipulation frames. ⇒ the base model
  provides almost no coherent scaffold, so realism must be invented by a tiny LoRA — **this is why
  egocentric renders look unreal** (warped sinks, fake hardware).
- **(B) Separability gap.** Within a scene the background barely changes (3× less diverse; the 444
  frames collapse to ~3 backgrounds), so there is no signal to factor subject from context ⇒ the
  LoRA **binds the scene as "identity"** — exactly the Phase-1 swap-test entanglement.

Exocentric wins on both (a noun the prior knows, shot against varied backgrounds → separable);
egocentric loses on both. **Untested third factor:** subject *coherence* (exo = complete canonical
rigid body; ego = partial, self-occluded, motion-blurred grippers) — framing-fraction was measured
(not it), coherence was not.

---

## 0. Data

- **Source.** AgiBot-World `sample_dataset.tar` (6.7 GB, gated OpenXLab, CC BY-NC-SA 4.0) +
  `parameters.tar`. Downloaded via the OpenXLab CLI; extracted to
  `/workspace/agibot-data/sample_extracted/`.
- **Curated set.** `agibot_extract.py` on 3 episodes → **444 `(RGB, real-depth, caption)`
  tuples** across 3 tasks: *Washing bottles* (392), *Washing dishes* (357), *Folding shorts*
  (362). Per-frame skill labels recovered from `task_info` `action_config` segments
  (Pick / Place / Hold / Pull / Push / Pour / Brush / HandOver / Press / Tap / Fold).
- **Key property (egocentric).** Every camera is on the robot looking *outward*: frames show
  the workspace + the robot's own **black grippers / white forearms** reaching in — **no robot
  body**. So the dataset teaches *grippers + workspace + real depth*, never the robot's
  full-body identity.

---

## 1. Two identity regimes (they are different problems)

| regime | what's visible | identity source |
| --- | --- | --- |
| **third-person** | full robot body | needs external photos (dataset can't teach it) |
| **egocentric** | only grippers/forearms | learnable from the dataset frames themselves |

**Embodiment nuance.** The dataset robot "**AgiBot G1**" is a **mobile dual-arm humanoid**
(white panels, black helmet head, AGIBOT chest logo, wheeled base) — distinct from the
**Unitree G1** (the repo's original subject) and from AgiBot's **X2 / A2** bipeds. The earlier
"generic humanoid, not the specific G1" limitation (`RESULTS.md §6`) came from using an
off-model **X2** press photo as the IP reference.

### 1a. Third-person track
- Fetched **5 real AgiBot G1 photos** (`data/agibot_g1_ref_images/`), trained an SDXL
  DreamBooth **subject LoRA** (`train_agibot_lora.py` → `weights/agibot-g1-lora`).
- **Text-only generation** (`text_only_agibot.py`, plain SDXL + LoRA + IP-Adapter, **no
  ControlNet**) places the G1 in out-of-distribution scenes (beach/forest/office/city/…).
- **Finding — identity↔scene trade-off.** LoRA 0.9 + IP 0.6 → max identity but the robot is
  frozen in the reference pose with a washed-out background; LoRA 0.7, no IP → vivid OOD
  scenes but softer AgiBot-specific identity.

### 1b. Egocentric track (the focus of this work)
- Trained an **egocentric LoRA** on the 444 head-camera frames (`train_agibot_lora.py
  --manifest`, per-frame captions) → `weights/agibot-egocentric-lora`: learns the real black
  grippers + white forearms + sink workspace.
- `agibot_egocentric_onion.py`: SDXL + depth-ControlNet (real egocentric depth) + egocentric
  LoRA + IP-Adapter + `resadapt`, prompt swaps the held object → **onion**.

---

## 2. Egocentric onion experiments (qualitative)

- **ControlNet scale is the structure↔object knob.** cn 0.8 keeps the gripper/sink geometry
  tightly (but the onion degrades to skin flakes); cn 0.6 is the balance (grippers reaching in
  + a clean whole onion); cn 0.4 loses the grippers entirely.
- **`resadapt` + egocentric LoRA + IP-Adapter** renders convincing AgiBot grippers (black
  parallel-jaw + motor + white forearm) where resadapt-only gave thin generic arms.
- **IP-weight sweep** (dual gripper/forearm reference crops, `data/agibot_egocentric_ref/`):
  IP ≈ 1.0 is the sweet spot for the white-forearm + black-gripper look; 1.2 maximizes arm
  realism but crowds out the scene/object.
- **But:** identity looked plausible while **the onion often never appeared** and the held
  object kept the *bottle* shape of the conditioning frame. That motivated a measured diagnosis.

---

## 3. The diagnosis program (held-out benchmark + locked metrics)

Built under `bench/`. **Held-out split** (genuine action novelty): known skills
{Pick, Place, Hold, Pull, Push}; novel skills {Pour, Brush, HandOver, Fold}. Novel objects
{onion, apple, lemon, mug, sponge} vs known {bottle, plate, bowl, brush}.

- `bench/build_benchmark.py` → `benchmark.json`: **39 items, 3 tiers** —
  T1 known-skill+novel-object, T2 novel-skill+known-object, T3 novel-skill+novel-object — each
  with a real conditioning depth + identity-reference frame.
- `bench/metrics.py` — **locked metric suite**: **identity** (DINOv2 on depth-foreground
  gripper crops), **action** (CLIP-T to the action text), **structure** (Depth-Anything
  re-estimate vs conditioning, invalid-masked), **scene-leakage** (CLIP background vs
  training-scene captions; *higher = worse*). Deferred (stubbed): URDF feasibility, VLM-judge,
  human rating.  *Caveat: the structure metric is noisy (sparse real sensor depth vs dense
  estimate) — trust it only relatively.*

### Phase 0 — baselines (the number to beat)

| metric (all-tier) | A: SDXL + prompt only | B: full pipeline as-is |
| --- | --- | --- |
| identity ↑ | 0.151 | **0.565** |
| identity T1 → T2/T3 | — | 0.659 → ~0.50 (degrades on novel skill) |
| action ↑ (CLIP-T) | 0.158 | 0.149 (no better than prompt-only) |
| scene-leakage ↓ | 0.166 | **0.202** (leaks the trained scene *more*) |

→ Identity injection works (B≫A) but **degrades on novel actions**; **action fidelity is flat
(text doesn't adhere)**; the full pipeline **leaks the training scene**.

### Phase 1 — swap test (the gate: identity-task × structure-task)

| mode | identity ALIGNED (A=B) | identity SWAPPED (A≠B) | Δ |
| --- | --- | --- | --- |
| **IP-only** (LoRA off) | 0.812 | 0.792 | **+0.020 — survives** |
| **LoRA + IP** (full) | 0.794 | 0.720 | **+0.074 — collapses** |

→ The **IP-Adapter already disentangles** appearance from structure; the **scene-trained LoRA
entangles** identity with the scene (collapses when structure is novel). Confirms the plan's
hypothesis that IP generalizes appearance better than LoRA.
📷 _Figure:_ `outputs/bench/swap/_swap_compare.png` (FULL-swapped gripper degrades vs IP-only).

### Phase 3 — de-entanglement regularizers

**(a) Background-augmented masked LoRA** (`train_agibot_lora.py --bg-aug`: mask the
depth-foreground arms, composite onto random backgrounds) → `weights/agibot-egocentric-lora-masked`:

| metric (all-tier) | Baseline B | masked LoRA | Δ |
| --- | --- | --- | --- |
| identity ↑ | 0.565 | 0.524 | −0.041 |
| action ↑ | 0.149 | 0.143 | flat |
| structure ↑ | 0.082 | 0.198 | **+0.116** |
| scene-leakage ↓ | 0.202 | 0.212 | +0.010 (no help) |
| **swap collapse Δ** | +0.074 | **+0.043** | **halved** |

**(b) Inference scene-negative-prompting** ("kitchen sink, faucet, dishwasher, window…" in the
negative): scene-leakage **−0.027** but identity **−0.232** (catastrophic) — **not viable**.

→ Masking **confirms the LoRA was an entanglement source** (collapse halved, structure up), but
the LoRA is **not** the dominant scene-leakage driver, and neither lever fixes action fidelity.

### Phase 4 — data-diversity scaling (1 → 3 → 8 tasks, all bg-aug)

Extracted all 10 `sample_dataset` tasks; trained the egocentric LoRA on 1 / 3 / 8 tasks at fixed
steps; re-scored the fixed benchmark.

| config | identity ↑ | action ↑ | structure ↑ | leakage ↓ | swap-Δ |
| --- | --- | --- | --- | --- | --- |
| Baseline B (3-task, no-mask) | 0.565 | 0.149 | 0.082 | 0.202 | +0.074 |
| 1-task | 0.580 | 0.159 | 0.218 | 0.220 | +0.017 |
| 3-task (masked) | 0.524 | 0.143 | 0.198 | 0.211 | +0.043 |
| 8-task | 0.564 | 0.151 | 0.236 | 0.216 | **+0.011** |

→ **Action and scene-leakage are FLAT across 1→3→8 tasks** — more data does *not* close either.
Diversity only improves **disentanglement** (8-task swap-Δ +0.011, ≈ IP-only), which was already
not the bottleneck. **"More data" is not the lever.**

### Phase 5 — framing test (still vs temporal)

Added an AnimateDiff-SDXL motion module on the SAME egocentric LoRA (text-only, no ControlNet)
and generated the action as a 16-frame clip. Per-frame action CLIP-T:

| config | action CLIP-T |
| --- | --- |
| still + depth-ControlNet (Baseline B) | 0.149 |
| prompt-only (Baseline A) | 0.158 |
| **video** (AnimateDiff + LoRA, no ControlNet) | 0.272 |
| **still, text+LoRA, no ControlNet** (control) | **0.330** |

→ The control (still, no ControlNet) **beats the video**. The action-fidelity jump (0.15 → 0.33)
comes **entirely from dropping the depth-ControlNet**, *not* from temporal modeling — the video
even scored lower (AnimateDiff-SDXL-beta degraded quality). **Video/temporal is not the lever.**
📷 _Figure:_ `outputs/bench/phase5_video/onion_pickup_montage.png` (16-frame clip).

---

## 4. The decisive finding

**The bottleneck is the structural conditioning (the depth-ControlNet), not the identity model,
not data volume, and not the still-image framing.** A real training-scene depth map encodes a
*bottle-shaped object in a sink*, so with ControlNet on, the held object can never become an onion
no matter the text — and identity-side fixes, data scaling (Phase 4), and temporal modeling
(Phase 5) all leave action/leakage flat. **Drop the depth-ControlNet and the onion renders and
action CLIP-T more than doubles (0.15 → 0.33)** — but you lose all pose/structure control.

So the depth-ControlNet is a hard **structure ↔ novelty trade-off knob**:
- **ControlNet ON** → faithful egocentric pose, but the object/scene is frozen to the training frame.
- **ControlNet OFF** (text-only) → novel object/action renders, but no pose control.

- **Identity is settled.** IP-only (swap Δ +0.02) and masked-LoRA (+0.04) both disentangle well;
  IP-Adapter is the cleanest identity default. Data diversity further improves it (8-task +0.011).

---

## 5. Where next

Phases 4 and 5 did their job: they **ruled out data-scaling and temporal modeling**, leaving
exactly one lever — **Phase 2: novel conditioning**. To get *both* novel object/action *and* pose
control, the conditioning depth itself must encode the novel pose+object (instead of a replayed
training frame):

1. **Author/retarget novel depth** — URDF FK/IK or EE-pose interpolation to place a *round
   graspable object between the jaws*; or composite a novel-object depth into a real gripper depth.
   Gate authored poses through joint-limit/self-collision checks.
2. **Or accept the trade-off explicitly** — text-only (ControlNet off) for novel object/action when
   pose control isn't needed; depth-ControlNet on when it is.

The benchmark + metrics are in place to score any Phase-2 conditioning directly against these
baselines (target: lift **action** above the 0.33 text-only mark *while keeping* structure adherence).

### Phase 2 — onion-composite conditioning (RESULT: it works)

`bench/phase2_compose.py` — instead of authoring a full URDF pose, **edit the conditioning
itself**: paste a radial (sphere-like) near depth blob between a real open gripper's jaws
(base frame `t392…002820`), so the structure encodes a graspable round object. Then generate
with depth-ControlNet + egocentric LoRA + IP-Adapter + resadapt.

| config | action CLIP-T | structure |
| --- | --- | --- |
| Baseline B (real depth) | 0.149 | 0.082 |
| Phase 2 v1 (small blob, IP 1.0 / LoRA 0.75) | ~0.224 | ~0.28 |
| **Phase 2 v2 (bigger blob, IP 0.5 / LoRA 0.6)** | **~0.26** (best cn0.7: 0.279) | **~0.50** |
| text-only ceiling (no structure) | 0.330 | ~0 |

→ **Honest assessment (do not over-read the CLIP-T):** the *mechanism* is real — compositing a
near-depth blob does make an onion appear at the gripper, which Baseline B never did — but the
**output quality is poor**: only ~1 of 4 frames shows a recognizable onion, the sinks are warped
and the grippers are inconsistent black blobs, and CLIP-T 0.26 (a coarse "onion-ish + gripper-ish"
detector) flattered that. It does **not** yet "solve" novel actions. Critically, the realism ceiling
here is exactly **Finding #1(A)**: the egocentric POV is OOD for the base prior, so even with correct
conditioning the model has no coherent scaffold to render a believable sink+grippers+onion.

**Bottom line:** novel-object placement is a **conditioning-authoring** problem (compositing works as
a mechanism, no URDF needed), but *fidelity* is gated by the base-prior gap — so the conditioning fix
is necessary, not sufficient. Output: `outputs/bench/phase2_onion/`.
📷 _Figure:_ `outputs/bench/phase2_onion/grid_phase2_v2.png` · best frame `onion_v2_cn0.7_s11.png`.

---

## 7. EPIC-KITCHENS prior-transfer test (closing the prior gap?)

Hypothesis (from Finding #1A): finetuning on a *real* egocentric-kitchen distribution should close
the prior gap. Source: **EPIC-KITCHENS-100** (egocentric kitchen, the same domain). Pulled 10 tiny
clips (one per participant = 10 kitchens, 0.67 GB) → 1367 sharp frames (`bench/epic_extract.py`).
*(Note: one full EPIC video is 6.2 GB and blew the ~48 GB `/workspace` quota — use the
smallest-per-participant clips.)*

- **Stage-1 (EPIC domain LoRA, `weights/epic-stage1-lora`).** Generic caption "egocentric kitchen
  POV". **Renders prove it works** (`bench/stage1_render.py`): base SDXL = cartoonish / non-egocentric;
  +Stage-1 = photoreal first-person kitchens. ⇒ the prior gap *is* closable by finetuning on the right
  distribution. 📷 _Figure:_ `outputs/bench/stage1_render/base_vs_stage1.png`.
- **Metric caveat (important).** The base-UNet ε-MSE probe (`bench/prior_coverage.py`) did **not**
  move (0.140→0.140), even with the trained caption. A control showed it barely moves on EPIC's *own*
  training frames (0.1453→0.1439) — **the ε-MSE metric is too insensitive to a rank-16 LoRA.** Trust
  the pixels, not that metric. *(General lesson: validate a metric can detect the effect before trusting it.)*
- **Stage-2 curriculum (EPIC → AgiBot), HONEST NULL.** Trained two AgiBot egocentric LoRAs with
  identical caption/recipe differing *only* in EPIC init (`weights/agibot-scratch-aa` vs
  `agibot-curriculum-aa`; curriculum needs `--init-lora` with `prefix="unet"` — `load_lora_adapter`
  defaults to `prefix='transformer'` and silently loads 0 params). Text-only A/B
  (`bench/compare_loras.py`): **scratch ≈ curriculum — the EPIC prior does not visibly help.**
  Reason: the AgiBot egocentric frames are *already* egocentric kitchen, so they teach the POV
  themselves ⇒ EPIC is **redundant for this domain** (it would help only if the target view were not
  already in the training data, or if target data were sparse).
- **What actually fixed realism** (vs the warped Phase-2 frames): dropping depth-ControlNet +
  text-only with the egocentric LoRA — consistent with Phase 5. The onion renders cleanly text-only.

---

## 8. Why LoRA + IP-Adapter still can't reproduce the gripper (global vs local)

Even with the egocentric LoRA *and* IP-Adapter, the generated gripper is a generic black blob, not
the real AgiBot hardware. Structural reasons:

- **Identity tools are global; the gripper is small + local.** LoRA (UNet weight deltas) and
  IP-Adapter (image tokens added to cross-attention at *every* location) bias the *whole* image; they
  cannot concentrate identity onto the ~5–15 % gripper region. Cranking IP up over-tints the scene
  ("eye-like" artifacts) rather than sharpening the gripper.
- **The LoRA barely learned the gripper.** Trained on full frames where the gripper is small, most of
  the loss/capacity went to the dominant scene. It knows the kitchen, not the gripper.
- **No canonical view + coarse encoder + weak prior.** The gripper is non-canonical (occluded,
  blurred, varied pose); CLIP (IP's encoder) captures it coarsely; SDXL's prior is OOD (Finding #1A).
- **Fix = spatial/regional identity binding**, not stronger global injection: attention-masked
  IP-Adapter (gripper region only), inpaint/paste the real gripper crop, a gripper-tight crop LoRA, or
  render the URDF gripper into the frame.

---

## 9. Extraction-pipeline / proprioception analysis (can we get diverse gripper poses?)

`agibot_extract.py` samples `head_color` frames by **timestep + sharpness + skill** and **never reads
the proprioception** (`proprio_stats.h5`, mentioned only in a comment).

- The proprio has, per frame, exact **dual-gripper 3D position** (`state/end/position` (T,2,3)),
  **orientation** quaternions, and 14 **joint angles** @30 Hz — all unused.
- The grippers *do* traverse a real range (per episode ≈ 0.3×0.9×0.3 m of EE travel, wide
  orientation) — **pose diversity is not the problem.**
- **The ceiling is the single egocentric vantage.** The head camera always sees the gripper from the
  same top-down/away angle, small and occluded — so abundant frames give "the gripper reaching away
  from one camera," never canonical multi-**view** coverage. Only **10 episodes (1/task)** in the
  sample set; the full 1 M-trajectory dataset adds count but the same vantage.
- **Implications:** (a) cheap upgrade — use proprio + camera extrinsics to crop the gripper precisely
  and rank frames by visibility; (b) hard limit — no egocentric extraction yields canonical views; for
  that, render the URDF gripper (which also enables the local identity binding from §8).

---

## 10. Inpaint-preserve pipeline — the literature's recipe, and it works ⭐

Following the consensus from [`SIM2REAL_REVIEW.md`](SIM2REAL_REVIEW.md) (ROSIE/GenAug: *don't
generate the robot — preserve it and inpaint around it*), `bench/inpaint_preserve.py`:

1. Take a real egocentric frame where a gripper grasps an object (`t392…002085`, left gripper + a
   light jar).
2. Build an inpaint mask over the **held-object** region, then **subtract the dark gripper pixels**
   (`gray < thr`) so the real gripper is preserved and stays *in front* (correct occlusion).
3. `StableDiffusionXLInpaintPipeline` regenerates **only** that region → an onion; everything else is
   the untouched real photo.

**Result (`outputs/bench/inpaint_preserve/`, seed 42):** a clean, photoreal **brown onion** with
papery-skin texture at the **pixel-perfect real AgiBot gripper** (parallel-jaw + motor + white
forearm + cables + sink + faucet + window — all genuine). This is the **first faithful gripper +
novel object** in the whole project — and the grippers are perfect *because they are real*, which
sidesteps the prior gap (Finding #1A) and the global-vs-local identity wall (§8) entirely.

- **Why it works where generation failed:** we stopped asking SDXL to *invent* an OOD robot; we keep
  the real robot pixels and only generate the in-distribution novel object (an onion — which SDXL
  knows well). Exactly the ROSIE/GenAug principle.
- **Honest caveats:** the onion lands *where the old object was* (near/at the gripper, convincingly,
  but not provably clamped in the jaws); the mask was hand-placed for one frame; used the base SDXL
  via the inpaint pipeline (a dedicated inpaint checkpoint would blend even better).
- **Scaling path:** automate the mask with the proprioception (§9) — project the end-effector to
  locate the gripper/held-object region per frame — to mass-produce gripper + novel-object frames.

📷 ![inpaint-preserve: real gripper + generated onion](outputs/bench/inpaint_preserve/_onion_zoom.png)
*Real AgiBot gripper (pixel-perfect) + inpainted onion — `outputs/bench/inpaint_preserve/grid_inpaint.png` (full grid).*

---

## 11. Wrist-camera gripper LoRA — text-only gripper generation, finally ⭐

Question: can we generate the AgiBot gripper, egocentric, from **text alone**? With base SDXL or
the head-cam LoRAs: **no** — base gives sci-fi 5-finger humanoid hands; the head-cam LoRAs give
generic white claws (`outputs/bench/gripper_textonly/`). Cause = §9: the gripper was never canonical
in head-cam training.

**Fix (the §9 ingredient we'd missed):** the dataset has **wrist cameras** (`hand_left/right_color`)
that show the gripper **large, central, canonical**. `bench/wristcam_extract.py` → 1352 close-up
gripper frames (dark-fraction-gated for visibility) bound to token **`ohwx gripper`** →
`train_agibot_lora.py` → `weights/agibot-gripper-lora`.

**Result (`outputs/bench/gripper_lora_test/`):** `"an egocentric view of ohwx gripper"` text-only
(no ControlNet/IP) now renders **recognizable AgiBot black two-finger parallel-jaw grippers in the
egocentric view** — including the **dual-arm pair** reaching down. The user's literal prompt also
yields grippers (the LoRA broadly shifted "gripper" toward the AgiBot style).

- **Why it worked:** canonical subject views finally satisfied DreamBooth's core precondition — the
  token binds the real gripper appearance, not a kitchen scene. The wrist camera *is* the
  "egocentric view of the gripper."
- **Caveats:** faithful **type/style** (black parallel-jaw, egocentric), not a guaranteed pixel-match
  to one instance; learned "gripper over a surface" so backgrounds vary; some seeds 1 vs 2 grippers.
  Tighten with higher rank / tighter crops / more steps.
- **Takeaway:** the right *data view* (wrist cam) solved what no amount of identity-injection tuning,
  data scaling, or framing change could — consistent with the whole investigation: the bottleneck
  was never the method, it was what the training view could teach.

📷 ![text-only AgiBot gripper via wrist-cam LoRA](outputs/bench/gripper_lora_test/_row_ohwx.png)
*`"an egocentric view of ohwx gripper"` text-only → real AgiBot black parallel-jaw grippers. Base SDXL
gave sci-fi 5-finger hands: `outputs/bench/gripper_textonly/grid_textonly.png`.*

---

## 12. Generate-then-inpaint — "gripper holding an onion" (synthesis of §10 + §11)

First tried gripper-LoRA + **IP-Adapter** + "holding an onion" (`bench/gripper_onion_ip.py`):
gripper + onion both render (IP off) but **not "held"** (no spatial control), and **IP-Adapter at
≥0.5 suppresses the onion** (over-imposes the gripper-crop composition) — a net negative.

The working recipe (`bench/gripper_then_inpaint.py`): (1) **generate** an egocentric gripper scene
with the `ohwx gripper` LoRA, (2) auto-detect the dark gripper blob and **inpaint an onion at the
jaw tips** (minus the gripper, so it's preserved in front). Seed 42 → a black AgiBot parallel-jaw
gripper **holding a brown onion**. Reliability is partial (heuristic jaw detection misses some seeds
— generate a few, keep the best). Output: `outputs/bench/gripper_then_inpaint/`.

📷 ![gripper holding an onion](outputs/bench/gripper_then_inpaint/onion_s42.png)
*Generate gripper (LoRA) → inpaint onion at the jaws (seed 42). Full pairs grid:
`outputs/bench/gripper_then_inpaint/grid_gripper_then_inpaint.png`.*

### Final toolkit (three working paths to a faithful AgiBot gripper + novel object)

| path | gripper | object | best for |
| --- | --- | --- | --- |
| **§11 wrist-cam LoRA** | generated from text (`ohwx gripper`) | via prompt | render the gripper from text, any scene |
| **§10 inpaint-preserve** | REAL (pixel-perfect) | inpaint at real grasp | max fidelity, existing poses |
| **§12 generate-then-inpaint** | generated (faithful style) | inpaint at detected jaws | flexibility, chosen/novel poses |

**Throughline:** every "generate the OOD robot from a weak prior" approach failed; everything that
worked either **preserved real pixels** (inpaint) or **gave the model canonical training views**
(wrist cam) — exactly the sim2real-literature recipe (`SIM2REAL_REVIEW.md`): preserve the
task-relevant subject, generate only the rest.

---

## 13. The mechanism — why the humanoid adapts and the egocentric gripper resists

Two questions surfaced at the end of the phase that cut to the core. Both have precise mechanistic
answers (not "it's OOD").

### 13.1 Why EPIC-Kitchens knowledge didn't enable gripper adaptation like Unitree pose-adaptation

DreamBooth/LoRA adaptation and EPIC finetuning act on **different axes**:

- **Unitree G1** bound a **subject** — the robot's *appearance* — from canonical third-person photos,
  then re-posed it. That is what DreamBooth is for: *learn one separable object, recompose it.*
- **EPIC-Kitchens** taught a **domain/scene** — "what an egocentric kitchen looks like." That is a
  *backdrop*, not a re-posable subject. It also contained **human hands, not the AgiBot gripper**, so
  it carried zero gripper-appearance signal (hence the Stage-2 curriculum **null**, §7).

So teaching the scene never created the thing pose-adaptation needs — a *subject*. The blocker was
always the subject axis (the gripper is small / non-canonical / scene-entangled, Finding #1), and
EPIC moved the scene axis. The proof: the gripper *did* become adaptable once we supplied canonical
**subject** views (wrist-cam LoRA, §11) — we needed the right *subject view*, not more *scene*.

### 13.2 Why the humanoid poses perfectly but the gripper can't — even with the true depth map

Both pipelines are `LoRA(appearance) + ControlNet(structure)`. **ControlNet (skeleton or depth)
controls *structure*; the *appearance* is still painted by the UNet from its generic prior + LoRA.**
Neither "Unitree G1" nor "AgiBot gripper" is known specifically — but the *generic* priors differ by
orders of magnitude:

- **"Humanoid robot in a pose"** is one of the most heavily-represented things in SDXL (humans +
  androids in every pose). The model fills a humanoid silhouette with a **faithful body** from a
  *huge* appearance prior; the LoRA only nudges it toward the G1.
- **"Egocentric manipulation gripper"** is **barely represented**. Filling a gripper-shaped depth
  silhouette, the model has a *tiny, generic* gripper prior → a vague black blob; the LoRA must
  supply the entire appearance from scratch, on a *small* region.

**Same depth conditioning, opposite result — the only variable is the mass of the appearance prior.**
Hence the **true depth map cannot rescue it**: depth supplies *shape, never appearance*. We measured
structure adherence *improving* with depth — structure was never the broken axis; **appearance** was,
and depth carries none. Two compounding asymmetries: (i) the humanoid's pose comes from an
**OpenPose skeleton** ControlNet *co-trained with the human-pose prior* (perfect handle) — there is
**no gripper-skeleton** equivalent, only generic depth; (ii) the gripper is **small** in frame (few
latent tokens, little detail budget).

> **In one line:** for the humanoid, the prior *paints the body* and the skeleton *poses* it; for the
> gripper, the depth *poses an empty shell the prior can't paint* — so the fix is to **teach the paint**
> (wrist-cam appearance views), **not improve the pose** (depth).

### 13.3 Phase wrap-up

The entire phase converges on one principle: **generation succeeds where the model can *paint from a
prior it has*, and fails where you ask it to *invent appearance it never learned*.** Structure
control (depth/skeleton), identity injection (LoRA/IP), data scaling, and temporal framing all leave
that wall standing. The two things that broke through both *supplied the missing appearance* — either
**real pixels** (inpaint-preserve, §10) or **canonical views to learn from** (wrist-cam LoRA, §11) —
and their composition (§12) yields the goal: a faithful AgiBot gripper with a novel object.
**Next phase:** tighten gripper fidelity (higher-rank wrist-cam LoRA / tighter crops), automate the
inpaint mask via the proprioception (§9), and add a consistency referee (a detector/geometry loss,
per `SIM2REAL_REVIEW.md`) since CLIP-T and ε-MSE proved untrustworthy as metrics.

---

## Artifacts

| path | what |
| --- | --- |
| `data/agibot_g1_ref_images/` | 5 real AgiBot G1 third-person photos (subject LoRA) |
| `data/agibot_egocentric_ref/` | gripper/forearm IP-reference crops |
| `weights/agibot-g1-lora/` | third-person G1 subject LoRA |
| `weights/agibot-egocentric-lora/` | egocentric gripper/workspace LoRA |
| `weights/agibot-egocentric-lora-masked/` | Phase-3 background-augmented (de-entangled) LoRA |
| `train_agibot_lora.py` | SDXL DreamBooth LoRA trainer (`--manifest`, `--bg-aug`) |
| `text_only_agibot.py` | third-person text-only (no-ControlNet) generation |
| `agibot_egocentric_onion.py` | egocentric onion generation (depth+LoRA+IP+resadapt) |
| `bench/build_benchmark.py` · `benchmark.json` | held-out 3-tier benchmark |
| `bench/metrics.py` | locked metric suite |
| `bench/run_gate.py` | Phase 0 baselines |
| `bench/swap_test.py` | Phase 1 swap test (disentanglement gate) |
| `bench/eval_lora.py` | evaluate any LoRA config vs Baseline B (+ `--bg-aug`/`--neg-extra`) |
| `bench/phase2_compose.py` | onion-composite conditioning (Phase 2) |
| `bench/phase5_video.py` | AnimateDiff-SDXL framing test (Phase 5) |
| `bench/structural_diag.py` · `bench/prior_coverage.py` | Finding #1 structural probes (framing, prior ε-MSE) |
| `bench/epic_extract.py` · `bench/stage1_render.py` · `bench/compare_loras.py` | EPIC Stage-1/2 (§7) |
| `weights/epic-stage1-lora/` | EPIC egocentric-prior LoRA (§7) |
| `weights/agibot-scratch-aa/` · `weights/agibot-curriculum-aa/` | Stage-2 scratch vs EPIC-curriculum (§7) |
| `bench/inpaint_preserve.py` · `outputs/bench/inpaint_preserve/` | **inpaint-preserve: real gripper + generated onion (§10)** ⭐ |
| `bench/wristcam_extract.py` · `weights/agibot-gripper-lora/` · `outputs/bench/gripper_lora_test/` | **wrist-cam gripper LoRA: text-only gripper generation (§11)** ⭐ |
| `/workspace/agibot-data/wrist_frames/` · `manifest_wrist.csv` | 1352 canonical wrist-cam gripper frames |
| `bench/gripper_onion_ip.py` · `bench/gripper_then_inpaint.py` · `outputs/bench/gripper_then_inpaint/` | gripper + onion: IP test + generate-then-inpaint synthesis (§12) |
| `train_agibot_lora.py` (`--init-lora`, `--caption-override`) | curriculum-capable trainer |
| `outputs/bench/` | all benchmark generations + `phase0_results.json` / `swap_results.json` / `eval_*` / `stage2_compare` |
| `SIM2REAL_REVIEW.md` | literature review: sim2real adaptation in image generation |
