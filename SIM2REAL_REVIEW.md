# Sim2Real Adaptation in Image Generation — A Review (and what it means for this project)

A survey of how the literature bridges the **visual domain gap** with generative models, and how
each paradigm maps onto our problem (generating a specific robot doing novel actions in its
egocentric view). Companion to [`NOVEL_ACTION_FINDINGS.md`](NOVEL_ACTION_FINDINGS.md).

## 0. Framing: where our problem sits

Classic *sim2real* asks: a policy trained on **simulated** images must work on **real** ones —
close the gap so the network sees consistent inputs. The dominant strategies fall into three
families: **(1) make sim look real** (image translation), **(2) make both sim and real look the
same canonical thing** (canonicalization), **(3) make the training set so diverse that real is
just another sample** (randomization / generative augmentation).

Our task is a cousin: we use a **real** generative prior (SDXL) to *synthesize* a real-looking
robot in **novel** scenes/actions. We are effectively doing **real→novel-real generation under an
identity + structure constraint** — which is exactly the "semantic augmentation" branch below, and
hits the same two walls everyone hits: *preserve the task-relevant thing, vary the rest*, and
*don't let the generator hallucinate where its prior is weak*.

---

## 1. Domain randomization (the baseline idea)

**Tobin et al. 2017; Sadeghi & Levine (CAD2RL).** Randomize textures, lighting, camera, object
placement in simulation so the real world looks like "just another randomization." No generative
model — but it frames the whole field: if you can't match the real distribution, *cover* it.
Weakness: wastes model capacity modeling irrelevant variation, and can fail when the task needs
fine visual detail. Motivated the learned approaches below.

- Refs: Tobin 2017 (arXiv:1703.06907); Lil'Log "Domain Randomization for Sim2Real Transfer".

---

## 2. GAN image translation with task/semantic consistency

Translate **sim → realistic** while *preserving the features the task depends on*. The key idea is
adding a **consistency loss** so the GAN can't change task-relevant content.

- **RL-CycleGAN (Rao et al. 2020).** CycleGAN sim↔real + an **RL-scene-consistency** loss (the
  Q-function must agree on a sim image and its translated version) so the translation can't alter
  anything the policy cares about.
- **RetinaGAN (Ho et al., ICRA 2021, arXiv:2011.03148).** CycleGAN + an **object-detection
  perception-consistency** loss: a frozen detector must predict the same boxes before/after
  translation. This makes the adaptation **object-aware** — it keeps object geometry/texture
  stable while changing global appearance. Works in the low-data regime; improved grasping,
  pushing, door-opening.
- **Earlier: GraspGAN / pixel-level DA (Bousmalis 2018).** Sim→real pixel translation + feature
  alignment for grasping; cut real-data needs by ~50×.

**Takeaway:** the recurring trick is a **frozen task model as a consistency referee** that forbids
the generator from altering task-relevant content. (Our analogue: we *want* the robot/gripper
preserved while the scene/object changes — but we have no such referee, and our subject is small.)

---

## 3. Canonicalization (RCAN): randomized → canonical, not sim → real

**RCAN — James et al. 2019 (arXiv:1812.07252).** Instead of translating sim→real, train an
image-conditional GAN *entirely in sim* to map **heavily-randomized** renders → a single
**canonical** (clean, fixed-texture) version. At test time, the *same* network maps **real** images
into that canonical space, so the policy always consumes the canonical look. "Sim-to-real via
sim-to-sim." 70 % zero-shot grasping (vs ~35 % for randomization alone); 91 % with 5 k real grasps
(vs 580 k for a from-scratch system — >99 % less real data).

**Takeaway:** a third option besides "make sim real" — **collapse everything to a shared canonical
representation.** For us this suggests: rather than fight to render a faithful egocentric robot,
define a *canonical* gripper/scene representation and map to/from it.

---

## 4. Diffusion semantic augmentation: inpaint-preserve-robot, change-the-rest

The modern wave: use a **pretrained text-to-image diffusion** prior to edit real robot frames into
diverse new scenes/objects, **masking out and preserving** the robot + manipulated object so the
action stays valid. This is the branch closest to our work.

- **ROSIE — Yu et al. 2023 (Google, arXiv:2302.11550).** Open-vocabulary segmentation finds the
  region to change; **Imagen inpainting** alters only that masked region (new backgrounds,
  distractors, novel target objects) while **leaving the robot arm + held object untouched**. LLMs
  propose the augmentations. Policies then learn *unseen* tasks/objects with zero new real data.
- **GenAug — Chen et al. 2023 (UW/Meta, arXiv:2302.06671).** A **depth-guided** diffusion model
  takes the RGB + object mask and inpaints **diverse backgrounds, textures, and in-category object
  swaps** while **preserving the robot's pose** (depth keeps geometry). Explicitly "retargets
  behaviors to unseen situations" by keeping the *action functionally invariant*.
- **CACTI; RoboAug; Green-Screen Augmentation (2024).** Variants on the same theme — generate scene
  diversity around a fixed robot/action; green-screen aug composites masked robots onto varied
  backgrounds (the *non*-generative version of our bg-aug idea).

**Takeaway (most important for us):** the field's consensus recipe is **"hold the task-relevant
region fixed (via masks/depth), change everything else."** They *preserve* the real robot pixels
and only *generate* the surroundings — which is why they sidestep the prior-gap problem (they never
have to *synthesize* the robot). We tried to do the opposite (generate the robot/gripper from a
weak prior) — and that is exactly where it broke. GenAug's depth-guidance == our depth-ControlNet;
the difference is they keep the real robot via masks, we ask SDXL to invent it.

---

## 5. Geometry-consistent & cross-embodiment video diffusion (2024–2025)

The frontier extends inpainting with **explicit geometry** and **multi-view/temporal consistency**,
and to **cross-embodiment** (swap the robot itself).

- **RoboTransfer — 2025 (arXiv:2505.23171).** Geometry-consistent **video** diffusion: conditions on
  **depth + surface normals** (via a GuideNet), **decomposes the scene** into inpainted background
  (keeps geometry) + per-object CLIP appearance embeddings, and enforces **multi-view** consistency.
  Synthetic data gave +33 % (novel objects) / +251 % (hard env) policy gains; best at 50 % synthetic.
- **RoVi-Aug — 2024 (arXiv:2409.03403).** **Robot + Viewpoint augmentation**: diffusion synthesizes
  the *same* demo with a **different robot** and **novel camera viewpoints** — directly the
  cross-embodiment / novel-view problem we ran into (one egocentric vantage).
- **AnchorDream / ERMV (2025).** Repurpose video diffusion for embodiment-aware data synthesis and
  4D multi-view editing.

**Takeaway:** the cutting edge adds **normals + scene decomposition + multi-view** on top of
depth, and treats *appearance* (CLIP embeddings per object) separately from *geometry* (depth/
normals) — a cleaner version of our LoRA(appearance) + ControlNet(structure) split, and a direct
answer to our single-vantage limitation (RoVi-Aug literally augments viewpoints).

---

## 6. Cross-cutting principles (what everyone converges on)

1. **Disentangle structure from appearance.** Condition geometry (depth/normals) to fix *what's
   where*; let a separate channel handle *what it looks like*. (We did depth-ControlNet + LoRA/IP —
   the same split, but weaker, and we measured the ControlNet structure↔novelty trade-off.)
2. **Preserve the task-relevant region with masks; generate only the rest.** ROSIE/GenAug never
   regenerate the robot — they inpaint *around* a masked, preserved subject. This is the single
   biggest divergence from what we attempted.
3. **Use a consistency referee.** A frozen detector (RetinaGAN), Q-function (RL-CycleGAN), or
   geometry constraint (RoboTransfer) forbids the generator from corrupting task content.
4. **Either match the target distribution or canonicalize to a shared one** (translation vs RCAN).
5. **Synthetic data is a complement, not a replacement** (RoboTransfer peaks at ~50 % synthetic).

---

## 7. What this means for *our* project

Mapping the literature onto our measured findings:

- **Our core mistake, in their language:** we asked the diffusion prior to **generate** the robot
  gripper in an **OOD egocentric** view. ROSIE/GenAug never do this — they **mask and preserve** the
  real robot and only generate the surroundings. Our Finding #1 (prior gap + the §8 global-vs-local
  identity problem) is precisely *why generating the subject fails*; the field's answer is **don't
  generate it — preserve it and inpaint around it.**
  → **Actionable:** flip our pipeline to **inpaint-preserve**: keep the real gripper pixels (from a
  real frame, located via the proprio of §9), and inpaint the **novel object + scene** around them.
- **Local identity binding == masks/decomposition.** Our §8 fix (attention-masked IP / paste-and-
  refine) is the same move RoboTransfer makes by decomposing the scene and ROSIE by masking — bind
  appearance *regionally*, not globally.
- **The viewpoint ceiling (§9) is RoVi-Aug's problem.** Our single egocentric vantage is exactly
  what RoVi-Aug augments; the principled fix for canonical gripper coverage is **render the URDF
  gripper at chosen views** (geometry-first), echoing RCAN's canonicalization and RoboTransfer's
  depth+normal conditioning.
- **Consistency referee we lack.** Adopting a frozen detector/segmenter or a depth-consistency loss
  (RetinaGAN/RoboTransfer) would give us the "don't corrupt the gripper" guarantee that CLIP-T and
  ε-MSE could not provide as *metrics*.

**One-line synthesis:** the literature succeeds at sim2real generation by **preserving the
task-relevant subject (masks/geometry/consistency losses) and generating only the rest**, leaning on
priors that already cover their domain. Our hardest problems came from doing the inverse —
*generating* a subject the prior doesn't know — which points the project toward an
**inpaint-preserve + geometry/URDF-conditioned** pipeline rather than more identity finetuning.

---

## References

- Tobin et al., *Domain Randomization* (arXiv:1703.06907).
- Bousmalis et al., *Using Sim + DA for Grasping / GraspGAN* (arXiv:1709.07857).
- James et al., *RCAN: Sim-to-Real via Sim-to-Sim* (arXiv:1812.07252).
- Rao et al., *RL-CycleGAN* (arXiv:2006.09001).
- Ho et al., *RetinaGAN* (ICRA 2021, arXiv:2011.03148).
- Yu et al., *ROSIE — Scaling Robot Learning with Semantically Imagined Experience* (arXiv:2302.11550).
- Chen et al., *GenAug* (arXiv:2302.06671).
- *RoboTransfer — Geometry-Consistent Video Diffusion* (arXiv:2505.23171).
- *RoVi-Aug — Robot & Viewpoint Augmentation* (arXiv:2409.03403).
- Curated list: github.com/showlab/Awesome-Robotics-Diffusion.
