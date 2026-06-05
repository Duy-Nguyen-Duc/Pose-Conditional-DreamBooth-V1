# Domain Adapters for Pose-Conditional DreamBooth

Lightweight, **frozen-backbone** PEFT adapters that reprogram the SDXL + depth-ControlNet
+ LoRA + IP-Adapter stack toward the Unitree G1 target domain, without touching any of
the pretrained weights.

## Motivation

The pretrained ControlNet was fit on **human** geometry (skeleton/depth → human structure)
and is never adapted, so at generation time its injected residuals carry a strong humanoid
prior that fights the subject LoRA. Rather than fine-tune ControlNet (destructive, and it
would erase its learned structure), we keep **U-Net, ControlNet, LoRA, and IP-Adapter
frozen** and learn a small per-domain modifier that translates the source-domain
conditioning into a Unitree-feasible distribution.

> **Framing note.** Because we train on *(image, extracted-pose)* pairs with a denoising
> reconstruction loss, this is **supervised PEFT**, not unsupervised domain adaptation.
> We borrow the *architectural philosophy* of DAPL (`LeapLabTHU/DAPrompt`) and VirDA
> (`Duy-Nguyen-Duc/VirDA`) — a tiny module on a frozen backbone — **not** their
> unlabeled-target alignment objectives.

## The three adapters (`adapters.py`)

All are **identity at initialization** (attaching an untrained adapter is a no-op) and
composable.

| Flag        | Mechanism                                                            | Inspired by        | Hook point          | Params |
| ----------- | ------------------------------------------------------------------- | ------------------ | ------------------- | ------ |
| `--virda`   | small CNN adds a learned bias to the **conditioning image**         | VirDA (input space)| pre-ControlNet      | ~77 k  |
| `--dapl`    | learnable **domain-context tokens** prepended to the UNet text cond | DAPL (prompt space)| UNet text/added embeds | ~18 k |
| `--resadapt`| zero-conv **modulation of ControlNet's per-resolution residuals**   | this project       | ControlNet → UNet   | ~6.5 M |

`resadapt` is the core contribution: for each of the 10 ControlNet residuals
(`down_block_res_samples` + `mid_block_res_sample`),

```
r' = r + Conv1x1_i( GroupNorm_i( r ) )      # ControlNet-style zero-conv head
```

### ⚠️ Implementation lesson: the zero·zero deadlock

The first design gated the update as `r + tanh(gate)·conv(norm(r))` with **both** the
gate **and** the conv head zero-initialized. That is a dead pair — the gradient to each
factor is proportional to the *other* (which is zero), so neither ever moves and the
adapter is frozen at identity. The first 800-step run produced all-zero gates and learned
nothing. **Fix:** use a single zero-init conv head and **no** multiplicative gate
(identity at init, gradients still flow). Never multiply two zero-init tensors in a
residual branch.

## Training (`train_adapter.py`)

Supervised denoising reconstruction with everything frozen except the chosen adapter(s):

- **Targets:** real Unitree G1 reference photos (`data/unitree_g1_ref_images/`).
- **Conditioning:** depth map extracted from each target via Depth-Anything V2
  (cached under `weights/cond_cache/`), matching the depth inference pipeline.
- **Loss:** ε-prediction MSE (`DDPMScheduler`), batch 1, bf16, UNet gradient checkpointing.
- **Scale match:** trained at the config's ControlNet conditioning scale so the
  train/inference residual distributions agree. IP-Adapter is off during training so the
  adapter learns structure/identity from reconstruction alone.

```bash
python train_adapter.py --adapter resadapt --steps 800 --lr 1e-4
python train_adapter.py --adapter resadapt virda dapl --steps 800   # composable
```

Produces `weights/adapters.pt` (a single checkpoint bundling all trained adapters).

## Inference

Adapters attach to the frozen pipeline via forward hooks
(`PoseDreamBoothPipeline.attach_adapters`): a UNet pre-hook for `dapl`, a ControlNet
post-hook for `resadapt`, and an image transform for `virda`.

```bash
python run_exp_unitree_depth.py --adapter resadapt --adapter-ckpt weights/adapters.pt
```

## Verification (resadapt, 800 steps, real LoRA)

- Conv heads are **nonzero and grew** over training (final mean |w| ≈ 0.0006–0.0035 across
  the 10 residuals) — confirming genuine learning after the deadlock fix.
- Baseline vs. adapter at **identical seeds** in `run_exp_unitree_depth.py` (so every
  difference is the adapter, not RNG):

  | seed | mean \|Δ\| | pixels changed > 10/255 |
  | ---- | ---------- | ----------------------- |
  | 11   | 20.9 / 255 | 59.1 %                  |
  | 33   | 17.9 / 255 | 46.4 %                  |
  | 77   | 17.5 / 255 | 46.9 %                  |

The adapter measurably steers generation (head/torso/held-object shifts) while pose and
LoRA/IP-Adapter identity are preserved. This verifies the **mechanism** end-to-end; it does
not yet prove improved fidelity — that needs more samples, more data, and a quantitative
identity metric (e.g. CLIP/DINO similarity to the G1 refs).

## Files

- `adapters.py` — the three adapter modules + helpers.
- `train_adapter.py` — frozen-backbone training harness.
- `pose_conditioned_dreambooth.py` — `attach_adapters()` + hook wiring (graceful LoRA load).
- `run_exp_unitree_depth.py` — `--adapter` / `--adapter-ckpt` flags.
- `weights/unitree-lora.safetensors` — subject LoRA (Git LFS).
- `weights/adapters.pt` — trained adapter checkpoint (Git LFS).

## Next steps

Longer training / more (ideally URDF-rendered) pose pairs; a parameter-cheap bottleneck
`resadapt` (~10⁵ params); train `virda` + `dapl` for ablation; add a quantitative identity
metric.
