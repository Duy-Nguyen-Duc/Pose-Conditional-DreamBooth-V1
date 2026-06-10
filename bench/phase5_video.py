#!/usr/bin/env python
"""Phase 5 — the framing test: does TEMPORAL modeling represent the action that a single
still-image depth frame structurally cannot?

We add a temporal motion module (AnimateDiff-SDXL) on top of the SAME SDXL + egocentric LoRA
and generate the action ("robot grippers picking up an onion") as a short CLIP, then ask:
  - does the action *read* across frames (gripper approaches/grasps), and
  - does per-frame action CLIP-T beat the still-image baselines (A 0.158, B 0.149)?

This reuses our learned AgiBot grippers (egocentric LoRA), so it isolates the framing variable
(still vs temporal) rather than confounding it with a different appearance model. A pretrained
motion prior is a *lower bound* on what a clip-fine-tuned video model could do; if even this
makes the action read better, the still-image framing was a real limitation.

Run:  python -m bench.phase5_video
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

EGO_LORA = str(REPO / "weights" / "agibot-egocentric-lora-masked")
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
MOTION = "guoyww/animatediff-motion-adapter-sdxl-beta"
OUT = REPO / "outputs" / "bench" / "phase5_video"

ACTIONS = {
    "onion_pickup": "egocentric head-camera view, two black robotic grippers with white forearms "
                    "picking up a fresh round brown onion over a stainless steel kitchen sink, "
                    "photorealistic, sharp focus",
    "onion_place":  "egocentric head-camera view, two black robotic grippers with white forearms "
                    "placing a brown onion into a bowl, photorealistic, sharp focus",
}
NEG = "text, watermark, blurry, lowres, deformed, extra limbs, human hand, person, face, eyes"
N_FRAMES = 16
SEED = 11


def build_pipe():
    from diffusers import AnimateDiffSDXLPipeline, MotionAdapter, DDIMScheduler
    adapter = MotionAdapter.from_pretrained(MOTION, torch_dtype=torch.bfloat16)
    pipe = AnimateDiffSDXLPipeline.from_pretrained(
        BASE, motion_adapter=adapter, torch_dtype=torch.bfloat16,
        use_safetensors=True, variant="fp16")
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config, clip_sample=False, timestep_spacing="linspace",
        beta_schedule="linear", steps_offset=1)
    try:
        pipe.load_lora_weights(EGO_LORA)
        print(f"[init] egocentric LoRA loaded: {EGO_LORA}", flush=True)
    except Exception as e:
        print(f"[warn] LoRA load failed: {e}", flush=True)
    pipe.enable_vae_slicing(); pipe.enable_vae_tiling()
    pipe.enable_model_cpu_offload()                     # 16-frame SDXL is heavy; trade speed for VRAM
    return pipe


def save_gif(frames, path, fps=8):
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)


def montage(frames, path, cols=8):
    n = len(frames); rows = (n + cols - 1) // cols
    w, h = frames[0].size; sc = 200
    cv = Image.new("RGB", (cols * sc, rows * sc), (16, 16, 16))
    for i, f in enumerate(frames):
        cv.paste(f.resize((sc, sc)), ((i % cols) * sc, (i // cols) * sc))
    cv.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = build_pipe()
    clips = {}
    for name, prompt in ACTIONS.items():
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        print(f"[gen] {name}: {N_FRAMES} frames", flush=True)
        out = pipe(prompt=prompt, negative_prompt=NEG, num_frames=N_FRAMES,
                   num_inference_steps=30, guidance_scale=7.0,
                   height=768, width=768, generator=gen)
        frames = out.frames[0]
        for i, f in enumerate(frames):
            f.save(OUT / f"{name}_f{i:02d}.png")
        save_gif(frames, OUT / f"{name}.gif")
        montage(frames, OUT / f"{name}_montage.png")
        clips[name] = frames
        print(f"[saved] {name}.gif + montage ({len(frames)} frames)", flush=True)
    del pipe
    import gc; gc.collect(); torch.cuda.empty_cache()

    # score per-frame action CLIP-T vs still-image baselines
    from bench.metrics import Metrics
    M = Metrics()
    print("\n=== Phase 5: per-frame action CLIP-T (video) vs still-image baselines ===")
    print("  still-image baselines: A(prompt-only)=0.158  B(full pipeline)=0.149")
    for name, frames in clips.items():
        action_txt = ACTIONS[name].split(",")[1].strip()        # "two black robotic grippers ... picking up ..."
        sims = [M.action(f, action_txt) for f in frames]
        print(f"  {name:14s} video CLIP-T  mean {np.mean(sims):.4f}  max {np.max(sims):.4f}  "
              f"(Δmax vs B: {np.max(sims)-0.149:+.4f})")
    print(f"\n[done] clips + montages -> {OUT}")


if __name__ == "__main__":
    main()
