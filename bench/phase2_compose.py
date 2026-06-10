#!/usr/bin/env python
"""Phase 2 — onion-composite conditioning (no URDF).

The decisive finding: with depth-ControlNet ON, the held object is frozen to the training
frame's geometry, so the onion never appears. Fix: EDIT the conditioning itself — paste a
round, onion-shaped depth blob between a real gripper's jaws. Now the structure encodes a
graspable round object, the depth-ControlNet enforces that shape, and text+LoRA paint it as
an onion — recovering novelty AND pose control simultaneously.

  compose : real gripper depth + radial (sphere-like) near blob at the jaw → composite depth
  generate: depth-ControlNet + egocentric LoRA + IP-Adapter[arm refs] + resadapt
  score   : action CLIP-T (target: beat the 0.33 text-only mark) + identity + structure

Run:  python -m bench.phase2_compose
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

BASE_FRAME = "/workspace/agibot-data/frames/t392_e648767_002820.jpg"
BASE_DEPTH = "/workspace/agibot-data/depth/t392_e648767_002820_depth.png"
EGO_LORA = str(REPO / "weights" / "agibot-egocentric-lora-masked")
RESADAPT = str(REPO / "weights" / "agibot_resadapt.pt")
ARM_REFS = [str(REPO / "data/agibot_egocentric_ref/arm_left.jpg"),
            str(REPO / "data/agibot_egocentric_ref/arm_open_wide.jpg")]
OUT = REPO / "outputs" / "bench" / "phase2_onion"

PROMPT = ("egocentric top-down head-camera view from a humanoid robot, two black robotic grippers "
          "with white forearms picking up a single fresh round brown onion from a stainless steel "
          "kitchen sink, papery onion skin, photorealistic, sharp focus, highly detailed")
NEG = ("text, watermark, blurry, lowres, deformed, extra limbs, human hand, person, fingers, face, "
       "eyes, bottle, jar, cup, brush")


def onion_blob(shape, cx, cy, r, peak=235):
    """Radial sphere-like near (bright) depth blob centered at (cx, cy)."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    z = np.clip(1 - (d / r) ** 2, 0, 1) ** 0.5          # hemisphere profile
    return (z * peak).astype(np.uint8)


def compose_depth(cx, cy, r) -> Image.Image:
    d = np.asarray(Image.open(BASE_DEPTH).convert("L")).copy()
    blob = onion_blob(d.shape, cx, cy, r)
    d = np.maximum(d, blob)                               # onion sits in front (near)
    rgb = np.stack([d, d, d], -1)
    return Image.fromarray(rgb)


def preview(cx, cy, r):
    """Overlay the onion outline on the RGB + show the composite depth (placement check)."""
    from PIL import ImageDraw
    OUT.mkdir(parents=True, exist_ok=True)
    rgb = Image.open(BASE_FRAME).convert("RGB").resize((640, 480))
    dr = ImageDraw.Draw(rgb)
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 80, 0), width=3)
    comp = compose_depth(cx, cy, r)
    canvas = Image.new("RGB", (640 * 2, 480))
    canvas.paste(rgb, (0, 0)); canvas.paste(comp, (640, 0))
    canvas.save(OUT / "_placement.png")
    print(f"[preview] onion at ({cx},{cy}) r={r} -> {OUT/'_placement.png'}")


def run(cx, cy, r, cn_grid, seeds, ip_scale=1.0, lora_scale=0.75, tag=""):
    from pose_conditioned_dreambooth import PoseDreamBoothPipeline
    from bench.metrics import Metrics
    OUT.mkdir(parents=True, exist_ok=True)
    comp = compose_depth(cx, cy, r); comp.save(OUT / f"_composite_depth{tag}.png")

    pdb = PoseDreamBoothPipeline(
        base_model=str(REPO / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=EGO_LORA, pose_mode="depth", ip_adapter_scale=ip_scale)
    pdb.attach_adapters(RESADAPT, ["resadapt"])
    ip_imgs = [Image.open(p).convert("RGB") for p in ARM_REFS]

    recs = []
    for cn in cn_grid:
        for s in seeds:
            img = pdb.generate(prompt=PROMPT, pose_image=comp, negative_prompt=NEG,
                               controlnet_conditioning_scale=cn, guidance_scale=6.5,
                               num_inference_steps=40, lora_scale=lora_scale, seed=s,
                               width=1024, height=768, ip_adapter_image=ip_imgs)
            fn = OUT / f"onion{tag}_cn{cn}_s{s}.png"; img.save(fn)
            recs.append((cn, s, fn, img))
            print(f"[gen] cn={cn} seed={s} -> {fn.name}", flush=True)
    del pdb
    import gc, torch; gc.collect(); torch.cuda.empty_cache()

    M = Metrics()
    action_txt = "two black robotic grippers picking up a fresh round brown onion"
    print(f"\n=== Phase 2 onion-composite{tag} — action CLIP-T (target >0.33; B=0.149) ip={ip_scale} lora={lora_scale} ===")
    for cn, s, fn, img in recs:
        a = M.action(img, action_txt)
        st = M.structure(img, comp)
        print(f"  cn={cn} s={s}  action {a:.4f}  structure {st:.4f}")

    # montage: real frame | composite depth | generations
    cell = 320
    grid = Image.new("RGB", (cell * (2 + len(seeds)), cell * len(cn_grid)), (16, 16, 16))
    for r_i, cn in enumerate(cn_grid):
        grid.paste(Image.open(BASE_FRAME).convert("RGB").resize((cell, cell)), (0, r_i * cell))
        grid.paste(comp.resize((cell, cell)), (cell, r_i * cell))
        for c_i, s in enumerate(seeds):
            p = OUT / f"onion{tag}_cn{cn}_s{s}.png"
            grid.paste(Image.open(p).resize((cell, cell)), ((2 + c_i) * cell, r_i * cell))
    grid.save(OUT / f"grid_phase2{tag}.png")
    print(f"[done] -> {OUT/'grid_phase2.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cx", type=int, default=405)
    p.add_argument("--cy", type=int, default=195)
    p.add_argument("--r", type=int, default=44)
    p.add_argument("--cn-grid", type=float, nargs="*", default=[0.6, 0.8])
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 33])
    p.add_argument("--ip-scale", type=float, default=1.0)
    p.add_argument("--lora-scale", type=float, default=0.75)
    p.add_argument("--tag", default="")
    p.add_argument("--preview-only", action="store_true")
    a = p.parse_args()
    if a.preview_only:
        preview(a.cx, a.cy, a.r)
    else:
        preview(a.cx, a.cy, a.r)
        run(a.cx, a.cy, a.r, a.cn_grid, a.seeds, a.ip_scale, a.lora_scale, a.tag)


if __name__ == "__main__":
    main()
