#!/usr/bin/env python
"""Inpaint-preserve: keep the REAL AgiBot gripper, generate only the novel object around it.

The literature (ROSIE, GenAug) succeeds by NOT regenerating the robot — it masks/preserves the
real robot pixels and inpaints the rest. We do the same: take a real egocentric frame where a
gripper grasps an object, build an inpaint mask over the held-object region but SUBTRACT the dark
gripper hardware (so the real gripper stays, in front), then SDXL-inpaint that region into an
onion. Result = real AgiBot gripper holding a generated onion, with correct occlusion.

Run (preview the mask first):
  python -m bench.inpaint_preserve --preview-only --cx 616 --cy 400 --rx 100 --ry 150
  python -m bench.inpaint_preserve --cx 616 --cy 400 --rx 100 --ry 150
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
FRAME = "/workspace/agibot-data/frames/t392_e648767_002085.jpg"
OUT = REPO / "outputs" / "bench" / "inpaint_preserve"
W, H = 1024, 768   # work resolution (frame is 4:3)

PROMPT = ("a single fresh round brown onion with papery skin held in a robot gripper over a "
          "stainless steel kitchen sink, photorealistic, sharp focus, detailed")
NEG = "bottle, jar, glass, cup, brush, blurry, lowres, deformed, text, watermark, cartoon"


def build_mask(frame: Image.Image, cx, cy, rx, ry, dark_thr, dilate_gripper):
    """White = inpaint (the held-object region MINUS the dark gripper). Black = preserve."""
    import cv2
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)          # object region
    gray = np.asarray(frame.convert("L"))
    gripper = (gray < dark_thr).astype(np.uint8)                     # dark hardware = gripper/cables
    gripper = cv2.dilate(gripper, np.ones((dilate_gripper, dilate_gripper), np.uint8), 1)
    m[gripper > 0] = 0                                               # preserve the real gripper
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return Image.fromarray(m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frame", default=FRAME)
    p.add_argument("--cx", type=int, default=616); p.add_argument("--cy", type=int, default=400)
    p.add_argument("--rx", type=int, default=100); p.add_argument("--ry", type=int, default=150)
    p.add_argument("--dark-thr", type=int, default=55, help="pixels darker than this = gripper (preserved)")
    p.add_argument("--dilate-gripper", type=int, default=7)
    p.add_argument("--strength", type=float, default=0.95)
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 33, 42])
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--preview-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    frame = Image.open(a.frame).convert("RGB").resize((W, H))
    mask = build_mask(frame, a.cx, a.cy, a.rx, a.ry, a.dark_thr, a.dilate_gripper)

    # preview: frame with mask outline + the mask itself
    prev = frame.copy(); ov = np.asarray(prev).copy()
    ov[np.asarray(mask) > 0] = (0.5 * ov[np.asarray(mask) > 0] + 0.5 * np.array([255, 120, 0])).astype(np.uint8)
    Image.fromarray(ov).save(OUT / "_mask_overlay.png"); mask.save(OUT / "_mask.png")
    print(f"[mask] inpaint area = {(np.asarray(mask)>0).mean()*100:.1f}% of frame -> {OUT/'_mask_overlay.png'}")
    if a.preview_only:
        return

    import torch, gc
    from diffusers import StableDiffusionXLInpaintPipeline
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)

    cell = 384; cv = Image.new("RGB", (cell * (len(a.seeds) + 1), cell), (16, 16, 16))
    cv.paste(frame.resize((cell, cell)), (0, 0))
    d = ImageDraw.Draw(cv); d.text((4, 4), "real frame", fill=(0, 255, 255))
    for i, s in enumerate(a.seeds):
        g = torch.Generator(device="cuda").manual_seed(s)
        out = pipe(prompt=a.prompt, negative_prompt=NEG, image=frame, mask_image=mask,
                   strength=a.strength, num_inference_steps=40, guidance_scale=7.5,
                   height=H, width=W, generator=g).images[0]
        out.save(OUT / f"onion_s{s}.png")
        cv.paste(out.resize((cell, cell)), ((i + 1) * cell, 0))
        d.text(((i + 1) * cell + 4, 4), f"inpaint seed {s}", fill=(255, 255, 0))
        print(f"[gen] seed {s}", flush=True)
    cv.save(OUT / "grid_inpaint.png")
    print(f"[done] -> {OUT/'grid_inpaint.png'}")


if __name__ == "__main__":
    main()
