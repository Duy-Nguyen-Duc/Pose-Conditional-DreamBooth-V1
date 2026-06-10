#!/usr/bin/env python
"""Synthesis of both wins: (1) GENERATE an AgiBot gripper scene with the wrist-cam LoRA
('ohwx gripper', §11), then (2) INPAINT an onion at the gripper's jaws (§10) — preserving the
generated gripper. Gives "gripper holding an onion" with the onion actually in the grasp.

Auto-places the onion at the top-center of the detected dark gripper blob (the jaw tips),
subtracting the dark gripper so it stays in front. Generates several candidates."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
GLORA = str(REPO / "weights" / "agibot-gripper-lora")
OUT = REPO / "outputs" / "bench" / "gripper_then_inpaint"
W, H = 768, 768

GEN_PROMPT = ("an egocentric view of ohwx gripper, a black robotic two-finger parallel-jaw gripper "
              "reaching down toward a clean kitchen counter, jaws open, photo, sharp focus")
GEN_NEG = "human hand, fingers, blurry, lowres, text, watermark, deformed"
INPAINT_PROMPT = ("a single fresh round brown onion with papery skin held between the jaws of a "
                  "black robotic gripper, photorealistic, sharp focus")
INPAINT_NEG = "bottle, jar, cup, blurry, lowres, deformed, text, watermark, human hand"
SEEDS = [11, 33, 42, 77]


def place_onion_mask(img: Image.Image):
    """Detect the dark gripper blob; put an onion ellipse at its jaw tips, minus the gripper."""
    import cv2
    gray = np.asarray(img.convert("L"))
    dark = (gray < 70).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(dark, 8)
    if n < 2:
        return None
    g = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))           # largest dark blob = gripper
    x, y, w, h, area = stats[g]
    if area < 1500:
        return None
    cx = x + w // 2
    cy = y + int(0.15 * h)                                        # near the jaw tips (top of blob)
    r = max(45, int(0.45 * w))
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (cx, cy), (r, int(r * 1.05)), 0, 0, 360, 255, -1)
    grip = cv2.dilate(dark, np.ones((5, 5), np.uint8), 1)
    m[grip > 0] = 0                                              # preserve gripper (in front)
    return Image.fromarray(m), (cx, cy, r)


def main():
    from diffusers import StableDiffusionXLPipeline, StableDiffusionXLInpaintPipeline
    OUT.mkdir(parents=True, exist_ok=True)

    # Stage 1: generate gripper scenes (LoRA)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True); pipe.load_lora_weights(GLORA)
    scenes = {}
    for s in SEEDS:
        g = torch.Generator(device="cuda").manual_seed(s)
        im = pipe(prompt=GEN_PROMPT, negative_prompt=GEN_NEG, num_inference_steps=35,
                  guidance_scale=7.0, height=H, width=W, generator=g,
                  cross_attention_kwargs={"scale": 0.9}).images[0]
        scenes[s] = im; im.save(OUT / f"_scene_s{s}.png"); print(f"[gen] gripper scene s{s}", flush=True)
    del pipe; import gc; gc.collect(); torch.cuda.empty_cache()

    # Stage 2: inpaint an onion at the gripper jaws (no LoRA — we want an onion, not a gripper)
    ip = StableDiffusionXLInpaintPipeline.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    ip.set_progress_bar_config(disable=True)
    results = {}
    for s, im in scenes.items():
        mk = place_onion_mask(im)
        if mk is None:
            print(f"[skip] no gripper found in s{s}"); results[s] = im; continue
        mask, _ = mk
        g = torch.Generator(device="cuda").manual_seed(s)
        out = ip(prompt=INPAINT_PROMPT, negative_prompt=INPAINT_NEG, image=im, mask_image=mask,
                 strength=0.95, num_inference_steps=40, guidance_scale=7.5,
                 height=H, width=W, generator=g).images[0]
        out.save(OUT / f"onion_s{s}.png"); results[s] = out
        print(f"[inpaint] onion s{s}", flush=True)

    cell = 300
    cv = Image.new("RGB", (cell * 2 * 2, cell * 2 + 22), (16, 16, 16))
    d = ImageDraw.Draw(cv); d.text((4, 4), "pairs: [gripper scene | + inpainted onion]", fill=(255, 255, 0))
    for i, s in enumerate(SEEDS):
        col = (i % 2) * 2 * cell; row = 22 + (i // 2) * cell
        cv.paste(scenes[s].resize((cell, cell)), (col, row))
        cv.paste(results[s].resize((cell, cell)), (col + cell, row))
        d.text((col + 4, row + 4), f"s{s} scene", fill=(0, 255, 255))
        d.text((col + cell + 4, row + 4), f"s{s} +onion", fill=(255, 180, 0))
    cv.save(OUT / "grid_gripper_then_inpaint.png"); print(f"[done] -> {OUT/'grid_gripper_then_inpaint.png'}")


if __name__ == "__main__":
    main()
