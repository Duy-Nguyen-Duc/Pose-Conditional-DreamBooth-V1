#!/usr/bin/env python
"""Qualitative check: does the Stage-1 EPIC LoRA make text-only egocentric renders more real?

Plain SDXL (no ControlNet, no IP), same prompts/seeds, WITH vs WITHOUT the Stage-1 LoRA.
Un-cherry-picked: fixed prompts × fixed seeds, all saved into one montage.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
STAGE1 = str(REPO / "weights" / "epic-stage1-lora")
OUT = REPO / "outputs" / "bench" / "stage1_render"

PROMPTS = [
    "egocentric kitchen POV, first person view of hands at a kitchen sink, photo",
    "egocentric head-camera view of hands picking up an onion over a sink, photo",
    "egocentric kitchen POV, hands chopping vegetables on a cutting board, photo",
]
NEG = "text, watermark, blurry, lowres, deformed, person face, full body"
SEEDS = [11, 33]


def gen(pipe, tag):
    imgs = {}
    for pi, pr in enumerate(PROMPTS):
        for s in SEEDS:
            g = torch.Generator(device="cuda").manual_seed(s)
            im = pipe(prompt=pr, negative_prompt=NEG, num_inference_steps=35,
                      guidance_scale=6.5, height=768, width=768, generator=g).images[0]
            imgs[(pi, s)] = im
            print(f"[{tag}] p{pi} s{s}", flush=True)
    return imgs


def main():
    from diffusers import StableDiffusionXLPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    base_imgs = gen(pipe, "base")
    pipe.load_lora_weights(STAGE1)
    s1_imgs = gen(pipe, "stage1")

    cell = 320; cols = len(PROMPTS) * len(SEEDS)
    cv = Image.new("RGB", (cell * cols, cell * 2 + 24), (16, 16, 16))
    d = ImageDraw.Draw(cv)
    d.text((4, 4), "row0 = base SDXL   |   row1 = + Stage-1 EPIC LoRA   (text-only, same seeds)", fill=(255, 255, 0))
    c = 0
    for pi in range(len(PROMPTS)):
        for s in SEEDS:
            cv.paste(base_imgs[(pi, s)].resize((cell, cell)), (c * cell, 24))
            cv.paste(s1_imgs[(pi, s)].resize((cell, cell)), (c * cell, 24 + cell))
            c += 1
    cv.save(OUT / "base_vs_stage1.png")
    print(f"[done] -> {OUT/'base_vs_stage1.png'}")


if __name__ == "__main__":
    main()
