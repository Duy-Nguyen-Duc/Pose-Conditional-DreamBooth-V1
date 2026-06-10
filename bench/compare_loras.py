#!/usr/bin/env python
"""Visual A/B of two egocentric AgiBot LoRAs on the SAME text-only prompts/seeds.

Used to test whether the EPIC Stage-1 egocentric prior (curriculum) yields more coherent
egocentric AgiBot renders than training the same LoRA from scratch. Text-only (no ControlNet)
so the prior's quality shows directly. Un-cherry-picked: fixed prompts × seeds.

Run:  python -m bench.compare_loras --loras weights/agibot-scratch-aa weights/agibot-curriculum-aa \
        --labels scratch curriculum
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
OUT = REPO / "outputs" / "bench" / "stage2_compare"

PROMPTS = [
    "egocentric kitchen POV, agibot robot with black grippers and white forearms at a kitchen sink, photo",
    "egocentric head-camera view, agibot robot black grippers picking up an onion over a sink, photo",
    "egocentric kitchen POV, agibot robot grippers holding a bowl over a kitchen sink, photo",
]
NEG = "text, watermark, blurry, lowres, deformed, person, human hand, face, full body"
SEEDS = [11, 33]


def gen_all(pipe, tag):
    out = {}
    for pi, pr in enumerate(PROMPTS):
        for s in SEEDS:
            g = torch.Generator(device="cuda").manual_seed(s)
            out[(pi, s)] = pipe(prompt=pr, negative_prompt=NEG, num_inference_steps=35,
                                guidance_scale=6.5, height=768, width=768, generator=g,
                                cross_attention_kwargs={"scale": 0.85}).images[0]
            print(f"[{tag}] p{pi} s{s}", flush=True)
    return out


def main():
    from diffusers import StableDiffusionXLPipeline
    ap = argparse.ArgumentParser()
    ap.add_argument("--loras", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = {}
    for lora, label in zip(args.loras, args.labels):
        pipe = StableDiffusionXLPipeline.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
        pipe.set_progress_bar_config(disable=True)
        pipe.load_lora_weights(lora)
        rows[label] = gen_all(pipe, label)
        del pipe; import gc; gc.collect(); torch.cuda.empty_cache()

    cell = 300; cols = len(PROMPTS) * len(SEEDS)
    cv = Image.new("RGB", (cell * cols, cell * len(rows) + 22), (16, 16, 16))
    d = ImageDraw.Draw(cv)
    d.text((4, 4), "  |  ".join(f"row{i}={l}" for i, l in enumerate(args.labels))
           + "   (text-only, same prompts/seeds)", fill=(255, 255, 0))
    for ri, label in enumerate(args.labels):
        c = 0
        for pi in range(len(PROMPTS)):
            for s in SEEDS:
                cv.paste(rows[label][(pi, s)].resize((cell, cell)), (c * cell, 22 + ri * cell))
                c += 1
    cv.save(OUT / "scratch_vs_curriculum.png")
    print(f"[done] -> {OUT/'scratch_vs_curriculum.png'}")


if __name__ == "__main__":
    main()
