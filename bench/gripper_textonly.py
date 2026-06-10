#!/usr/bin/env python
"""Direct test: can we generate the AgiBot gripper, egocentric, from TEXT ALONE?
Prompt fixed to the user's: "An egocentric view of AgiBot's hand gripper".
Configs: base SDXL, + each trained LoRA. Text-only, no ControlNet, no IP. Un-cherry-picked."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
OUT = REPO / "outputs" / "bench" / "gripper_textonly"
PROMPT = "An egocentric view of AgiBot's hand gripper"
NEG = "blurry, lowres, text, watermark"
SEEDS = [11, 33, 42]
CONFIGS = [("base SDXL", None),
           ("ego-lora", str(REPO / "weights/agibot-egocentric-lora")),
           ("scratch-aa", str(REPO / "weights/agibot-scratch-aa")),
           ("curriculum-aa", str(REPO / "weights/agibot-curriculum-aa"))]


def main():
    from diffusers import StableDiffusionXLPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for label, lora in CONFIGS:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
        pipe.set_progress_bar_config(disable=True)
        if lora:
            pipe.load_lora_weights(lora)
        imgs = []
        for s in SEEDS:
            g = torch.Generator(device="cuda").manual_seed(s)
            kw = dict(prompt=PROMPT, negative_prompt=NEG, num_inference_steps=35,
                      guidance_scale=7.0, height=768, width=768, generator=g)
            if lora:
                kw["cross_attention_kwargs"] = {"scale": 0.9}
            imgs.append(pipe(**kw).images[0]); print(f"[{label}] seed {s}", flush=True)
        rows[label] = imgs
        del pipe; import gc; gc.collect(); torch.cuda.empty_cache()

    cell = 320
    cv = Image.new("RGB", (cell * len(SEEDS), cell * len(CONFIGS) + 24), (16, 16, 16))
    d = ImageDraw.Draw(cv); d.text((4, 4), f'prompt: "{PROMPT}"  (text-only)', fill=(255, 255, 0))
    for ri, (label, _) in enumerate(CONFIGS):
        for ci, s in enumerate(SEEDS):
            cv.paste(rows[label][ci].resize((cell, cell)), (ci * cell, 24 + ri * cell))
        d.text((4, 24 + ri * cell + 4), label, fill=(0, 255, 255))
    cv.save(OUT / "grid_textonly.png"); print(f"[done] -> {OUT/'grid_textonly.png'}")


if __name__ == "__main__":
    main()
