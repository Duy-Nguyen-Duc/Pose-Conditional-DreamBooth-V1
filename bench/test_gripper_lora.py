#!/usr/bin/env python
"""Re-test: can text-only now generate the AgiBot gripper after the wrist-cam LoRA?
Compares base SDXL vs the gripper-LoRA on the token prompt and the user's literal prompt."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
GLORA = str(REPO / "weights" / "agibot-gripper-lora")
OUT = REPO / "outputs" / "bench" / "gripper_lora_test"
SEEDS = [11, 33, 42]
# (label, lora, prompt)
CONFIGS = [
    ("base · 'AgiBot hand gripper'", None, "An egocentric view of AgiBot's hand gripper"),
    ("gripper-LoRA · 'ohwx gripper'", GLORA,
     "an egocentric view of ohwx gripper, a black robotic two-finger parallel-jaw gripper, photo"),
    ("gripper-LoRA · literal prompt", GLORA, "An egocentric view of AgiBot's hand gripper"),
]


def main():
    from diffusers import StableDiffusionXLPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, lora, prompt in CONFIGS:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
        pipe.set_progress_bar_config(disable=True)
        if lora:
            pipe.load_lora_weights(lora)
        imgs = []
        for s in SEEDS:
            g = torch.Generator(device="cuda").manual_seed(s)
            kw = dict(prompt=prompt, negative_prompt="blurry, lowres, text, watermark",
                      num_inference_steps=35, guidance_scale=7.0, height=768, width=768, generator=g)
            if lora:
                kw["cross_attention_kwargs"] = {"scale": 0.9}
            imgs.append(pipe(**kw).images[0]); print(f"[{label}] seed {s}", flush=True)
        rows.append((label, imgs))
        del pipe; import gc; gc.collect(); torch.cuda.empty_cache()

    cell = 320
    cv = Image.new("RGB", (cell * len(SEEDS), cell * len(rows) + 24), (16, 16, 16))
    d = ImageDraw.Draw(cv); d.text((4, 4), "wrist-cam gripper LoRA — text-only", fill=(255, 255, 0))
    for ri, (label, imgs) in enumerate(rows):
        for ci, im in enumerate(imgs):
            cv.paste(im.resize((cell, cell)), (ci * cell, 24 + ri * cell))
        d.text((4, 24 + ri * cell + 4), label, fill=(0, 255, 255))
    cv.save(OUT / "grid_gripper_lora.png"); print(f"[done] -> {OUT/'grid_gripper_lora.png'}")


if __name__ == "__main__":
    main()
