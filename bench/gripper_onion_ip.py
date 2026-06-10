#!/usr/bin/env python
"""Combine the wins: AgiBot gripper (wrist-cam LoRA, token 'ohwx gripper') HOLDING AN ONION,
with IP-Adapter anchoring the gripper appearance. Text-only (no ControlNet). Sweeps IP scale."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
GLORA = str(REPO / "weights" / "agibot-gripper-lora")
IPREF = str(REPO / "data" / "agibot_egocentric_ref" / "wrist_gripper_ipref.jpg")
OUT = REPO / "outputs" / "bench" / "gripper_onion_ip"
_IP_HUB, _IP_SUB, _IP_W, _IP_ENC = "h94/IP-Adapter", "sdxl_models", "ip-adapter-plus_sdxl_vit-h.safetensors", "models/image_encoder"

PROMPT = ("an egocentric view of ohwx gripper, a black robotic two-finger parallel-jaw gripper, "
          "holding a single fresh round brown onion over a kitchen sink, photo, sharp focus")
NEG = "blurry, lowres, text, watermark, human hand, fingers, deformed, extra limbs"
IP_GRID = [0.0, 0.5, 0.8]
SEEDS = [11, 33]
LORA_SCALE = 0.9


def main():
    from diffusers import StableDiffusionXLPipeline
    from transformers import CLIPVisionModelWithProjection
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.load_lora_weights(GLORA)
    pipe.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        _IP_HUB, subfolder=_IP_ENC, torch_dtype=torch.bfloat16).to("cuda")
    pipe.load_ip_adapter(_IP_HUB, subfolder=_IP_SUB, weight_name=_IP_W)
    ip_ref = Image.open(IPREF).convert("RGB")

    cell = 320
    cv = Image.new("RGB", (cell * len(SEEDS), cell * len(IP_GRID) + 24), (16, 16, 16))
    d = ImageDraw.Draw(cv); d.text((4, 4), "gripper-LoRA + IP-Adapter, 'ohwx gripper holding an onion'", fill=(255, 255, 0))
    for ri, ip in enumerate(IP_GRID):
        pipe.set_ip_adapter_scale(ip)
        for ci, s in enumerate(SEEDS):
            g = torch.Generator(device="cuda").manual_seed(s)
            img = pipe(prompt=PROMPT, negative_prompt=NEG, num_inference_steps=40, guidance_scale=7.0,
                       height=768, width=768, generator=g, ip_adapter_image=ip_ref,
                       cross_attention_kwargs={"scale": LORA_SCALE}).images[0]
            img.save(OUT / f"onion_ip{ip}_s{s}.png")
            cv.paste(img.resize((cell, cell)), (ci * cell, 24 + ri * cell))
            print(f"[gen] ip={ip} seed={s}", flush=True)
        d.text((4, 24 + ri * cell + 4), f"IP {ip}", fill=(0, 255, 255))
    cv.save(OUT / "grid_gripper_onion_ip.png"); print(f"[done] -> {OUT/'grid_gripper_onion_ip.png'}")


if __name__ == "__main__":
    main()
